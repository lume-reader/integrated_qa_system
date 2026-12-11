# rag_qa 统一入口：文档入库（数据模式）与交互式查询（查询模式）
#
# 模式：
#   1. query_mode=False：按 config.ini 的 valid_sources 遍历 <data>/<source>_data，
#      切块后写入 Milvus
#   2. query_mode=True：构造 RAGSystem，循环读问题 + 可选学科过滤，调用 generate_answer
#
# 用法：
#   python rag_qa/main.py                  # 交互式查询
#   python rag_qa/main.py --ingest         # 数据模式，默认处理 rag_qa/data
#   python rag_qa/main.py --ingest <目录>   # 指定数据根或单个 *_data 目录
#
# 路径锚定项目根，data 目录默认 rag_qa/data

# 导入 logging：按模块名取 logger
import logging
# 导入 sys：直接运行时改搜索路径、识别 --ingest
import sys
# 导入 Path：锚定项目根和数据目录
from pathlib import Path

# 直接运行本文件时 sys.path[0] 是 rag_qa/，先把项目根加进来，
# 否则下面 from base.xxx / from rag_qa.xxx 会失败；被 import 时这段不执行
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 导入配置类：Milvus、检索、学科列表都来自 config.ini
from base.config import Config
# 导入日志初始化
from base.logger import setup_logger
# 导入文档切块：数据模式按目录切父子块
from rag_qa.core.document_process import process_documents
# 导入向量库：数据模式写入、查询模式检索
from rag_qa.core.vector_store import VectorStore
# 导入 RAG 主链路：分类 -> 选策略 -> 检索 -> 生成
from rag_qa.core.rag_system import RAGSystem

# 初始化日志
logger = logging.getLogger(__name__)

# 项目根：parents[0]=rag_qa, parents[1]=项目根
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# rag_qa 目录：data 相对它定位
RAG_DIR = Path(__file__).resolve().parent
# 默认数据根目录
DEFAULT_DATA_DIR = RAG_DIR / "data"
# 子块 id 的前 10 位就是 document_process 用 _file_key 算出的文件前缀
FILE_KEY_LENGTH = 10


# ---------------------------- 主流程 ----------------------------

def main(query_mode=True, directory_path=None):
    """按模式执行文档入库或交互式查询。

    :param query_mode: True 进入交互式查询；False 只做文档入库
    :param directory_path: 数据根目录或单个 *_data 目录；None 时用 rag_qa/data，
        相对路径按项目根解析
    :return: None
    """
    # 读取配置
    conf = Config()
    # 初始化日志，后续入库/查询日志才能落盘
    setup_logger(conf.LOG_FILE)

    # 构造向量库：两种模式都要用
    try:
        vector_store = VectorStore(
            collection_name=conf.MILVUS_COLLECTION_NAME,
            host=conf.MILVUS_HOST,
            port=conf.MILVUS_PORT,
            database=conf.MILVUS_DATABASE_NAME,
            retrieval_k=conf.RETRIEVAL_K,
            candidate_m=conf.CANDIDATE_M,
        )
    except Exception as e:
        # 连不上 Milvus 时后面无法继续，直接结束
        logger.error(f"初始化 VectorStore 失败: {e}")
        print("错误：无法连接到向量数据库，程序无法继续。")
        return

    # 数据模式：只入库，不进入问答
    if not query_mode:
        _ingest_data(vector_store, conf, directory_path)
        return

    # 查询模式：构造 RAG 主链路
    try:
        rag_system = RAGSystem(vector_store)
    except Exception as e:
        # 分类器或 LLM 客户端初始化失败时不进入问答
        logger.error(f"初始化 RAGSystem 失败: {e}")
        print("错误：无法初始化 RAG 系统，无法进入查询模式。")
        return

    # 进入交互式问答
    _chat_loop(rag_system, conf)


# ---------------------------- 主流程调用的辅助方法 ----------------------------

def _ingest_data(vector_store, conf, directory_path):
    """按数据根遍历 valid_sources，或直接入库单个 *_data 目录。

    :param vector_store: 已连接 Milvus 的 VectorStore
    :param conf: Config 实例
    :param directory_path: 数据根目录或单个 *_data 目录；None 时用 DEFAULT_DATA_DIR
    :return: None
    """
    # 不传目录时用项目内的默认数据根
    data_dir = DEFAULT_DATA_DIR if directory_path is None else Path(directory_path)
    # 相对路径统一按项目根解析，和项目其他入口保持一致
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    # 记录本次处理目录，目录写错时一眼能看出来
    logger.info(f"数据处理目录: {data_dir}")

    # 目录不存在直接结束，避免按学科逐个刷“目录不存在”
    if not data_dir.is_dir():
        logger.error(f"数据目录不存在: {data_dir}")
        return

    # 直接传了某个 *_data 目录时只入库这一个，不再按学科展开
    if data_dir.name.endswith("_data"):
        try:
            total = _ingest_directory(vector_store, data_dir, conf)
        except Exception as e:
            logger.error(f"处理目录 {data_dir} 时出错: {e}")
            total = 0
        logger.info(f"数据处理完成，共写入 {total} 个子块")
        return

    # 累计写入块数
    total = 0
    # 逐个学科目录入库
    for source_dir in conf.VALID_SOURCES:
        # 约定目录名是 <source>_data，source 元数据由它去掉后缀得到
        dir_path = data_dir / f"{source_dir}_data"
        # 目录不存在只告警，继续处理其他学科
        if not dir_path.is_dir():
            logger.warning(f"目录不存在，跳过: {dir_path}")
            continue
        # 单目录入库：切块、清理旧块、写入
        try:
            total += _ingest_directory(vector_store, dir_path, conf)
        except Exception as e:
            # 单个目录失败只记录，继续处理其他学科
            logger.error(f"处理目录 {dir_path} 时出错: {e}")

    # 记录总结果
    logger.info(f"数据处理完成，共写入 {total} 个子块")


def _ingest_directory(vector_store, directory, conf):
    """切块并写入一个目录，返回写入的子块数。

    :param vector_store: 已连接 Milvus 的 VectorStore
    :param directory: 数据目录，约定以 _data 结尾
    :param conf: Config 实例，提供切块参数
    :return: 写入的子块数；目录没有有效文档时返回 0
    """
    # 父子切块：块大小和重叠都来自配置
    chunks = process_documents(
        str(directory),
        conf.PARENT_CHUNK_SIZE,
        conf.CHILD_CHUNK_SIZE,
        conf.CHUNK_OVERLAP,
    )
    # 空目录或全部文件解析失败时不写
    if not chunks:
        logger.warning(f"目录没有切出任何子块: {directory}")
        return 0

    # 文件内容一变 part_id 就变，旧块会和新块一起被召回；先按文件前缀清理
    for file_key in {chunk.metadata["id"][:FILE_KEY_LENGTH] for chunk in chunks}:
        vector_store.delete_by_file_key(file_key)

    # 写入子块，内部按 500 条分批 upsert
    vector_store.add_documents(chunks)
    # 记录单目录结果
    logger.info(f"目录 {directory} 入库 {len(chunks)} 个子块")
    # 返回本次写入数
    return len(chunks)


def _chat_loop(rag_system, conf):
    """循环读问题并生成回答，输入 exit 退出。

    :param rag_system: 已初始化的 RAGSystem
    :param conf: Config 实例，提供 VALID_SOURCES
    :return: None
    """
    # 学科列表用于提示和校验
    valid_sources = conf.VALID_SOURCES
    # 打印欢迎信息
    print("\n欢迎使用 EduRAG 交互式查询系统！")
    print(f"支持的学科类别：{valid_sources}")
    print("输入您的问题，或输入 'exit' 退出。")

    # 循环接收输入
    while True:
        # 读问题并去掉首尾空白
        query = input("\n请输入您的问题：").strip()
        # 空输入跳过，避免用空串打一次无意义的检索
        if not query:
            continue
        # 退出
        if query.lower() == "exit":
            logger.info("用户退出查询模式")
            print("再见！")
            break

        # 读学科过滤，直接回车表示不过滤
        source_filter_input = input(
            f"请输入学科类别 ({'/'.join(valid_sources)}) (直接回车默认不过滤)："
        ).strip()
        # 默认不过滤
        source_filter = None
        # 有输入才校验
        if source_filter_input:
            if source_filter_input in valid_sources:
                source_filter = source_filter_input
                logger.info(f"用户选择了学科过滤: {source_filter}")
            else:
                logger.warning(f"无效的学科类别 '{source_filter_input}'，将不过滤")
                print(f"提示：输入的学科 '{source_filter_input}' 无效，将不过滤。")

        # 单条查询失败不影响下一轮
        try:
            print("正在生成答案，请稍候...")
            answer = rag_system.generate_answer(query, source_filter=source_filter)
            # LLM 调用失败时 call_llm 返回空串，这里给用户一个明确提示
            if not answer:
                answer = "抱歉，暂时无法生成回答，请稍后重试。"
            print("-" * 30)
            print(f"问题: {query}")
            print(f"回答: {answer}")
            print("-" * 30)
        except Exception as e:
            logger.error(f"处理查询 '{query}' 时失败: {e}")
            print("抱歉，处理您的问题时遇到了错误，请稍后重试或联系管理员。")


# 仅当直接运行本文件时执行；--ingest 进入数据模式，可跟一个数据根目录
if __name__ == "__main__":
    # 去掉脚本名后的参数
    args = sys.argv[1:]
    # 带 --ingest 时只入库，剩余的第一个参数作为数据根
    if "--ingest" in args:
        # 过滤掉标志本身，最多取一个目录参数
        directories = [arg for arg in args if arg != "--ingest"]
        main(query_mode=False, directory_path=directories[0] if directories else None)
    # 否则进入交互式查询
    else:
        main()
