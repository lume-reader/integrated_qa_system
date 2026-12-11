# 文档入库脚本：把 rag_qa/data 下的课程资料切块写入 Milvus
#
# 流程：
#   1. 读配置并初始化日志
#   2. 解析命令行传入的数据目录，默认只处理 rag_qa/data/ai_data
#   3. 逐个目录做父子切块，得到带稳定 id 的子块
#   4. 按文件前缀清掉旧块后，批量 upsert 进集合
#
# 用法：
#   python rag_qa/ingest.py
#   python rag_qa/ingest.py rag_qa/data/test_data/java_data
#
# 目录名必须以 _data 结尾：document_process 会用目录名去掉后缀作为 source
# 重复入库时按 metadata["id"] upsert，文件内容变化产生的旧块先按 file_key 删除

# 导入 logging：按模块名取 logger
import logging
# 导入 sys：读命令行参数、直接运行时改搜索路径
import sys
# 导入 Path：锚定项目根和数据目录
from pathlib import Path

# 直接运行本文件时 sys.path[0] 是 rag_qa/，先把项目根加进来，
# 否则下面 from base.xxx / from rag_qa.xxx 会失败；被 import 时这段不执行
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 导入配置类：Milvus 和切块参数都来自 config.ini
from base.config import Config
# 导入日志初始化
from base.logger import setup_logger
# 导入文档切块：目录 -> 带稳定 id 的子块
from rag_qa.core.document_process import process_documents
# 导入向量库：负责建集合和写入子块
from rag_qa.core.vector_store import VectorStore

# 初始化日志
logger = logging.getLogger(__name__)

# 项目根：parents[0]=rag_qa, parents[1]=项目根
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# rag_qa 目录：data 相对它定位
RAG_DIR = Path(__file__).resolve().parent
# 数据根目录
DATA_DIR = RAG_DIR / "data"
# 默认只入库 ai_data，先验证链路；其他目录通过命令行参数传入
DEFAULT_DATA_DIR = DATA_DIR / "ai_data"
# 子块 id 的前 10 位就是 document_process 用 _file_key 算出的文件前缀
FILE_KEY_LENGTH = 10


# ---------------------------- 主流程 ----------------------------

def main(argv=None):
    """按命令行参数把指定目录的文档切块并写入 Milvus。

    :param argv: 目录参数列表；None 时取 sys.argv[1:]，为空则用 DEFAULT_DATA_DIR
    :return: None
    """
    # 读取配置
    conf = Config()
    # 初始化日志，后续入库日志才能落盘
    setup_logger(conf.LOG_FILE)

    # 先解析并校验目录，避免路径写错时白等模型加载
    directories = _resolve_data_dirs(argv)
    # 逐个校验：目录必须存在且以 _data 结尾
    for directory in directories:
        _validate_data_dir(directory)
    # 记录本次要处理的目录
    logger.info(f"待入库目录: {', '.join(str(d) for d in directories)}")

    # 构造向量库：加载 BGE-M3/重排模型，并建或加载集合
    vector_store = VectorStore(
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME,
        retrieval_k=conf.RETRIEVAL_K,
        candidate_m=conf.CANDIDATE_M,
    )

    # 累计本次写入的块数
    total = 0
    # 逐个目录入库
    for directory in directories:
        # 父子切块：块大小和重叠都来自配置
        chunks = process_documents(
            str(directory),
            conf.PARENT_CHUNK_SIZE,
            conf.CHILD_CHUNK_SIZE,
            conf.CHUNK_OVERLAP,
        )
        # 空目录或全部文件解析失败时跳过
        if not chunks:
            logger.warning(f"目录没有切出任何子块: {directory}")
            continue

        # 文件内容一变 part_id 就变，旧块会和新块一起被召回；先按文件前缀清理
        for file_key in {chunk.metadata["id"][:FILE_KEY_LENGTH] for chunk in chunks}:
            vector_store.delete_by_file_key(file_key)

        # 写入子块，内部按 500 条分批 upsert
        vector_store.add_documents(chunks)
        # 累计块数
        total += len(chunks)
        # 记录单目录结果
        logger.info(f"目录 {directory} 入库 {len(chunks)} 个子块")

    # 记录总结果
    logger.info(f"入库完成，共写入 {total} 个子块")


# ---------------------------- 辅助方法 ----------------------------

def _resolve_data_dirs(argv):
    """把命令行参数解析成绝对目录；不传参数时返回默认目录。

    :param argv: 目录参数列表；None 时取 sys.argv[1:]
    :return: 绝对路径的 Path 列表
    """
    # 没传 argv 时用进程参数
    arguments = sys.argv[1:] if argv is None else argv
    # 不传目录时只处理默认的 ai_data
    if not arguments:
        return [DEFAULT_DATA_DIR]

    # 相对路径按项目根解析，保证从任意工作目录启动结果一致
    directories = []
    for argument in arguments:
        # 先按普通路径处理
        directory = Path(argument)
        # 相对路径统一挂到项目根下
        if not directory.is_absolute():
            directory = PROJECT_ROOT / directory
        # 收集结果
        directories.append(directory)
    # 返回全部目录
    return directories


def _validate_data_dir(directory):
    """校验目录存在且以 _data 结尾，避免 source 元数据算错。

    :param directory: 待入库目录
    :return: None
    :raises FileNotFoundError: 目录不存在
    :raises ValueError: 目录名不以 _data 结尾
    """
    # 目录不存在直接报错，避免空跑
    if not directory.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {directory}")
    # source 由目录名去掉 _data 后缀得到，名字不对会写入错误的学科来源
    if not directory.name.endswith("_data"):
        raise ValueError(f"目录名必须以 _data 结尾: {directory}")


# 仅当直接运行本文件时执行入库
if __name__ == "__main__":
    main()
