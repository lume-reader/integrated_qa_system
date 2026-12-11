# mysql_qa/main.py
# MySQL + Redis + BM25 的问答入口: 先用 BM25 召回 FAQ 答案, 未命中再由上层转 RAG

# 导入日志模块
import logging
# 导入 sys：直接运行时改模块搜索路径
import sys
# 导入 time：统计单次查询耗时
import time
# 导入 Path：定位项目根目录
from pathlib import Path

# 直接运行本文件时, 把项目根目录加入 sys.path, 否则 base 包找不到
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 导入配置类
from base.config import Config
# 导入日志初始化
from base.logger import setup_logger
# 导入 Redis 封装
from mysql_qa.cache.redis_client import RedisClient
# 导入 MySQL 封装
from mysql_qa.db.mysql_client import MySQLClient
# 导入 BM25 检索器
from mysql_qa.retrieval.bm25_search import BM25Search

# 初始化日志
logger = logging.getLogger(__name__)

# 未命中 FAQ 时的占位答案, 是否转 RAG 由上层决定
NO_ANSWER = "SQL未找到答案"


class MySQLQASystem:
    """MySQL FAQ 问答入口：BM25 召回，未命中返回占位答案交给上层转 RAG。"""

    # ---------------------------- 初始化 ----------------------------

    def __init__(self, conf):
        """建立 MySQL/Redis 连接并初始化 BM25 检索器。

        :param conf: Config 实例，提供 MYSQL_* / REDIS_* 配置
        """
        # 构造 MySQL 客户端
        self.mysql_client = MySQLClient(
            MYSQL_HOST=conf.MYSQL_HOST,  # 主机
            MYSQL_PORT=conf.MYSQL_PORT,  # 端口
            MYSQL_USER=conf.MYSQL_USER,  # 用户名
            MYSQL_PASSWORD=conf.MYSQL_PASSWORD,  # 密码
            MYSQL_DATABASE=conf.MYSQL_DATABASE,  # 库名
        )

        # 构造 Redis 客户端
        self.redis_client = RedisClient(
            REDIS_HOST=conf.REDIS_HOST,  # 主机
            REDIS_PORT=conf.REDIS_PORT,  # 端口
            REDIS_PASSWORD=conf.REDIS_PASSWORD,  # 密码
            REDIS_DB=conf.REDIS_DB,  # 库编号
        )

        # 构造 BM25 检索器（内部会加载题库并建索引）
        self.bm25_search = BM25Search(
            redis_client=self.redis_client, mysql_client=self.mysql_client
        )

    # ---------------------------- 对外入口 ----------------------------

    def query(self, query):
        """处理一条用户问题。

        :param query: 用户输入的问题
        :return: 命中的 FAQ 答案；未命中返回 NO_ANSWER 占位串
        """
        # 记录开始时间，用于统计耗时
        start_time = time.time()

        # 记录本次查询
        logger.info(f"处理查询: {query}")

        # search 返回单值: 没有可靠答案时是 None
        answer = self.bm25_search.search(query)

        # 命中 FAQ
        if answer:
            # 记录命中
            logger.info("MySQL 答案命中")
        # 未命中 FAQ
        else:
            # 记录需要转 RAG
            logger.warning("SQL中未找到答案, 需要调用RAG系统")
            # 用占位答案返回给上层
            answer = NO_ANSWER

        # 记录本次查询耗时
        logger.info(f"查询处理耗时 {time.time() - start_time:.2f}秒")

        # 返回答案
        return answer

    # ---------------------------- 关闭 ----------------------------

    def close(self):
        """释放 MySQL 与 Redis 连接。

        :return: None
        """
        # 两个连接都要显式释放, 关闭失败由各自 close() 内部记录
        self.mysql_client.close()
        self.redis_client.close()


# ---------------------------- 命令行入口 ----------------------------

def main():
    """命令行入口：初始化系统并循环接收查询，输入 exit 退出。

    :return: None
    """
    # 读取配置
    conf = Config()

    # 先把 handler 装到 root, 之后所有 getLogger(__name__) 才能落盘
    setup_logger(conf.LOG_FILE)

    # 先置空：构造失败时 finally 里好判断
    mysql_system = None
    # 整个交互过程统一兜底
    try:
        # 构造放进 try: 连不上 MySQL/Redis 时要能进 except 和 finally
        mysql_system = MySQLQASystem(conf)

        # 打印欢迎语
        print("\n欢迎使用 MySQL 问答系统！")
        # 打印退出方式
        print("输入查询进行问答，输入 'exit' 退出。")

        # 循环接收用户输入
        while True:
            # 读一行并去掉首尾空白
            query = input("\n输入查询: ").strip()

            # 输入 exit 退出
            if query.lower() == "exit":
                # 记录退出
                logger.info("退出 MySQL 系统")
                # 打印再见
                print("再见！")
                # 跳出循环
                break

            # 空输入跳过, 避免用空串打一次无意义的检索
            if not query:
                # 记录空输入
                logger.info("输入为空, 请重新输入")
                # 进入下一轮
                continue

            # 处理查询
            answer = mysql_system.query(query)
            # 打印答案
            print(f"\n答案: {answer}")
    # 初始化失败和查询失败都落到这里
    except Exception as e:
        # 初始化失败和查询失败都落到这里, exception 会带上堆栈写进日志文件
        logger.exception(f"系统错误: {e}")
        # 控制台也提示一下
        print(f"发生错误: {e}")

    # 无论正常退出还是异常，都要释放连接
    finally:
        # 初始化中途失败时 mysql_system 还是 None
        if mysql_system is not None:
            # 关闭两个连接
            mysql_system.close()


# 仅当直接运行本文件时执行 main()
if __name__ == "__main__":
    main()
