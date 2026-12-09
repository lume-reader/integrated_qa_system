# mysql_qa/main.py
# MySQL + Redis + BM25 的问答入口: 先用 BM25 召回 FAQ 答案, 未命中再由上层转 RAG

import logging
import sys
import time
from pathlib import Path

# 直接运行本文件时, 把项目根目录加入 sys.path, 否则 base 包找不到
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from base.config import Config
from base.logger import setup_logger
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search

logger = logging.getLogger(__name__)

# 未命中 FAQ 时的占位答案, 是否转 RAG 由上层决定
NO_ANSWER = "SQL未找到答案"


class MySQLQASystem:
    def __init__(self, conf):
        self.mysql_client = MySQLClient(
            MYSQL_HOST=conf.MYSQL_HOST,
            MYSQL_PORT=conf.MYSQL_PORT,
            MYSQL_USER=conf.MYSQL_USER,
            MYSQL_PASSWORD=conf.MYSQL_PASSWORD,
            MYSQL_DATABASE=conf.MYSQL_DATABASE,
        )

        self.redis_client = RedisClient(
            REDIS_HOST=conf.REDIS_HOST,
            REDIS_PORT=conf.REDIS_PORT,
            REDIS_PASSWORD=conf.REDIS_PASSWORD,
            REDIS_DB=conf.REDIS_DB,
        )

        self.bm25_search = BM25Search(
            redis_client=self.redis_client, mysql_client=self.mysql_client
        )

    def query(self, query):
        start_time = time.time()

        logger.info(f"处理查询: {query}")

        # search 返回单值: 没有可靠答案时是 None
        answer = self.bm25_search.search(query)

        if answer:
            logger.info("MySQL 答案命中")
        else:
            logger.warning("SQL中未找到答案, 需要调用RAG系统")
            answer = NO_ANSWER

        logger.info(f"查询处理耗时 {time.time() - start_time:.2f}秒")

        return answer

    def close(self):
        # 两个连接都要显式释放, 关闭失败由各自 close() 内部记录
        self.mysql_client.close()
        self.redis_client.close()


def main():
    conf = Config()

    # 先把 handler 装到 root, 之后所有 getLogger(__name__) 才能落盘
    setup_logger(conf.LOG_FILE)

    mysql_system = None
    try:
        # 构造放进 try: 连不上 MySQL/Redis 时要能进 except 和 finally
        mysql_system = MySQLQASystem(conf)

        print("\n欢迎使用 MySQL 问答系统！")
        print("输入查询进行问答，输入 'exit' 退出。")

        while True:
            query = input("\n输入查询: ").strip()

            if query.lower() == "exit":
                logger.info("退出 MySQL 系统")
                print("再见！")
                break

            # 空输入跳过, 避免用空串打一次无意义的检索
            if not query:
                logger.info("输入为空, 请重新输入")
                continue

            answer = mysql_system.query(query)
            print(f"\n答案: {answer}")
    except Exception as e:
        # 初始化失败和查询失败都落到这里, exception 会带上堆栈写进日志文件
        logger.exception(f"系统错误: {e}")
        print(f"发生错误: {e}")

    finally:
        # 初始化中途失败时 mysql_system 还是 None
        if mysql_system is not None:
            mysql_system.close()


if __name__ == "__main__":
    main()
