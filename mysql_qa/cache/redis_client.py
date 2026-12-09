import json
import logging

import redis

# 初始化日志
logger = logging.getLogger(__name__)


class RedisClient:
    def __init__(
        self,
        REDIS_HOST,
        REDIS_PORT,
        REDIS_PASSWORD,
        REDIS_DB,
    ):
        # 连接 Redis
        try:
            self.client = redis.StrictRedis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                password=REDIS_PASSWORD,
                db=REDIS_DB,
                # 必须是 Python 的 True（原来 import 的 sympy.true 只是恰好为真值）
                decode_responses=True,
            )
            # 连接是懒建立的，ping 一次才能确认服务端真的可用
            self.client.ping()
            logger.info("Redis 连接成功")
        except redis.RedisError as e:
            # 记录连接失败
            logger.exception(f"Redis 连接失败: {e}")
            raise

    def set_data(self, key, value):
        try:
            self.client.set(key, json.dumps(value))
            logger.info(f"存储数据到 Redis: {key}")
        except redis.RedisError as e:
            # 记录存储失败
            logger.exception(f"Redis 存储失败: {e}")
            raise

    def get_data(self, key):
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except redis.RedisError as e:
            # 记录获取失败
            logger.exception(f"Redis 获取失败: {e}")
            # 返回 None
            return None

    def get_answer(self, query):
        try:
            answer = self.client.get(f"query:{query}")
            if answer:
                # 记录获取成功
                logger.info(f"从 Redis 获取答案: {query}")
                # 返回答案
                return json.loads(answer)
            return None
        except redis.RedisError as e:
            # 记录查询失败
            logger.exception(f"Redis 查询失败: {e}")
            # 返回 None
            return None

    def set_answer(self, query, answer):
        # 与 get_answer 对称：统一在这一层拼 answer: 前缀，调用方不用关心 key 格式
        self.set_data(f"query:{query}", answer)

    # 关闭连接
    def close(self):
        try:
            # 释放连接池里的连接；关闭失败只记录，不再抛出，避免掩盖业务异常
            self.client.close()
            logger.info("Redis 关闭连接成功")
        except redis.RedisError as e:
            logger.exception(f"关闭 Redis 连接异常: {e}")


if __name__ == "__main__":
    # 直接运行本文件时，把项目根目录加入 sys.path，才能导入 base 包（base 不在脚本同级）
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    # 延迟导入：Config 会校验 LLM_API_KEY，放到模块顶部会拖累 RedisClient 的导入
    from base.config import Config
    from base.logger import setup_logger

    setup_logger()
    conf = Config()

    print(conf.REDIS_HOST)
    print(conf.REDIS_PORT)
    print(conf.REDIS_DB)
    redcli = RedisClient(
        REDIS_HOST=conf.REDIS_HOST,
        REDIS_PORT=conf.REDIS_PORT,
        REDIS_PASSWORD=conf.REDIS_PASSWORD,
        REDIS_DB=conf.REDIS_DB,
    )
    logger.info(redcli.get_data("answer:333lxml的tree报错"))
