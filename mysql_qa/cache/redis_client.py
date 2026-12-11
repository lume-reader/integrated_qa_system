# MySQL 问答链路的 Redis 缓存封装
#
# 职责：
#   1. 通用读写：值统一 JSON 序列化，读失败按未命中返回 None
#   2. FAQ 答案缓存：key 统一为 query:<问题>，供 BM25 检索复用答案
#
# 写失败记日志后原样抛出，读失败只返回 None，不中断 FAQ 主流程

# 导入 JSON：把 Python 对象序列化成字符串再存 Redis
import json
# 导入日志模块：记录连接与读写结果
import logging

# 导入 redis 客户端库
import redis

# 初始化日志
logger = logging.getLogger(__name__)


class RedisClient:
    """Redis 读写封装：值统一 JSON 序列化；FAQ 答案按 query:<问题> 存取。"""

    # ---------------------------- 初始化 ----------------------------

    def __init__(
        self,
        REDIS_HOST,
        REDIS_PORT,
        REDIS_PASSWORD,
        REDIS_DB,
    ):
        """建立 Redis 连接，并 ping 一次确认服务端真的可用。

        :param REDIS_HOST: Redis 主机地址
        :param REDIS_PORT: Redis 端口
        :param REDIS_PASSWORD: Redis 密码，空字符串表示无密码
        :param REDIS_DB: Redis 数据库编号
        :raises redis.RedisError: 连接或认证失败，记录日志后原样抛出
        """
        # 连接 Redis
        try:
            # 创建 StrictRedis 客户端（连接池懒建立）
            self.client = redis.StrictRedis(
                host=REDIS_HOST,  # 主机地址
                port=REDIS_PORT,  # 端口
                password=REDIS_PASSWORD,  # 密码
                db=REDIS_DB,  # 数据库编号
                # 必须是 Python 的 True（原来 import 的 sympy.true 只是恰好为真值）
                decode_responses=True,  # 返回 str 而不是 bytes
            )
            # 连接是懒建立的，ping 一次才能确认服务端真的可用
            self.client.ping()
            # 记录连接成功
            logger.info("Redis 连接成功")
        # 只捕获 redis 自己的异常
        except redis.RedisError as e:
            # 记录连接失败
            logger.exception(f"Redis 连接失败: {e}")
            # 原样抛出，让上层知道初始化失败
            raise

    # ---------------------------- 通用读写 ----------------------------

    def set_data(self, key, value):
        """把可 JSON 序列化的值写入 key，覆盖旧值。

        :param key: 缓存键
        :param value: 任意可 json.dumps 的对象
        :return: None
        :raises redis.RedisError: 写入失败
        """
        # 写入失败时统一记日志并抛出
        try:
            # 先 JSON 序列化，再写入字符串
            self.client.set(key, json.dumps(value))
            # 记录写入成功
            logger.info(f"存储数据到 Redis: {key}")
        # 捕获 Redis 写入异常
        except redis.RedisError as e:
            # 记录存储失败
            logger.exception(f"Redis 存储失败: {e}")
            # 原样抛出
            raise

    def get_data(self, key):
        """读取 key 并反序列化。

        :param key: 缓存键
        :return: 反序列化后的对象；key 不存在或读取失败时返回 None
        """
        # 读取失败按未命中处理，不让缓存问题中断主流程
        try:
            # 取原始字符串
            data = self.client.get(key)
            # 有值才反序列化，空值直接返回 None
            return json.loads(data) if data else None
        # 捕获 Redis 读取异常
        except redis.RedisError as e:
            # 记录获取失败
            logger.exception(f"Redis 获取失败: {e}")
            # 返回 None
            return None

    # ---------------------------- FAQ 答案缓存 ----------------------------

    def get_answer(self, query):
        """按 FAQ 问题取缓存答案。

        :param query: 用户问题（调用方已 strip）
        :return: 命中时返回答案对象；未命中或读取失败返回 None
        """
        # 读取失败同样按未命中处理
        try:
            # 用 query: 前缀拼出缓存键
            answer = self.client.get(f"query:{query}")
            # 命中才反序列化
            if answer:
                # 记录获取成功
                logger.info(f"从 Redis 获取答案: {query}")
                # 返回答案
                return json.loads(answer)
            # 未命中返回 None
            return None
        # 捕获 Redis 查询异常
        except redis.RedisError as e:
            # 记录查询失败
            logger.exception(f"Redis 查询失败: {e}")
            # 返回 None
            return None

    def set_answer(self, query, answer):
        """缓存 FAQ 答案，key 与 get_answer 保持同一格式（query:<问题>）。

        :param query: 用户问题
        :param answer: 答案对象，需可 JSON 序列化
        :return: None
        """
        # 与 get_answer 对称：统一在这一层拼 query: 前缀，调用方不用关心 key 格式
        self.set_data(f"query:{query}", answer)

    # ---------------------------- 关闭 ----------------------------

    def close(self):
        """关闭连接、释放连接池；失败只记日志不抛出。"""
        # 关闭失败不向上抛，避免掩盖业务异常
        try:
            # 释放连接池里的连接；关闭失败只记录，不再抛出，避免掩盖业务异常
            self.client.close()
            # 记录关闭成功
            logger.info("Redis 关闭连接成功")
        # 捕获关闭阶段的异常
        except redis.RedisError as e:
            # 只记日志
            logger.exception(f"关闭 Redis 连接异常: {e}")


if __name__ == "__main__":
    # 直接运行本文件时，把项目根目录加入 sys.path，才能导入 base 包（base 不在脚本同级）
    import sys
    from pathlib import Path

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    # 延迟导入：Config 会校验 LLM_API_KEY，放到模块顶部会拖累 RedisClient 的导入
    from base.config import Config
    from base.logger import setup_logger

    # 先初始化日志，后续连接日志才能落盘
    setup_logger()
    # 读取配置
    conf = Config()

    # 打印关键配置，确认读到的值
    print(conf.REDIS_HOST)
    print(conf.REDIS_PORT)
    print(conf.REDIS_DB)
    # 用配置构造客户端
    redcli = RedisClient(
        REDIS_HOST=conf.REDIS_HOST,
        REDIS_PORT=conf.REDIS_PORT,
        REDIS_PASSWORD=conf.REDIS_PASSWORD,
        REDIS_DB=conf.REDIS_DB,
    )
    # 随便读一个已有的 key 验证读写链路
    logger.info(redcli.get_data("answer:333lxml的tree报错"))
