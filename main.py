# 从 base 模块导入日志初始化函数（日志实现已合并到 base/logger.py）
import logging

from base.config import Config
from base.logger import setup_logger

conf = Config()
# 先把 handler 装到 root，再用 __name__ 取本模块 logger，日志会沿层级冒泡到 root
setup_logger(conf.LOG_FILE)
logger = logging.getLogger(__name__)


def process_data(data):
    # 记录入参，DEBUG 只写入日志文件，不会刷控制台
    logger.debug(f"开始处理数据: {data}")

    # 空值校验：None、空字符串等直接返回
    if not data:
        logger.error("数据为空，无法处理。")
        return None

    # 类型校验：确保后续可以安全调用 upper()
    if not isinstance(data, str):
        logger.error("数据类型错误，需要字符串")
        return None

    # 校验通过后再转大写，并记录处理完成
    logger.info("数据处理完成")
    return data.upper()


def main():
    logger.info("程序启动")

    # 调用核心处理函数
    result = process_data("hello")

    # 根据返回值区分成功和失败
    if result is not None:
        logger.info(f"处理结果: {result}")
    else:
        logger.warning("处理失败")

    logger.info("程序结束")


# 仅当直接运行本文件时执行 main()，被其他模块 import 时不执行
if __name__ == "__main__":
    main()
