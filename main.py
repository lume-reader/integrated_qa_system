# 从 base 模块导入日志初始化函数（日志实现已合并到 base/logger.py）
# 导入 logging：按模块名取 logger
import logging

# 导入配置类
from base.config import Config
# 导入日志初始化函数
from base.logger import setup_logger

# 读取配置
conf = Config()
# 先把 handler 装到 root，再用 __name__ 取本模块 logger，日志会沿层级冒泡到 root
setup_logger(conf.LOG_FILE)
logger = logging.getLogger(__name__)


def process_data(data):
    """示例数据处理：校验入参后转大写。

    :param data: 待处理数据，仅接受非空字符串
    :return: 大写字符串；入参为空或类型不对时返回 None
    """
    # 记录入参，DEBUG 只写入日志文件，不会刷控制台
    logger.debug(f"开始处理数据: {data}")

    # 空值校验：None、空字符串等直接返回
    if not data:
        # 记录错误
        logger.error("数据为空，无法处理。")
        # 直接返回 None
        return None

    # 类型校验：确保后续可以安全调用 upper()
    if not isinstance(data, str):
        # 记录类型错误
        logger.error("数据类型错误，需要字符串")
        # 直接返回 None
        return None

    # 校验通过后再转大写，并记录处理完成
    logger.info("数据处理完成")
    # 返回转成大写的字符串
    return data.upper()


def main():
    """程序入口：调用 process_data 并记录结果。

    :return: None
    """
    # 记录启动
    logger.info("程序启动")

    # 调用核心处理函数
    result = process_data("hello")

    # 根据返回值区分成功和失败
    if result is not None:
        # 成功：记录结果
        logger.info(f"处理结果: {result}")
    # 返回 None 视为失败
    else:
        # 记录失败
        logger.warning("处理失败")

    # 记录结束
    logger.info("程序结束")


# 仅当直接运行本文件时执行 main()，被其他模块 import 时不执行
if __name__ == "__main__":
    # 进入程序入口
    main()
