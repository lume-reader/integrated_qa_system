# 记录系统运行日志，便于调试和监控
import logging
import os

from base.config import Config


def setup_logger(name, log_file=None):
    # 延迟到调用时再解析路径，避免 import 阶段就做配置校验
    if log_file is None:
        log_file = Config().LOG_FILE

    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台只显示 INFO 及以上，避免 DEBUG 刷屏
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # 文件记录 DEBUG 及以上；指定 utf-8，避免 Windows 下中文乱码
    file_handler = logging.FileHandler(
        log_file,
        mode="a",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # 不再把日志传递给 root，避免和 basicConfig 或其他 handler 重复输出
    logger.propagate = False

    return logger
