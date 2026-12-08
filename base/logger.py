# 记录系统运行日志，便于调试和监控
import logging
import os
from pathlib import Path

# 默认日志路径不依赖 Config：日志是底层模块，不该触发配置校验
DEFAULT_LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "app.log"


def setup_logger(log_file=DEFAULT_LOG_FILE, name="EduRAG"):
    log_file = str(log_file)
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
