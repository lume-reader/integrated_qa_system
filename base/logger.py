# 记录系统运行日志，便于调试和监控
import logging
import os
from pathlib import Path

# 默认日志路径不依赖 Config：日志是底层模块，不该触发配置校验
DEFAULT_LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "app.log"


def setup_logger(log_file=DEFAULT_LOG_FILE):
    log_file = str(log_file)
    log_dir = os.path.dirname(log_file)

    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # 配置 root：各模块统一用 logging.getLogger(__name__)，
    # 日志会沿 logger 层级向上冒泡到 root，由这里的两个 handler 统一输出
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    # 带上文件名和行号：入口脚本的 logger 名固定是 __main__，靠这两项才能定位来源
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台只显示 INFO 及以上，避免 DEBUG 刷屏
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # 文件记录 DEBUG 及以上；指定 utf-8，避免 Windows 下中文乱码
    file_handler = logging.FileHandler(
        log_file,
        # mode="a", # 测试 先关
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # handler 挂在 root 上之后，第三方库的日志也会被一起收进来，
    # 统一压到 WARNING，避免它们的 DEBUG/INFO 把日志文件刷屏
    for noisy in (
        "urllib3",
        "httpx",
        "httpcore",
        "openai",
        "pymilvus",
        "pymysql",
        "redis",
        "numexpr",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logger
