# 记录系统运行日志，便于调试和监控
# 导入日志模块：创建 logger、handler 和 formatter
import logging
# 导入 os：创建日志目录、拆出目录名
import os
# 导入 Path：拼接默认日志路径
from pathlib import Path

# 默认日志路径不依赖 Config：日志是底层模块，不该触发配置校验
DEFAULT_LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "app.log"


def setup_logger(log_file=DEFAULT_LOG_FILE):
    """初始化全局日志：给 root logger 挂控制台 + 文件两个 handler。

    重复调用安全：root 上已有 handler 时直接返回，避免同一行日志输出多次。
    第三方库日志也会冒泡到 root，这里顺手把常见噪声 logger 压到 WARNING。

    :param log_file: 日志文件路径，默认项目根目录下的 logs/app.log
    :return: 配置好的 root logger；业务模块仍用 logging.getLogger(__name__)
    """
    # 统一转字符串，后面 os.path 只接受 str
    log_file = str(log_file)
    # 取出日志文件所在目录
    log_dir = os.path.dirname(log_file)

    # 目录为空说明只给了文件名，直接用当前工作目录
    if log_dir:
        # 递归创建目录；exist_ok=True 表示已存在不报错
        os.makedirs(log_dir, exist_ok=True)

    # 配置 root：各模块统一用 logging.getLogger(__name__)，
    # 日志会沿 logger 层级向上冒泡到 root，由这里的两个 handler 统一输出
    logger = logging.getLogger()
    # root 放行 DEBUG，具体级别再由各 handler 过滤
    logger.setLevel(logging.DEBUG)

    # 已有 handler 说明初始化过，直接复用，避免重复输出
    if logger.handlers:
        # 返回现有 root logger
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
        mode="a",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # 控制台和文件都挂到 root 上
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

    # 返回配置好的 root logger
    return logger
