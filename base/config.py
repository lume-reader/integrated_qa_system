# 管理系统配置，如API密钥、模型选择等

# 导入配置解析库
import configparser

# 导入系统环境变量与路径操作库
import os
from pathlib import Path

# 项目根目录：config.ini 位于根目录（不在 base/ 下），日志默认路径也以这里为基准
BASE_DIR = Path(__file__).resolve().parent.parent
# 配置文件固定放项目根目录
CONFIG_FILE = BASE_DIR / "config.ini"


class Config:
    """读取 config.ini，把各项配置暴露为实例属性。

    属性按 ini 段分组：MYSQL_* / REDIS_* / MILVUS_* / LLM_* / 检索参数 /
    应用配置，另提供拼好绝对路径的 LOG_FILE。
    """

    def __init__(self, config_file=CONFIG_FILE):
        """加载并校验配置，构造成功后可直接读属性。

        :param config_file: config.ini 路径，默认项目根目录下的 config.ini
        :raises FileNotFoundError: 配置文件不存在或不可读
        :raises RuntimeError: LLM_API_KEY 在 ini 和环境变量中都为空
        """
        # interpolation=None：密码/密钥里含 % 时不会被当成插值符而抛错
        self._config = configparser.ConfigParser(interpolation=None)

        # encoding="utf-8"：Windows 默认按 GBK 读，含中文注释的 ini 会解码失败
        # read() 对不存在的文件不报错、只返回空列表，必须显式判断，否则错误会延后成 NoOptionError
        if not self._config.read(config_file, encoding="utf-8"):
            raise FileNotFoundError(f"配置文件不存在或不可读: {config_file}")

        # MySQL 配置
        # MySQL 主机配置
        self.MYSQL_HOST = self._config.get("mysql", "host", fallback="localhost")
        # MySQL 端口（默认 3306，换端口不用改代码）
        self.MYSQL_PORT = self._config.getint("mysql", "port", fallback=3306)
        # MySQL 用户名
        self.MYSQL_USER = self._config.get("mysql", "user", fallback="root")
        # MySQL 密码：默认留空，不再硬编码弱口令，由 config.ini 提供
        self.MYSQL_PASSWORD = self._config.get("mysql", "password", fallback="")
        # MySQL 数据库名称（命名与其余 MYSQL_* 保持一致）
        self.MYSQL_DATABASE = self._config.get(
            "mysql", "database", fallback="subjects_kg"
        )

        # Redis 配置
        # Redis 主机地址
        self.REDIS_HOST = self._config.get("redis", "host", fallback="localhost")
        # Redis 端口
        self.REDIS_PORT = self._config.getint("redis", "port", fallback=6379)
        # Redis 密码：默认留空，不再硬编码弱口令
        self.REDIS_PASSWORD = self._config.get("redis", "password", fallback="")
        # Redis 数据库编号
        self.REDIS_DB = self._config.getint("redis", "db", fallback=0)

        # Milvus 配置
        # Milvus 主机地址
        self.MILVUS_HOST = self._config.get("milvus", "host", fallback="localhost")
        # Milvus 端口：key 由错写的 "post" 修正为 "port"，并用 getint 保证是 int
        self.MILVUS_PORT = self._config.getint("milvus", "port", fallback=19530)
        # Milvus 数据库名
        self.MILVUS_DATABASE_NAME = self._config.get(
            "milvus", "database_name", fallback="itcast"
        )
        # Milvus 集合名
        self.MILVUS_COLLECTION_NAME = self._config.get(
            "milvus", "collection_name", fallback="edurag_final"
        )

        # LLM 配置
        # 模型名：deepseek-flash 即 DeepSeek-V4.1-Flash（1M 上下文），兼容 OpenAI 协议
        self.LLM_MODEL = self._config.get("llm", "model", fallback="deepseek-flash")

        # 密钥：ini 留空时回落同名环境变量，避免密钥写进仓库
        self.LLM_API_KEY = self._config.get(
            "llm", "api_key", fallback=""
        ).strip() or os.environ.get("LLM_API_KEY", "")
        # 接口地址：留空时用 DeepSeek 官方地址；换供应商只改 ini 里的 base_url
        self.LLM_BASE_URL = (
            self._config.get("llm", "base_url", fallback="").strip()
            or os.environ.get("LLM_BASE_URL", "")
            or "https://api.deepseek.com"
        )

        # 缺少密钥就无法调用模型，启动时直接报清楚，不要等请求时才 401
        if not self.LLM_API_KEY:
            raise RuntimeError(
                "缺少必要的 LLM 配置: LLM_API_KEY"
                "（请在 config.ini 的 [llm] 段填写 api_key，或设置同名环境变量）"
            )

        # 检索参数
        # 父块大小
        self.PARENT_CHUNK_SIZE = self._config.getint(
            "retrieval", "parent_chunk_size", fallback=1200
        )
        # 子块大小
        self.CHILD_CHUNK_SIZE = self._config.getint(
            "retrieval", "child_chunk_size", fallback=300
        )
        # 块重叠大小
        self.CHUNK_OVERLAP = self._config.getint(
            "retrieval", "chunk_overlap", fallback=50
        )
        # 检索返回数量
        self.RETRIEVAL_K = self._config.getint("retrieval", "retrieval_k", fallback=5)
        # 最终候选数量
        self.CANDIDATE_M = self._config.getint("retrieval", "candidate_m", fallback=2)

        # 应用配置
        # 有效来源：ini 里用英文逗号分隔
        # 替代 eval —— eval 可执行任意代码，且 fallback 传 list 时还会直接 TypeError
        raw_sources = self._config.get(
            "app", "valid_sources", fallback="ai,java,test,ops,bigdata"
        )
        self.VALID_SOURCES = [s.strip() for s in raw_sources.split(",") if s.strip()]
        # 客服电话
        self.CUSTOMER_SERVICE_PHONE = self._config.get(
            "app", "customer_service_phone", fallback="12345678"
        )

        # 日志文件路径：统一拼成项目根目录下的绝对路径，避免从不同工作目录启动写到不同位置
        self.LOG_FILE = str(
            BASE_DIR / self._config.get("logger", "log_file", fallback="logs/app.log")
        )


if __name__ == "__main__":
    # 构造配置，顺便校验 config.ini
    conf = Config()
    # 打印关键配置，确认读取结果
    print(conf.LLM_MODEL, conf.LLM_BASE_URL, conf.LOG_FILE)
