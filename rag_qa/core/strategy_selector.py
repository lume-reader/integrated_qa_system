# 选择合适的检索策略
#
# 链路位置：上游判定走 RAG 后，由本模块决定用哪种检索增强
#   1. 直接检索：不做增强，直接混合召回
#   2. 假设文档嵌入（HyDE）：先让 LLM 写一段假设答案再检索
#   3. 子查询检索：复杂查询拆成多个子查询，分别检索后合并
#   4. 回溯问题检索：具体问题抽象成通用问题，再检索
#
# 四种策略名统一成模块常量，上游按名字分派检索流程；模型调用失败一律兜底直接检索

# 导入 logging：按模块名取 logger
import logging

# 直接运行本文件时 sys.path[0] 是 core/ 目录，先把项目根加进来，
# 否则下面 from base.xxx 会失败；被 import 时这段不执行
if __name__ == "__main__":
    # 导入 sys：修改模块搜索路径
    import sys

    # 导入 Path：定位项目根目录
    from pathlib import Path

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 导入 PromptTemplate：拼策略选择提示词
# langchain 0.3 里 langchain.prompts 只是兼容层，直接依赖 langchain-core
from langchain_core.prompts import PromptTemplate

# 导入 OpenAI 客户端：DeepSeek 等供应商都兼容 OpenAI 协议
from openai import OpenAI

# 导入配置类：密钥、接口地址、模型名统一从 config.ini 读
from base.config import Config

# 初始化日志
logger = logging.getLogger(__name__)

# 四种检索策略名：上游按这个名字分派检索流程，别处不要再另写一套字面量
STRATEGY_DIRECT = "直接检索"
STRATEGY_HYDE = "假设文档嵌入"
STRATEGY_SUBQUERY = "子查询检索"
STRATEGY_BACKTRACKING = "回溯问题检索"

# 允许模型返回的全部策略：用于收敛模型输出，顺序与 Prompt 里的编号一致
STRATEGY_NAMES = (
    STRATEGY_DIRECT,
    STRATEGY_HYDE,
    STRATEGY_SUBQUERY,
    STRATEGY_BACKTRACKING,
)

# 策略选择只要一个确定答案，温度压低减少随机性
LLM_TEMPERATURE = 0.1


class StrategySelector:
    """用 LLM 为查询选择检索增强策略。

    四种策略名由模块常量统一给出；模型返回任何异常内容都收敛成
    直接检索，保证上游总能拿到可用的策略，不会因一次 API 失败中断。
    """

    # ---------------------------- 初始化 ----------------------------

    def __init__(self):
        """连接 LLM 并准备策略选择模板。

        :raises RuntimeError: config.ini 和环境变量里都没有 LLM_API_KEY
        """
        # 读取配置：密钥缺失时 Config 会直接报清楚，不用等请求时 401
        conf = Config()
        # OpenAI 兼容客户端：换供应商只改 config.ini 的 base_url
        self.client = OpenAI(api_key=conf.LLM_API_KEY, base_url=conf.LLM_BASE_URL)
        # 模型名同样来自配置，不写死
        self.model = conf.LLM_MODEL
        # 模板只建一次，后续每条查询复用
        self.strategy_prompt_template = self._get_strategy_prompt()

    # ---------------------------- 对外入口 ----------------------------

    def select_strategy(self, query):
        """为单条查询选择检索策略。

        :param query: 用户查询
        :return: STRATEGY_NAMES 中的一个策略名；查询为空或调用失败时兜底为直接检索
        """
        # 空查询没必要调模型，直接兜底，省一次请求
        if not query or not str(query).strip():
            logger.warning(f"查询为空，兜底为{STRATEGY_DIRECT}")
            return STRATEGY_DIRECT

        # 渲染模板后调用 LLM，拿回模型原始输出
        raw = self.call_llm(self.strategy_prompt_template.format(query=query))
        # DEBUG 只写日志文件：模型输出和预期不一致时，能对照原文调 Prompt
        logger.debug(f"策略选择原始输出: {raw!r}")
        # 模型可能带解释或标点，统一收敛成四种策略名之一
        strategy = self._normalize_strategy(raw)
        # 记录本次选择，排查检索效果时能直接看到走的是哪条链路
        logger.info(f"为查询 '{query}' 选择的检索策略：{strategy}")
        return strategy

    def call_llm(self, prompt):
        """对外的 LLM 调用入口：策略选择、答案生成和查询增强都走这里。

        全链路共用一个客户端，换供应商只改 config.ini。

        :param prompt: 已渲染的提示词
        :return: 模型返回文本；调用失败或没有候选时返回空串，由上层兜底
        """
        try:
            # 模型名、地址、密钥都来自配置，这里只负责发请求
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},
                    {"role": "user", "content": prompt},
                ],
                # 温度压低，查询增强和答案生成都更稳定，减少随机性
                temperature=LLM_TEMPERATURE,
            )
            # 个别供应商可能返回空 choices，取不到内容就交给上层兜底
            if not completion.choices:
                return ""
            # 正常情况返回模型文本
            return completion.choices[0].message.content
        except Exception as e:
            # 网络、鉴权、额度问题都归到这里，不让检索链路中断
            logger.error(f"LLM 调用失败: {e}")
            return ""

    # ---------------------------- 主流程调用的辅助方法 ----------------------------

    def _normalize_strategy(self, raw):
        """把模型输出收敛成四种策略名之一。

        :param raw: LLM 返回的原始文本
        :return: STRATEGY_NAMES 中的一个；无法识别时兜底为直接检索
        """
        # 模型偶尔会带“策略：”或换行，先去掉首尾空白
        text = (raw or "").strip()
        # 输出里出现哪个策略名就用哪个，兼容“假设文档嵌入检索”这种多写一个字的情况
        for name in STRATEGY_NAMES:
            if name in text:
                return name
        # 认不出来说明模型跑偏，记下原文方便回头调 Prompt，同时兜底
        logger.warning(f"无法识别的策略输出，兜底为{STRATEGY_DIRECT}: {raw!r}")
        return STRATEGY_DIRECT

    def _get_strategy_prompt(self):
        """构建策略选择模板：让模型在四种检索增强策略里选一个。

        :return: 含 query 变量的 PromptTemplate
        """
        # 只要策略名，不要分析过程；把适用场景和示例写全，减少模型自由发挥
        return PromptTemplate(
            template=(
                "你是一个智能助手，负责分析用户查询 {query}，"
                "并从以下四种检索增强策略中选择一个最适合的策略，"
                "直接返回策略名称，不需要解释过程。\n\n"
                "以下是几种检索增强策略及其适用场景：\n\n"
                "1. 直接检索：\n"
                "   - 描述：对用户查询直接进行检索，不进行任何增强处理。\n"
                "   - 适用场景：查询意图明确，需要从知识库中检索特定信息的问题。\n"
                "   - 示例：\n"
                "     - 查询：AI 学科学费是多少？ 策略：直接检索\n"
                "     - 查询：JAVA 的课程大纲是什么？ 策略：直接检索\n"
                "2. 假设文档嵌入检索：\n"
                "   - 描述：使用 LLM 生成一个假设的答案，然后基于假设答案进行检索。\n"
                "   - 适用场景：查询较为抽象，直接检索效果不佳的问题。\n"
                "   - 示例：\n"
                "     - 查询：人工智能在教育领域的应用有哪些？ 策略：假设文档嵌入\n"
                "3. 子查询检索：\n"
                "   - 描述：将复杂的用户查询拆分为多个简单的子查询，"
                "分别检索并合并结果。\n"
                "   - 适用场景：查询涉及多个实体或方面，需要分别检索不同信息的问题。\n"
                "   - 示例：\n"
                "     - 查询：比较 Milvus 和 Zilliz Cloud 的优缺点。 策略：子查询检索\n"
                "4. 回溯问题检索：\n"
                "   - 描述：将复杂的用户查询转化为更基础、更易于检索的问题，"
                "然后进行检索。\n"
                "   - 适用场景：查询较为复杂，需要简化后才能有效检索的问题。\n"
                "   - 示例：\n"
                "     - 查询：我有一个包含 100 亿条记录的数据集，"
                "想把它存储到 Milvus 中进行查询。可以吗？ 策略：回溯问题检索\n\n"
                "根据用户查询 {query}，直接返回最适合的策略名称，例如「直接检索」。"
                "不要输出任何分析过程或其他内容。\n"
            ),
            input_variables=["query"],  # 只声明 query 一个占位符
        )


if __name__ == "__main__":
    # 导入日志初始化：和项目其他入口保持一致，日志路径来自 config.ini
    from base.logger import setup_logger

    # 读取配置
    conf = Config()
    # 初始化日志
    setup_logger(conf.LOG_FILE)

    # 构造策略选择器
    selector = StrategySelector()

    # 实测一条查询：会真实调用 LLM，需要联网且 api_key 可用
    print(selector.select_strategy("Mysql数据库能不能支持100w个样本的插入"))
