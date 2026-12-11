# rag_qa/core/prompts.py
# 集中管理 RAG 链路用到的 Prompt 模板:
#   rag_prompt           最终回答
#   hyde_prompt          查询增强: 生成假设答案 (HyDE)
#   subquery_prompt      查询增强: 复杂问题拆成最多两个子查询
#   backtracking_prompt  查询增强: 具体问题抽象成通用问题 (step-back)

# langchain 0.3 里 langchain.prompts 只是兼容层, 直接依赖 langchain-core
# (requirements.txt 已固定 langchain-core==0.3.55)
from langchain_core.prompts import PromptTemplate


class RAGPrompts:
    """RAG 链路用到的 Prompt 模板集合。

    全部用 staticmethod: 模板无状态, 每次返回新的 PromptTemplate, 并发调用安全。
    """

    # ---------------------------- 最终回答 ----------------------------

    @staticmethod
    def rag_prompt():
        """构建最终回答模板。

        {phone} 是兜底话术的占位符, 调用方必须传(建议用 Config.CUSTOMER_SERVICE_PHONE 做 partial),
        漏传会在 format 时抛 KeyError。

        :return: 含 context/question/phone 三个变量的 PromptTemplate
        """
        # 原则: 有上下文必须基于上下文; 上下文为空才允许用模型自身知识, 防止无检索时凭空编造
        # 约束输出语言与长度, 并禁止超出上下文编造
        return PromptTemplate(
            template=(
                "你是一个智能助手，帮助用户回答问题。\n"
                "如果提供了上下文，请严格基于上下文回答；上下文为空时，才可以依据你自己的知识回答。\n"
                "如果答案来自上下文，请在回答中说明。\n"
                "请用中文、简洁地回答，不要编造上下文里没有的事实。\n\n"
                "上下文: {context}\n"
                "问题: {question}\n\n"
                "如果无法回答，请回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”\n"
                "回答:"
            ),
            input_variables=["context", "question", "phone"],  # 声明三个占位符
        )

    # ---------------------------- 查询增强 ----------------------------

    @staticmethod
    def hyde_prompt():
        """构建 HyDE 模板：先让模型写一段"假设答案"，再用它去向量检索。

        :return: 含 query 变量的 PromptTemplate
        """
        # 指令要的是答案内容, 不是角色扮演("假设你是用户"会让输出变成"我想了解…")
        # 限制 100 字以内: 太长会把无关内容带进检索向量, 反而降低召回
        return PromptTemplate(
            template=(
                "请针对下面的问题写一段可能的答案，用于向量检索。\n"
                "要求：直接给出结论和关键信息，不要分点，不要解释你在做什么，控制在 100 字以内。\n\n"
                "问题: {query}\n"
                "假设答案:"
            ),
            input_variables=["query"],  # 只声明 query 一个占位符
        )

    @staticmethod
    def subquery_prompt():
        """构建复杂问题拆分模板：拆成最多两个子查询，一行一个。

        :return: 含 query 变量的 PromptTemplate
        """
        # 只要子查询文本, 一行一个, 方便调用方 text.strip().splitlines() 解析
        # 注意示例的格式必须和规则一致(一行一个), 否则模型会照示例输出逗号分隔的一行
        # 最多两个: 子查询越多, 检索噪声和 token 成本越大
        return PromptTemplate(
            template=(
                "将下面的复杂查询拆成最多两个子查询，每行一个，"
                "只输出子查询本身，不要编号、不要解释。\n\n"
                "示例：\n"
                "原始查询：Milvus 和 Zilliz Cloud 在功能上有什么不同？\n"
                "子查询：\n"
                "Milvus 有哪些功能？\n"
                "Zilliz Cloud 有哪些功能？\n\n"
                "查询: {query}\n"
                "子查询:"
            ),
            input_variables=["query"],  # 只声明 query 一个占位符
        )

    @staticmethod
    def backtracking_prompt():
        """构建 step-back 模板：把具体问题抽象成更通用的技术问题。

        :return: 含 query 变量的 PromptTemplate
        """
        # 把"具体到某个数据集/场景"的问题抽象成更通用的能力问题,
        # 再用通用问题的检索结果补足上下文, 解决具体问题召回不到文档的情况
        # 只要一个问题: 回溯的作用是扩大召回面, 输出多个反而会稀释检索意图
        return PromptTemplate(
            template=(
                "将下面的具体问题抽象成一个更通用的技术问题，只输出这一个问题，不要解释。\n\n"
                "示例：\n"
                "原始查询：我有一个包含 100 亿条记录的数据集，"
                "想把它存储到 Milvus 中进行查询，可以吗？\n"
                "回退问题：Milvus 支持的最大数据规模和查询性能如何？\n\n"
                "查询: {query}\n"
                "回退问题:"
            ),
            input_variables=["query"],  # 只声明 query 一个占位符
        )


if __name__ == "__main__":
    # 冒烟测试: 构造 + 渲染全部模板, 不调用任何模型(不花钱、不依赖网络)
    # 只验证三件事: 模板能建出来、占位符与入参完全一致、渲染后没有残留的 {xxx}

    # 每个用例: 名称、模板实例、渲染入参
    cases = [
        # (名称, 模板, 入参)
        (
            "rag",
            RAGPrompts.rag_prompt(),
            {
                "context": "Milvus 是一款开源向量数据库，支持 HNSW、IVF 等索引。",
                "question": "Milvus 支持哪些索引？",
                "phone": "12345678",
            },
        ),
        # 上下文为空是"FAQ 未命中、没有检索结果"的真实路径, 单独验证一次
        (
            "rag(空上下文)",
            RAGPrompts.rag_prompt(),
            {"context": "", "question": "什么是向量检索？", "phone": "12345678"},
        ),
        (
            "hyde",
            RAGPrompts.hyde_prompt(),
            {"query": "Milvus 支持哪些索引类型？"},
        ),
        (
            "subquery",
            RAGPrompts.subquery_prompt(),
            {"query": "Milvus 和 Zilliz Cloud 在功能上有什么不同？"},
        ),
        (
            "backtracking",
            RAGPrompts.backtracking_prompt(),
            {
                "query": "我有一个包含 100 亿条记录的数据集，想把它存储到 Milvus 中进行查询。可以吗？"
            },
        ),
    ]

    # 逐个模板做冒烟测试
    for name, prompt, kwargs in cases:
        # 模板声明的变量必须和调用方实际传入的完全一致:
        # 少了会在 format 时 KeyError, 多了说明模板里有没用到的入参(通常是把变量名写错了)
        assert set(prompt.input_variables) == set(kwargs), f"[{name}] 变量不匹配"

        # 用入参渲染模板
        text = prompt.format(**kwargs)

        # 渲染后不应再有未替换的 {xxx}: 有的话通常是模板里写了花括号但没声明成 input_variables
        assert "{" not in text and "}" not in text, f"[{name}] 存在未替换的占位符"

        # 打印用例名
        print(f"{'=' * 18} {name} {'=' * 18}")
        # 打印渲染结果
        print(text)
        # 空一行，方便阅读
        print()
