# 整合RAG流程，生成最终回答
#
# 完整链路：
#   1. 分类：通用知识不检索，直接用 LLM 作答；专业咨询走 RAG
#   2. 选策略：StrategySelector 在直接检索 / 假设文档嵌入 / 子查询 / 回溯里选一个
#   3. 检索：按策略做查询增强，再交给向量库混合召回 + 重排
#   4. 生成：检索到的父块拼成 context，套 RAG 模板让 LLM 回答
#
# vector_store 和 llm 都由外部注入，方便替换和测试；llm 不传时复用策略选择器的客户端

# 导入 logging：按模块名取 logger
import logging

# 导入 time：统计单次查询的整条链路耗时
import time

# 直接运行本文件时 sys.path[0] 是 core/ 目录，先把项目根加进来，
# 否则下面 from rag_qa.xxx 会失败；被 import 时这段不执行
if __name__ == "__main__":
    # 导入 sys：修改模块搜索路径
    import sys

    # 导入 Path：定位项目根目录
    from pathlib import Path

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 导入配置类：兜底话术里的客服电话来自 config.ini
from base.config import Config

# 导入 RAG 提示词模板：最终回答、HyDE、子查询、回溯
from rag_qa.core.prompts import RAGPrompts

# 导入查询分类器：判断走通用知识还是专业咨询
from rag_qa.core.query_classifier import QueryClassifier

# 导入策略选择器及三种增强策略名：直接检索是兜底分支，不用单独引用
from rag_qa.core.strategy_selector import (
    STRATEGY_BACKTRACKING,
    STRATEGY_HYDE,
    STRATEGY_SUBQUERY,
    StrategySelector,
)

# 初始化日志
logger = logging.getLogger(__name__)

# 查询分类结果：通用知识直接作答，其余（专业咨询）走 RAG
# 名字必须和 query_classifier 的 LABEL_TO_ID 键保持一致
CATEGORY_GENERAL = "通用知识"


class RAGSystem:
    """专业咨询的 RAG 主链路：分类 → 选策略 → 检索 → 生成回答。

    vector_store 负责混合召回与重排，llm 是“提示词进、文本出”的调用函数；
    llm 不传时复用策略选择器的客户端，整个系统只有一个 LLM 连接。
    """

    # ---------------------------- 初始化 ----------------------------

    def __init__(self, vector_store, llm=None):
        """保存依赖并初始化分类器、策略选择器和提示词模板。

        :param vector_store: VectorStore 实例，负责混合召回和重排
        :param llm: 可选的 LLM 调用函数；不传时用策略选择器的 call_llm
        """
        # 向量数据库对象
        self.vector_store = vector_store

        # 策略选择器内部持有唯一的 LLM 客户端
        self.strategy_selector = StrategySelector()

        # 未显式注入调用函数时复用同一个客户端，避免重复建连接
        self.llm = llm if llm is not None else self.strategy_selector.call_llm

        # 读取配置：客服电话用于拼兜底话术
        conf = Config()
        # 客服电话
        self.phone = conf.CUSTOMER_SERVICE_PHONE

        # 最终回答模板：context 为空时允许模型用自身知识兜底
        self.rag_prompt = RAGPrompts.rag_prompt()

        # 查询分类器：默认加载 rag_qa/bert_query_classifier，缺失时退回底座
        self.query_classifier = QueryClassifier()

    # ---------------------------- 对外入口 ----------------------------

    def generate_answer(self, query, source_filter=None):
        """对单条查询分类、检索并生成最终回答。

        :param query: 用户查询
        :param source_filter: 可选的学科过滤，为 None 时不限学科
        :return: LLM 生成的回答文本
        """
        # 记录开始时间，用于统计整条链路耗时
        start_time = time.time()

        # 先分类，决定要不要检索
        category = self.query_classifier.predict_category(query)

        # 通用知识不检索，直接用模型自身知识回答
        if category == CATEGORY_GENERAL:
            # 记录本次走的是不检索分支
            logger.info("查询为通用知识, 直接调用大模型回答")
            # 上下文留空，rag_prompt 允许模型按自身知识作答
            prompt = self.rag_prompt.format(
                context="", question=query, phone=self.phone
            )
            # 模型调用
            answer = self.llm(prompt)
        # 其余类别按专业咨询处理，走完整 RAG 链路
        else:
            # 记录本次走的是 RAG 分支
            logger.info("查询为专业咨询, 执行RAG流程")
            # 让策略选择器决定用哪种查询增强
            strategy = self.strategy_selector.select_strategy(query)
            # 按策略检索，返回重排后的父块
            docs = self.retrieve_and_merge(
                query=query, source_filter=source_filter, strategy=strategy
            )
            # 多个父块用换行拼成一段上下文
            context = "\n".join(doc.page_content for doc in docs)
            # 上下文可能为空（检索没命中或增强失败），模板会退回模型自身知识
            prompt = self.rag_prompt.format(
                context=context, question=query, phone=self.phone
            )
            # 模型调用
            answer = self.llm(prompt)

        # 记录本次查询耗时
        logger.info(f"查询处理耗时 {time.time() - start_time:.2f}秒")
        # 返回答案
        return answer

    # ---------------------------- 检索策略分派 ----------------------------

    def retrieve_and_merge(self, query, source_filter=None, strategy=None):
        """按策略检索，返回重排后的父块列表。

        :param query: 用户查询
        :param source_filter: 可选的学科过滤
        :param strategy: STRATEGY_* 之一；为空说明没有可用策略，直接返回空列表
        :return: 检索到的父块 Document 列表
        """
        # 没有策略不做检索，返回空列表让上层走兜底话术
        if not strategy:
            # 记录策略缺失
            logger.warning("查询策略为空, 跳过检索")
            # 返回空结果
            return []

        # 初始化结果列表
        docs = []
        # 回溯问题检索：先把具体问题抽象成通用问题
        if strategy == STRATEGY_BACKTRACKING:
            # 回溯检索
            docs = self._retrieve_with_backtracking(
                query=query, source_filter=source_filter
            )
        # 子查询检索：拆成多个子查询分别检索后合并
        elif strategy == STRATEGY_SUBQUERY:
            # 子查询检索
            docs = self._retrieve_with_subqueries(
                query=query, source_filter=source_filter
            )
        # 假设文档嵌入：用假设答案代替原查询去检索
        elif strategy == STRATEGY_HYDE:
            # HyDE 检索
            docs = self._retrieve_with_hyde(query=query, source_filter=source_filter)
        # 其余（直接检索）不做增强，直接混合召回
        else:
            # 直接检索
            docs = self.vector_store.hybrid_search_with_rerank(
                query=query, source_filter=source_filter
            )

        # 返回检索结果
        return docs

    # ---------------------------- 策略对应的检索实现 ----------------------------

    def _retrieve_with_hyde(self, query, source_filter=None):
        """把 LLM 写出的假设答案当查询去检索（HyDE）。

        :param query: 用户查询
        :param source_filter: 可选的学科过滤
        :return: 检索到的父块 Document 列表
        """
        # 记录本次使用的策略，排查检索效果时能直接看到
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")

        # 让模型针对问题写一段可能的答案
        prompt = RAGPrompts.hyde_prompt().format(query=query)
        # 调用大模型生成假设答案
        hyde_answer = self.llm(prompt)
        # 模型调用失败时退回原查询，避免拿空串去检索
        search_query = (hyde_answer or "").strip() or query

        # 用假设答案检索：它的措辞更接近知识库正文，召回更稳
        return self.vector_store.hybrid_search_with_rerank(
            query=search_query, source_filter=source_filter
        )

    def _retrieve_with_subqueries(self, query, source_filter=None):
        """把复杂查询拆成多个子查询分别检索，按父块去重合并。

        :param query: 用户查询
        :param source_filter: 可选的学科过滤
        :return: 去重后的父块 Document 列表
        """
        # 让模型把复杂问题拆成一行一个的子查询
        prompt = RAGPrompts.subquery_prompt().format(query=query)
        # 调用大模型生成子查询文本；调用失败时按空文本处理
        raw = self.llm(prompt) or ""
        # 一行一个子查询，去掉空行，避免拿空串去检索
        sub_queries = [line.strip() for line in raw.splitlines() if line.strip()]

        # 模型没按格式输出时退回直接检索，否则上下文会是空的
        if not sub_queries:
            # 记录退回原因
            logger.warning("子查询为空, 退回直接检索")
            # 用原查询直接检索
            return self.vector_store.hybrid_search_with_rerank(
                query=query, source_filter=source_filter
            )

        # 汇总所有子查询的检索结果
        all_docs = []
        # 逐个子查询检索
        for sub_query in sub_queries:
            # 单个子查询的混合召回 + 重排
            docs = self.vector_store.hybrid_search_with_rerank(
                query=sub_query, source_filter=source_filter
            )
            # 追加到结果列表
            all_docs.extend(docs)

        # 同一父块可能被多个子查询命中，按 parent_id 去重
        # 缺 parent_id 的旧数据退回按正文去重
        unique_docs = {}
        # 遍历所有命中的父块
        for doc in all_docs:
            # 优先用父块 id 作为身份，没有时用正文
            key = doc.metadata.get("parent_id") or doc.page_content
            # 同一父块只保留第一次出现的那条
            unique_docs.setdefault(key, doc)

        # 返回去重后的父块列表
        return list(unique_docs.values())

    def _retrieve_with_backtracking(self, query, source_filter=None):
        """把具体问题抽象成通用问题再检索（step-back）。

        :param query: 用户查询
        :param source_filter: 可选的学科过滤
        :return: 检索到的父块 Document 列表
        """
        # 让模型把带具体场景的问题抽象成更通用的技术问题
        prompt = RAGPrompts.backtracking_prompt().format(query=query)
        # 调用大模型生成回溯问题
        opti_query = self.llm(prompt)
        # 模型调用失败时退回原查询，避免拿空串去检索
        search_query = (opti_query or "").strip() or query

        # 用回溯问题检索，扩大召回面
        return self.vector_store.hybrid_search_with_rerank(
            query=search_query, source_filter=source_filter
        )


if __name__ == "__main__":
    # 导入日志初始化和向量库：只有直接运行自测才需要加载这些重依赖
    from base.logger import setup_logger
    from rag_qa.core.vector_store import VectorStore

    # 读取配置
    conf = Config()
    # 初始化日志
    setup_logger(conf.LOG_FILE)

    # 按 config.ini 构造向量库（会加载 BGE-M3 和重排模型）
    vector_store = VectorStore(
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME,
        retrieval_k=conf.RETRIEVAL_K,
        candidate_m=conf.CANDIDATE_M,
    )

    # 构造 RAG 系统：不传 llm 时复用策略选择器的客户端
    rag_system = RAGSystem(vector_store)

    # 实测一条复合问题，预期走子查询检索；需要 Milvus 已启动且 api_key 可用
    print(
        rag_system.generate_answer(query="Java课程的授课老师是谁？", source_filter="ai")
    )
