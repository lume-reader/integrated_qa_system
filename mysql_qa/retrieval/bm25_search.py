# retrieval/bm25_search.py
"""
FAQ 开发流程:
  1. 接收用户的问题
  2. bm25的检索
  3. 根据阈值判断是否返回数据
  优化点:
      1. 优先查询redis,有数据就直接返回,反之就查询mysql
"""

# 导入日志模块
import logging

# 导入 jieba：中文分词
import jieba
# 导入 BM25Okapi：BM25 打分实现
from rank_bm25 import BM25Okapi

# 初始化日志
logger = logging.getLogger(__name__)


class BM25Search:
    """FAQ 检索：Redis 缓存 -> BM25 召回 -> 三重阈值判定 -> MySQL 取答案。

    构造时加载题库并建索引；原始问题与分词结果成对缓存在 Redis，
    重启后可直接复用，省掉 MySQL 查询和 jieba 分词。
    """

    # ---------------------------- 初始化 ----------------------------

    def __init__(self, redis_client, mysql_client, k1=1.5, b=0.75):
        """加载题库并构建 BM25 索引。

        :param redis_client: RedisClient，用于问题/分词缓存和答案缓存
        :param mysql_client: MySQLClient，用于取题库和最终答案
        :param k1: BM25 词频饱和参数
        :param b: BM25 文档长度归一参数
        """
        # 保存 Redis 客户端，用于题库/答案缓存
        self.redis_client = redis_client
        # 保存 MySQL 客户端，用于回源取题库和答案
        self.mysql_client = mysql_client

        # BM25 参数: k1 控制词频饱和, b 控制文档长度归一, 需要调参时从构造入口传入
        self.k1 = k1
        # 文档长度归一系数
        self.b = b

        # 索引对象，空库时为 None
        self.bm25 = None

        # 题库分词结果（BM25 语料）
        self.original_tokenizers = None
        # 原始问题文本（用于回查答案和日志）
        self.original_questions = None

        # 构造时就加载数据、建索引
        self._load_data()

    def _load_data(self):
        """优先从 Redis 恢复题库分词；缓存缺失或不成对时回源 MySQL 并回写缓存。

        :return: None
        """
        # 加载数据
        original_key = "qa_original_questions"  # 原始问题缓存键
        tokenized_key = "qa_tokenized_questions"  # 分词结果缓存键

        # 从 Redis 获取原始问题与分词问题
        cached_questions = self.redis_client.get_data(original_key)
        # 再取分词缓存
        cached_tokenizers = self.redis_client.get_data(tokenized_key)

        # 两份缓存必须成对且等长: 写缓存只成功一半时, 索引下标会和问题列表错位
        if (
            cached_questions
            and cached_tokenizers
            and len(cached_questions) == len(cached_tokenizers)
        ):
            # 直接用缓存的问题列表
            self.original_questions = cached_questions
            # 直接用缓存的分词结果
            self.original_tokenizers = cached_tokenizers
        # 缓存缺失或不成对，回源 MySQL
        else:
            # fetch_questions() 本身返回 list[str], 不能再包 set/dict
            questions = self.mysql_client.fetch_questions()

            # 空库建不出索引, 这里直接不建, 错误也由上层明确看到
            if not questions:
                # 记录空库告警
                logger.warning("查询无数据, 请提前加载数据")
                # 直接返回，bm25 保持 None
                return

            # 保存原始问题
            self.original_questions = questions
            # 分词必须在建索引之前完成: BM25 用的是分词结果, 不是原始问题
            self.original_tokenizers = [jieba.lcut(q) for q in questions]

            # 回写问题缓存
            self.redis_client.set_data(original_key, self.original_questions)
            # 回写分词缓存
            self.redis_client.set_data(tokenized_key, self.original_tokenizers)

        # 关键: 语料必须是分词结果; 传原始字符串会被按字符切分, 多字词永远匹配不上
        self.bm25 = BM25Okapi(self.original_tokenizers, k1=self.k1, b=self.b)

        # 记录索引规模
        logger.info(f"bm25初始化成功....共{len(self.original_questions)}条")

    # ---------------------------- 对外入口 ----------------------------

    def search(self, query, threshold=0.85, min_score=3.0, min_coverage=0.6):
        """FAQ 检索入口：先查 Redis 缓存，再走 BM25 并做三重阈值判定。

        :param query: 用户查询问题
        :param threshold: 相对置信度下限，默认 0.85
        :param min_score: BM25 绝对分下限，默认 3.0，用于挡住"怎么使用"这类泛问
        :param min_coverage: 查询词覆盖率下限，默认 0.6，用于挡住"你是谁"这类不相干问题
        :return: 命中且过全部阈值时返回答案字符串；否则返回 None
        """

        # 空白查询与空查询同样无效, 统一在这里拦掉
        if not query or not query.strip():
            # 记录无效查询
            logger.info("查询为空,无效查询,请重新输入查询问题")
            # 返回 None
            return None

        # 统一 strip: 否则 "问题" 和 "问题 " 会在 Redis 里存成两个答案 key
        query = query.strip()

        # 先查 Redis 答案缓存
        answer = self.redis_client.get_answer(query)

        # 命中缓存直接返回
        if answer:
            # 记录缓存命中
            logger.info("redis 查询成功")
            # 返回缓存答案
            return answer

        # 空库场景 _load_data 没有建索引, 这里必须短路, 否则 get_scores 会 AttributeError
        if self.bm25 is None:
            # 记录索引不可用
            logger.warning("bm25 索引不可用, 请先加载题库数据")
            # 返回 None
            return None

        # 中文分词
        tokens = jieba.lcut(query)

        # 纯符号/空白分词后可能为空, 此时打分没有意义
        if not tokens:
            # 记录空分词
            logger.info("查询分词后为空, 请重新输入")
            # 返回 None
            return None

        # 对每个题库问题打分
        scores = self.bm25.get_scores(tokens)
        # 取 top1、原始分和置信度
        top_id, score_max, confidence = self._confidence(tokens, scores)
        # 算查询词覆盖率
        coverage = self._coverage(tokens, top_id)

        # 三重门槛: 相对置信度、绝对分(挡"怎么使用"这类泛问)、覆盖率(挡"你是谁"这类不相干)
        if (
            confidence > threshold
            and score_max >= min_score
            and coverage >= min_coverage
        ):
            # 取出命中的问题
            best_question = self.original_questions[top_id]
            # 回 MySQL 取标准答案
            answer = self.mysql_client.fetch_answer(best_question)
            # 有答案就写回缓存
            if answer:
                # 缓存本次问题与答案
                self.redis_client.set_answer(query, answer)
            # 记录命中详情
            logger.info(
                f"bm25检索成功.....分:{score_max:.2f} 置信度:{confidence:.3f} "
                f"覆盖率:{coverage:.3f} 命中:{best_question}"
            )
            # 返回答案
            return answer

        # 记录未命中及各指标
        logger.info(
            f"无可靠答案! 最高分:{score_max:.2f} 置信度:{confidence:.3f} "
            f"覆盖率:{coverage:.3f}"
        )
        # 没有可靠答案
        return None

    # ---------------------------- 主流程调用的辅助方法 ----------------------------

    def _confidence(self, tokens, scores):
        """把 BM25 原始分折算成与语料规模无关的置信度。

        置信度 = top1 得分 / 查询词在语料中的 idf 权重总和，
        含义是"查询词里有多少信息量被这一条问题命中了"，
        不像 softmax 那样只看相对领先幅度（领先就饱和到 1，打平就掉到 1/N）。

        :param tokens: 查询分词结果
        :param scores: bm25.get_scores 返回的每个候选问题的分数
        :return: (top_id, 原始分, 置信度)；查询词无信息量时置信度为 0
        """
        # 取最高分问题的下标
        top_id = int(scores.argmax())
        # 取最高分
        score_max = float(scores[top_id])

        # 查询词全部未登录词/标点时权重为 0, 无法判断相关性
        query_weight = sum(self.bm25.idf.get(t, 0.0) for t in tokens)
        # 没有分数或没有信息量，置信度记 0
        if score_max <= 0 or query_weight <= 0:
            # 返回原始分和 0 置信度
            return top_id, score_max, 0.0

        # 用命中分数占查询词总权重的比例作为置信度
        return top_id, score_max, score_max / query_weight

    def _coverage(self, tokens, top_id):
        """计算查询实义词被 top1 问题覆盖的比例。

        覆盖率 = 查询词中真正出现在该问题里的个数 / 查询词总个数，
        "你是谁" 只命中一个"是" -> 1/3；正常改写的问题通常 0.7 以上。

        :param tokens: 查询分词结果
        :param top_id: BM25 最高分问题的下标
        :return: 0~1 的覆盖率；查询没有实义词时返回 0
        """
        # 纯标点/符号不参与统计, 否则 "？" 会把覆盖率拖低
        query_tokens = {t for t in tokens if t.isalnum()}
        # 查询没有实义词，覆盖率无意义
        if not query_tokens:
            # 返回 0
            return 0.0

        # 取命中问题的实义词集合
        question_tokens = {t for t in self.original_tokenizers[top_id] if t.isalnum()}

        # 交集大小 / 查询词数 = 覆盖率
        return len(query_tokens & question_tokens) / len(query_tokens)


if __name__ == "__main__":
    # 直接运行本文件时, 把项目根目录加入 sys.path, 才能导入 base / mysql_qa 包
    import sys
    from pathlib import Path

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    # 延迟导入: Config 会校验 LLM_API_KEY, 放到模块顶部会拖累本模块被导入
    from base.config import Config
    from base.logger import setup_logger
    from mysql_qa.cache.redis_client import RedisClient
    from mysql_qa.db.mysql_client import MySQLClient

    # 初始化日志
    setup_logger()
    # 读取配置
    conf = Config()

    # 构造 Redis 客户端
    redis_client = RedisClient(
        REDIS_HOST=conf.REDIS_HOST,
        REDIS_PORT=conf.REDIS_PORT,
        REDIS_PASSWORD=conf.REDIS_PASSWORD,
        REDIS_DB=conf.REDIS_DB,
    )
    # 构造 MySQL 客户端
    mysql_client = MySQLClient(
        MYSQL_HOST=conf.MYSQL_HOST,
        MYSQL_PORT=conf.MYSQL_PORT,
        MYSQL_USER=conf.MYSQL_USER,
        MYSQL_PASSWORD=conf.MYSQL_PASSWORD,
        MYSQL_DATABASE=conf.MYSQL_DATABASE,
    )

    # 构造 BM25 检索器并实测一条查询
    bm25 = BM25Search(redis_client, mysql_client)
    # 打印检索结果
    print(bm25.search("Pycharm88不能动态获取用户"))

    # 释放 MySQL 连接
    mysql_client.close()
    # 释放 Redis 连接
    redis_client.close()
