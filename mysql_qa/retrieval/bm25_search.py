# retrieval/bm25_search.py
"""
FAQ 开发流程:
  1. 接收用户的问题
  2. bm25的检索
  3. 根据阈值判断是否返回数据
  优化点:
      1. 优先查询redis,有数据就直接返回,反之就查询mysql
"""

import logging

import jieba
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Search:
    def __init__(self, redis_client, mysql_client, k1=1.5, b=0.75):
        self.redis_client = redis_client
        self.mysql_client = mysql_client

        # BM25 参数: k1 控制词频饱和, b 控制文档长度归一, 需要调参时从构造入口传入
        self.k1 = k1
        self.b = b

        self.bm25 = None

        self.original_tokenizers = None
        self.original_questions = None

        self._load_data()

    def _load_data(self):
        # 加载数据
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"

        # 从 Redis 获取原始问题与分词问题
        cached_questions = self.redis_client.get_data(original_key)
        cached_tokenizers = self.redis_client.get_data(tokenized_key)

        # 两份缓存必须成对且等长: 写缓存只成功一半时, 索引下标会和问题列表错位
        if (
            cached_questions
            and cached_tokenizers
            and len(cached_questions) == len(cached_tokenizers)
        ):
            self.original_questions = cached_questions
            self.original_tokenizers = cached_tokenizers
        else:
            # fetch_questions() 本身返回 list[str], 不能再包 set/dict
            questions = self.mysql_client.fetch_questions()

            # 空库建不出索引, 这里直接不建, 错误也由上层明确看到
            if not questions:
                logger.warning("查询无数据, 请提前加载数据")
                return

            self.original_questions = questions
            # 分词必须在建索引之前完成: BM25 用的是分词结果, 不是原始问题
            self.original_tokenizers = [jieba.lcut(q) for q in questions]

            self.redis_client.set_data(original_key, self.original_questions)
            self.redis_client.set_data(tokenized_key, self.original_tokenizers)

        # 关键: 语料必须是分词结果; 传原始字符串会被按字符切分, 多字词永远匹配不上
        self.bm25 = BM25Okapi(self.original_tokenizers, k1=self.k1, b=self.b)

        logger.info(f"bm25初始化成功....共{len(self.original_questions)}条")

    def _confidence(self, tokens, scores):
        """
        把 BM25 原始分折算成可比较的置信度:
          置信度 = top1 得分 / 查询词在语料中的 idf 权重总和
        含义是"查询词里有多少信息量被这一条问题命中了", 与语料规模无关,
        不像 softmax 那样只看相对领先幅度(领先就饱和到 1, 打平就掉到 1/N)。
        """
        """返回 (top_id, 原始分, 置信度)"""
        top_id = int(scores.argmax())
        score_max = float(scores[top_id])

        # 查询词全部未登录词/标点时权重为 0, 无法判断相关性
        query_weight = sum(self.bm25.idf.get(t, 0.0) for t in tokens)
        if score_max <= 0 or query_weight <= 0:
            return top_id, 0.0

        if score_max <= 0 or query_weight <= 0:
            return top_id, score_max, 0.0

        return top_id, score_max, score_max / query_weight

    def _coverage(self, tokens, top_id):
        """
        查询词被命中问题覆盖的比例(只算实义词):
          覆盖率 = 查询词中真正出现在该问题里的个数 / 查询词总个数
        "你是谁" 只命中一个"是" -> 1/3; 正常改写的问题通常 0.7 以上。
        """
        # 纯标点/符号不参与统计, 否则 "？" 会把覆盖率拖低
        query_tokens = {t for t in tokens if t.isalnum()}
        if not query_tokens:
            return 0.0

        question_tokens = {t for t in self.original_tokenizers[top_id] if t.isalnum()}

        return len(query_tokens & question_tokens) / len(query_tokens)

    def search(self, query, threshold=0.85, min_score=3.0, min_coverage=0.6):
        """
        :desc 此功能主要是FQA使用bm25实现相似度检索
        :param query 表示用户的查询问题
        :param threshold 表示相似度判断的阈值
        :return answer 返回的是最终的检索答案
        """

        # 空白查询与空查询同样无效, 统一在这里拦掉
        if not query or not query.strip():
            logger.info("查询为空,无效查询,请重新输入查询问题")
            return None

        # 统一 strip: 否则 "问题" 和 "问题 " 会在 Redis 里存成两个答案 key
        query = query.strip()

        answer = self.redis_client.get_answer(query)

        if answer:
            logger.info("redis 查询成功")
            return answer

        # 空库场景 _load_data 没有建索引, 这里必须短路, 否则 get_scores 会 AttributeError
        if self.bm25 is None:
            logger.warning("bm25 索引不可用, 请先加载题库数据")
            return None

        tokens = jieba.lcut(query)

        # 纯符号/空白分词后可能为空, 此时打分没有意义
        if not tokens:
            logger.info("查询分词后为空, 请重新输入")
            return None

        scores = self.bm25.get_scores(tokens)
        top_id, score_max, confidence = self._confidence(tokens, scores)
        coverage = self._coverage(tokens, top_id)

        # 三重门槛: 相对置信度、绝对分(挡"怎么使用"这类泛问)、覆盖率(挡"你是谁"这类不相干)
        if (
            confidence > threshold
            and score_max >= min_score
            and coverage >= min_coverage
        ):
            best_question = self.original_questions[top_id]
            answer = self.mysql_client.fetch_answer(best_question)
            if answer:
                self.redis_client.set_answer(query, answer)
            logger.info(
                f"bm25检索成功.....分:{score_max:.2f} 置信度:{confidence:.3f} "
                f"覆盖率:{coverage:.3f} 命中:{best_question}"
            )
            return answer

        logger.info(
            f"无可靠答案! 最高分:{score_max:.2f} 置信度:{confidence:.3f} "
            f"覆盖率:{coverage:.3f}"
        )
        return None


if __name__ == "__main__":
    # 直接运行本文件时, 把项目根目录加入 sys.path, 才能导入 base / mysql_qa 包
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    # 延迟导入: Config 会校验 LLM_API_KEY, 放到模块顶部会拖累本模块被导入
    from base.config import Config
    from base.logger import setup_logger
    from mysql_qa.cache.redis_client import RedisClient
    from mysql_qa.db.mysql_client import MySQLClient

    setup_logger()
    conf = Config()

    redis_client = RedisClient(
        REDIS_HOST=conf.REDIS_HOST,
        REDIS_PORT=conf.REDIS_PORT,
        REDIS_PASSWORD=conf.REDIS_PASSWORD,
        REDIS_DB=conf.REDIS_DB,
    )
    mysql_client = MySQLClient(
        MYSQL_HOST=conf.MYSQL_HOST,
        MYSQL_PORT=conf.MYSQL_PORT,
        MYSQL_USER=conf.MYSQL_USER,
        MYSQL_PASSWORD=conf.MYSQL_PASSWORD,
        MYSQL_DATABASE=conf.MYSQL_DATABASE,
    )

    bm25 = BM25Search(redis_client, mysql_client)
    print(bm25.search("Pycharm88不能动态获取用户"))

    mysql_client.close()
    redis_client.close()
