# 管理 MySQL 连接，以及 jpkb 学科问答表（学科名称/问题/答案）的建表、写入与查询
# 导入日志模块：记录连接、建表、写入和查询结果
import logging

# 导入 pandas：读取 CSV 题库
import pandas as pd
# 导入 pymysql：MySQL 驱动
import pymysql

# 初始化日志
logger = logging.getLogger(__name__)


class MySQLClient:
    """MySQL 连接与 jpkb 表（学科名称/问题/答案）的建表、写入、查询封装。"""

    # ---------------------------- 初始化 ----------------------------

    def __init__(
        self, MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE, MYSQL_PORT=3306
    ):
        """建立连接并创建游标。

        :param MYSQL_HOST: 主机地址
        :param MYSQL_USER: 用户名
        :param MYSQL_PASSWORD: 密码
        :param MYSQL_DATABASE: 数据库名
        :param MYSQL_PORT: 端口，默认 3306
        :raises Exception: 连接失败时记录日志并原样抛出
        """
        # 记录初始化开始
        logger.info("mysql初始化开始.......")
        # 连接失败必须抛出
        try:
            # 显式指定 utf8mb4，避免中文（以及答案里的特殊符号）存取乱码
            self.connection = pymysql.connect(
                host=MYSQL_HOST,  # 主机
                user=MYSQL_USER,  # 用户名
                password=MYSQL_PASSWORD,  # 密码
                database=MYSQL_DATABASE,  # 库名
                port=MYSQL_PORT,  # 端口
                charset="utf8mb4",  # 字符集
            )

            # 基于连接创建游标，后续所有 SQL 都走它
            self.cursor = self.connection.cursor()

            # 记录初始化成功
            logger.info("mysql初始化成功.......")
        # 连接失败时记录完整堆栈
        except Exception as e:
            # 连接失败必须抛出：吞掉异常会让后续方法拿到未初始化的 cursor
            logger.exception(f"mysql连接异常,异常日志为:{e}")
            # 原样抛出
            raise

    # ---------------------------- 建表 ----------------------------

    def create_table(self):
        """创建 jpkb 表（已存在则跳过）。

        answer 用 text、question 加前缀索引，兼顾长答案与按问题查询。

        :return: None
        """
        # 记录建表开始
        logger.info("MySQL建表开始......")
        # answer 用 text：CSV 里的答案是整段代码，实测最长已 999 字符，varchar(1000) 会卡边界
        # 建表 SQL：主键自增，question 加前缀索引，表字符集 utf8mb4
        sql = """
            create table if not exists jpkb
                (
                    id              int auto_increment primary key,
                    subject_name    varchar(20),
                    question        varchar(1000),
                    answer          text,
                    index           idx_question (question(191))
                ) default charset = utf8mb4;
        """
        # 执行失败要记日志并抛出
        try:
            # 先确认连接还活着
            self._ensure_alive()

            # 执行建表语句
            self.cursor.execute(sql)
            # DDL 在 MySQL 中隐式提交，这里显式 commit 保持与其他写操作一致
            self.connection.commit()
            # 记录建表成功
            logger.info("mysql建表成功.......")
        # 捕获建表异常
        except Exception as e:
            # 记录错误堆栈
            logger.exception(f"mysql建表异常,日志为:{e}")
            # 原样抛出
            raise

    # ---------------------------- 写入 ----------------------------

    def insert_data(self, csv_path, clear=False):
        """把 CSV 题目批量写入 jpkb。

        :param csv_path: CSV 路径，表头需包含 学科名称/问题/答案 三列
        :param clear: 为 True 时先 delete 清空表，便于重复导入
        :return: None
        :raises Exception: 读文件、插入或提交失败时回滚并抛出
        """
        # 记录插入开始
        logger.info("数据插入开始......")
        # 参数全部走 %s 占位符，由驱动转义，不存在拼接注入
        sql = "insert into jpkb(subject_name, question, answer) values (%s, %s, %s)"
        # 任何一步失败都要回滚
        try:
            # 先确认连接还活着
            self._ensure_alive()

            # 需要清空时先删旧数据
            if clear:
                # delete 是事务内 DML，失败时可以整体回滚；truncate 是 DDL，回滚救不回来
                self.cursor.execute("delete from jpkb")
            # csv 表头是 学科名称/问题/答案，列名必须与之一致，否则直接 KeyError
            csv_df = pd.read_csv(csv_path, encoding="utf-8", keep_default_na=False)
            # insert_data 内，构建 rows 时：数据里有 4 条问题、36 条答案带首尾空白，统一 strip
            rows = [
                (row["学科名称"].strip(), row["问题"].strip(), row["答案"].strip())
                for _, row in csv_df.iterrows()
            ]
            # 数据里 4 组只是首尾空白不同，strip 后整行完全重复，按整行去重避免重导又变回 467 条
            rows = list(dict.fromkeys(rows))

            # executemany 批量插入，比逐行 execute 快一个量级
            self.cursor.executemany(sql, rows)

            # 提交事务
            self.connection.commit()
            # 记录插入条数
            logger.info(f"数据插入成功......共{len(rows)}条")
        # 捕获读文件/插入/提交异常
        except Exception as e:
            # 回滚本身也可能失败（连接已断），不能让它覆盖原始异常
            try:
                # 回滚本次事务
                self.connection.rollback()
            # 回滚失败只记日志
            except Exception:
                # 记录回滚失败
                logger.exception("mysql回滚失败")
            # 记录原始异常
            logger.exception(f"mysql数据插入异常,日志为:{e}")
            # 原样抛出
            raise

    # ---------------------------- 查询 ----------------------------

    def fetch_questions(self):
        """查询全部问题文本，供 BM25 建索引。

        :return: 问题字符串列表；表为空时返回空列表
        """
        # 记录查询开始
        logger.info("查询问题列表开始.......")
        # 只查问题列，答案不参与建索引
        sql = "select question from jpkb"

        # 获取所有问题
        try:
            # 先确认连接还活着
            self._ensure_alive()

            # 执行查询
            self.cursor.execute(sql)
            # 直接返回问题字符串列表，调用方不用再自己取 row[0]
            rows = [row[0] for row in self.cursor.fetchall()]
            # 记录条数
            logger.info(f"查询问题列表成功.......共{len(rows)}条")
            # 返回问题列表
            return rows
        # 捕获查询异常
        except Exception as e:
            # 记录错误堆栈
            logger.exception(f"mysql数据查询问题列表异常,日志为:{e}")
            # 原样抛出
            raise

    def fetch_answer(self, question):
        """按问题精确匹配答案（同题多答案取 id 最小的一条）。

        :param question: 与 jpkb.question 完全一致的问题文本
        :return: 答案字符串；查不到返回 None
        """
        # 记录查询开始
        logger.info("根据问题查询答案开始.......")
        # 同题多答案时按 id 取最早一条，结果稳定、可复现
        sql = "select answer from jpkb where question = %s order by id limit 1"
        # 查询失败要抛出
        try:
            # 先确认连接还活着
            self._ensure_alive()

            # 用参数化查询，问题文本由驱动转义
            self.cursor.execute(sql, (question,))
            # 最多取一行
            row = self.cursor.fetchone()
            # 记录查询成功
            logger.info("根据问题查询答案成功.......")
            # 查不到返回 None，查到直接给答案字符串
            return row[0] if row else None
        # 捕获查询异常
        except Exception as e:
            # 记录错误堆栈
            logger.exception(f"mysql根据问题查询答案异常,日志为:{e}")
            # 原样抛出
            raise

    # ---------------------------- 上下文与关闭 ----------------------------

    # 支持 with MySQLClient(...) as client: 异常路径也保证关闭连接
    def __enter__(self):
        """进入 with 上下文，返回自身。

        :return: 当前 MySQLClient 实例
        """
        # 返回自身，供 as 后面的变量接收
        return self

    def __exit__(self, exc_type, exc, tb):
        """退出 with 上下文，无论是否异常都关闭连接。

        :param exc_type: 异常类型，无异常时为 None
        :param exc: 异常实例，无异常时为 None
        :param tb: 异常 traceback，无异常时为 None
        :return: None（返回 False，异常继续向上抛）
        """
        # 统一走 close，异常也会被关闭
        self.close()

    def close(self):
        """关闭游标和连接；失败只记日志不抛出。

        :return: None
        """
        # 关闭失败不向上抛
        try:
            # 先关游标
            self.cursor.close()
            # 再关连接
            self.connection.close()
            # 记录关闭成功
            logger.info("MySQL关闭连接成功")
        # 捕获关闭异常
        except Exception as e:
            # 关闭阶段出错只记录，不再抛出，避免掩盖业务异常
            logger.exception(f"关闭连接异常,异常日志为:{e}")

    # ---------------------------- 连接维护 ----------------------------

    # 长连接会被服务端 wait_timeout 或网络中断，ping 一次实现自动重连
    def _ensure_alive(self):
        """ping 一次并自动重连，避免长连接断开后首次查询失败。

        :return: None
        """
        # reconnect=True：连接失效时自动重连
        self.connection.ping(reconnect=True)


if __name__ == "__main__":
    # 直接运行本文件时，把项目根目录加入 sys.path，才能导入 base 包（base 不在脚本同级）
    import sys
    from pathlib import Path

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    # 延迟导入：Config 会校验 LLM_API_KEY，放到模块顶部会拖累 MySQLClient 的导入
    from base.config import Config
    from base.logger import setup_logger

    # 先初始化日志
    setup_logger()
    # 读取配置
    conf = Config()
    # 用配置构造客户端
    client = MySQLClient(
        MYSQL_HOST=conf.MYSQL_HOST,
        MYSQL_PORT=conf.MYSQL_PORT,
        MYSQL_USER=conf.MYSQL_USER,
        MYSQL_PASSWORD=conf.MYSQL_PASSWORD,
        MYSQL_DATABASE=conf.MYSQL_DATABASE,
    )
    # 首次使用需先 create_table() + insert_data(csv_path)，否则这里查询结果为 None
    print(client.fetch_answer("关联子查询的执行顺序是什么"))
    # 释放连接
    client.close()
