# 管理 MySQL 连接，以及 jpkb 学科问答表（学科名称/问题/答案）的建表、写入与查询
import logging

import pandas as pd
import pymysql

logger = logging.getLogger(__name__)


class MySQLClient:
    def __init__(
        self, MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE, MYSQL_PORT=3306
    ):
        logger.info("mysql初始化开始.......")
        try:
            # 显式指定 utf8mb4，避免中文（以及答案里的特殊符号）存取乱码
            self.connection = pymysql.connect(
                host=MYSQL_HOST,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=MYSQL_DATABASE,
                port=MYSQL_PORT,
                charset="utf8mb4",
            )

            self.cursor = self.connection.cursor()

            logger.info("mysql初始化成功.......")
        except Exception as e:
            # 连接失败必须抛出：吞掉异常会让后续方法拿到未初始化的 cursor
            logger.error(f"mysql连接异常,异常日志为:{str(e)}", exc_info=True)
            raise

    # ddl
    def create_table(self):
        logger.info("MySQL建表开始......")
        # answer 用 text：CSV 里的答案是整段代码，实测最长已 999 字符，varchar(1000) 会卡边界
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
        try:
            self._ensure_alive()

            self.cursor.execute(sql)
            # DDL 在 MySQL 中隐式提交，这里显式 commit 保持与其他写操作一致
            self.connection.commit()
            logger.info("mysql建表成功.......")
        except Exception as e:
            logger.error(f"mysql建表异常,日志为:{str(e)}", exc_info=True)
            raise

    # dml
    def insert_data(self, csv_path, clear=False):
        logger.info("数据插入开始......")
        # 参数全部走 %s 占位符，由驱动转义，不存在拼接注入
        sql = "insert into jpkb(subject_name, question, answer) values (%s, %s, %s)"
        try:
            self._ensure_alive()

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
            logger.info(f"数据插入成功......共{len(rows)}条")
        except Exception as e:
            # 回滚本身也可能失败（连接已断），不能让它覆盖原始异常
            try:
                self.connection.rollback()
            except Exception:
                logger.error("mysql回滚失败", exc_info=True)
            logger.error(f"mysql数据插入异常,日志为:{str(e)}", exc_info=True)
            raise

    # dql
    def fetch_questions(self):
        logger.info("查询问题列表开始.......")
        sql = "select question from jpkb"

        # 获取所有问题
        try:
            self._ensure_alive()

            self.cursor.execute(sql)
            # 直接返回问题字符串列表，调用方不用再自己取 row[0]
            rows = [row[0] for row in self.cursor.fetchall()]
            logger.info(f"查询问题列表成功.......共{len(rows)}条")
            return rows
        except Exception as e:
            logger.error(f"mysql数据查询问题列表异常,日志为:{str(e)}", exc_info=True)
            raise

    # 作用:基于匹配后的问题,检索答案
    def fetch_answer(self, question):
        logger.info("根据问题查询答案开始.......")
        # 同题多答案时按 id 取最早一条，结果稳定、可复现
        sql = "select answer from jpkb where question = %s order by id limit 1"
        try:
            self._ensure_alive()

            self.cursor.execute(sql, (question,))
            row = self.cursor.fetchone()
            logger.info("根据问题查询答案成功.......")
            # 查不到返回 None，查到直接给答案字符串
            return row[0] if row else None
        except Exception as e:
            logger.error(f"mysql根据问题查询答案异常,日志为:{str(e)}", exc_info=True)
            raise

    # 长连接会被服务端 wait_timeout 或网络中断，ping 一次实现自动重连
    def _ensure_alive(self):
        self.connection.ping(reconnect=True)

    # 支持 with MySQLClient(...) as client: 异常路径也保证关闭连接
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # 关闭连接
    def close(self):
        try:
            self.cursor.close()
            self.connection.close()
            logger.info("MySQL关闭连接成功")
        except Exception as e:
            # 关闭阶段出错只记录，不再抛出，避免掩盖业务异常
            logger.error(f"关闭连接异常,异常日志为:{str(e)}", exc_info=True)


if __name__ == "__main__":
    # 直接运行本文件时，把项目根目录加入 sys.path，才能导入 base 包（base 不在脚本同级）
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    # 延迟导入：Config 会校验 LLM_API_KEY，放到模块顶部会拖累 MySQLClient 的导入
    from base.config import Config
    from base.logger import setup_logger

    setup_logger()
    conf = Config()
    client = MySQLClient(
        MYSQL_HOST=conf.MYSQL_HOST,
        MYSQL_PORT=conf.MYSQL_PORT,
        MYSQL_USER=conf.MYSQL_USER,
        MYSQL_PASSWORD=conf.MYSQL_PASSWORD,
        MYSQL_DATABASE=conf.MYSQL_DATABASE,
    )
    # 首次使用需先 create_table() + insert_data(csv_path)，否则这里查询结果为 None
    print(client.fetch_answer("关联子查询的执行顺序是什么"))
    client.close()
