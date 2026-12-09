# 分类用户查询类型（通用知识 / 专业咨询）
#
# 开发步骤:
#   1. 训练模型: 读 json 数据 -> 8:1:1 划分 -> 分词 -> Dataset -> Trainer 训练 -> 保存
#   2. 模型评估: 验证集上输出分类报告和混淆矩阵
#   3. 模型预测: 单条 query 返回中文类别, 供上层决定走 RAG 还是 MySQL/FAQ
#
# 路径一律锚定项目根, 换模型/数据只传参数, 不改代码, 也不依赖启动时的工作目录


import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    Trainer,
    TrainingArguments,
)

# 直接运行本文件时 sys.path[0] 是 core/ 目录, 先把项目根加进来,
# 否则下面 from base.xxx 会失败; 被 import 时这段不执行
if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


logger = logging.getLogger(__name__)

# 项目根: parents[0]=core, parents[1]=rag_qa, parents[2]=项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = PROJECT_ROOT / "rag_qa"

# 预训练底座: 提供中文词表和通用语义, 分类头在训练时随机初始化
BASE_MODEL_DIR = RAG_DIR / "models" / "bert-base-chinese"
# 微调产物目录: 存在就加载微调模型, 否则退回底座
MODEL_DIR = RAG_DIR / "bert_query_classifier"
# 训练数据: 每行一个 JSON, 字段 query / label
DATA_FILE = RAG_DIR / "data" / "model" / "model_generic_2000.json"
# 训练中间产物: 检查点、日志
OUTPUT_DIR = RAG_DIR / "bert_results"
LOG_DIR = RAG_DIR / "bert_logs"

# 标签映射放在模块级: 类体里的字典推导式读不到类作用域的 LABEL_TO_ID, 会 NameError
LABEL_TO_ID = {"通用知识": 0, "专业咨询": 1}
ID_TO_LABEL = {label_id: label for label, label_id in LABEL_TO_ID.items()}


class QueryClassifier:
    def __init__(self, model_dir=MODEL_DIR, base_model_dir=BASE_MODEL_DIR):
        # 统一转 Path, 后续用 / 拼接, 不用字符串拼路径
        self.model_dir = Path(model_dir)
        self.base_model_dir = Path(base_model_dir)

        # 分词器固定用底座: 微调只更新分类头, 词表不变
        self.tokenizer = BertTokenizer.from_pretrained(str(self.base_model_dir))

        self.model = None
        # 有 GPU 用 GPU, 否则 CPU; 不把设备写死
        self.device = torch.deivce("cuda" if torch.cuda.is_available() else "cpu")

        self._load_model()

    def _load_model(self):
        # 有微调产物就用微调模型, 否则加载底座(分类头随机初始化, 只能用于继续训练)
        if self.model_dir.exists():
            self.model = BertForSequenceClassification.from_pretrained(
                str(self.model_dir)
            )
            logger.info(f"加载 BERT 微调模型成功: {self.model_dir}")
        else:
            self.model = BertForSequenceClassification.from_pretrained(
                str(self.base_model_dir)
            )
            logger.warning(f"未找到微调模型, 使用预训练底座: {self.base_model_dir}")

        # 必须在 from_pretrained 之后移动设备, 否则参数还留在 CPU 上
        self.model.to(self.device)

    def train_model(self, data_file=DATA_FILE):
        """
        训练流程:
          1. 读数据并按 8:1:1 分成 训练/测试/验证
          2. 分词并封装成 Trainer 需要的 Dataset
          3. 训练 -> 保存 -> 在验证集上评估
        """
        data_file = Path(data_file)
        # 先检查文件, 避免在 train_test_split 之后才抛出难懂的异常
        if not data_file.exists():
            raise FileNotFoundError(f"训练数据不存在: {data_file}")

        # 每行一个 JSON, 跳过空行, 否则空行会让 json.loads 报错
        with data_file.open("r", encoding="utf-8") as rf:
            samples = [json.loads(line) for line in rf if line.strip()]

        # 特征和标签分开取
        x = [item["query"] for item in samples]
        y = [item["label"] for item in samples]

        # 8:1:1: 先切出 80% 训练, 剩下的 20% 再对半分成测试和验证
        x_train, x_rest, y_train, y_rest = train_test_split(
            x, y, train_size=0.8, random_state=20
        )

        x_test, x_valid, y_test, y_valid = train_test_split(
            x_rest, y_rest, train_size=0.5, random_state=20
        )

        logger.info(
            f"数据集划分: 训练 {len(x_train)} / 测试 {len(x_test)} / 验证 {len(x_valid)}"
        )

        # 训练集和测试集都要分词; labels 在 preprocess_data 里转成 0/1
        encodings_train, labels_train = self.preprocess_data(x_train, y_train)
        encodings_test, labels_test = self.preprocess_data(x_test, y_test)

        dataset_train = self.create_dataset(encodings_train, labels_train)
        dataset_test = self.create_dataset(encodings_test, labels_test)

        # 训练参数: 轮数/批次/预热按课程默认值, 数据量变了优先调 num_train_epochs
        training_args = TrainingArguments(
            output_dir=str(OUTPUT_DIR),  # 检查点保存位置
            logging_dir=str(LOG_DIR),  # tensorboard 日志位置
            num_train_epochs=3,  # 训练轮次
            per_device_train_batch_size=8,  # 训练批次
            per_device_eval_batch_size=8,  # 评估批次
            warmup_steps=20,  # 学习率预热步数
            weight_decay=0.01,  # L2 权重衰减
            logging_steps=10,  # 每 10 步打一次日志
            eval_strategy="epoch",  # 每轮评估
            save_strategy="epoch",  # 每轮保存检查点
            load_best_model_at_end=True,  # 训练结束加载最优权重
            save_total_limit=1,  # 只留一个检查点, 其余覆盖
            metric_for_best_model="eval_loss",  # 按验证集损失选最优
            # CPU 上开 fp16 会直接报错, 必须按设备决定
            fp16=self.device.type == "cuda",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset_train,
            eval_dataset=dataset_test,
            compute_metrics=self.compute_metrics,  # 自定义评估指标
        )

        trainer.train()

        # 训练后再保存: load_best_model_at_end=True 时 self.model 已是最优权重
        self.save_model()

        # 用没参与训练和选模型的验证集做最终评估
        self.evaluate_model(x_valid, y_valid)

    def preprocess_data(self, texts, labels):
        """分词 + 标签转数字: texts 是问题列表, labels 是中文标签列表"""
        # padding="max_length" 保证同批次张量长度一致; 128 足够覆盖问句
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )

        # 中文标签必须换成数字标签, 模型才能算交叉熵
        labels = [LABEL_TO_ID[label] for label in labels]

        return encodings, labels

    def save_model(self):
        """保存微调后的模型和分词器, 供下次直接加载"""
        self.model.save_pretrained(str(self.model_dir))
        # 分词器一起存, 避免以后换底座版本导致词表对不上
        self.tokenizer.save_pretrained(str(self.model_dir))
        logger.info(f"微调模型已保存: {self.model_dir}")

    def create_dataset(self, encodings, labels):
        """把分词结果和标签封装成 Trainer 可直接使用的 Dataset"""

        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, idx):
                # 每个字段取第 idx 个样本; 键名必须是 Trainer 认的 "labels"
                item = {key: value[idx] for key, value in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

        return Dataset(encodings, labels)

    def compute_metrics(self, eval_pred):
        """训练过程中每轮在测试集上算一次准确率"""
        # eval_pred 是 (logits, labels) 元组
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)  # 每行最大值的下标即预测标签

        return {"accuracy": float((predictions == labels).mean())}

    def evaluate_model(self, x_valid, y_valid):
        """在验证集上输出分类报告和混淆矩阵(y_valid 是中文标签)"""
        # 复用训练时的预处理, 保证分词和标签编码方式完全一致
        encodings, labels = self.preprocess_data(x_valid, y_valid)
        dataset = self.create_dataset(encodings, labels)

        # 只推理不训练: 不传 args 时 Trainer 会用默认参数, 足够跑 predict
        trainer = Trainer(model=self.model)
        predictions = trainer.predict(dataset).predictions

        y_pred = np.argmax(predictions, axis=-1)

        # target_names 顺序必须和数字标签一致, 否则报告里的类别名会张冠李戴
        target_names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]
        logger.info(
            f"分类评估报告:\n"
            f"{classification_report(labels, y_pred, target_names=target_names)}"
        )
        logger.info(f"混淆矩阵:\n{confusion_matrix(labels, y_pred)}")

    def predict_category(self, query):
        """单条 query 预测: 返回中文类别, 供上层选择检索策略"""
        # 模型没加载成功时给兜底类别, 不让上游链路因为分类失败而中断
        if self.model is None:
            logger.error("模型未加载, 默认返回通用知识")
            return ID_TO_LABEL[0]

        encodings = self.tokenizer(
            query,
            truncation=True,
            padding=True,  # 单条预测不需要补齐到固定长度
            max_length=128,
            return_tensors="pt",
        )
        # 输入张量必须和模型在同一设备上
        encodings = {key: value.to(self.device) for key, value in encodings.items()}

        # 推理模式: 关闭 dropout, 并且不计算梯度
        self.model.eval()
        with torch.no_grad():
            logits = self.model(**encodings).logits

        label_id = int(torch.argmax(logits, dim=1).item())

        return ID_TO_LABEL[label_id]


if __name__ == "__main__":
    # 配置和日志: 日志路径来自 config.ini, 和项目其他入口保持一致
    from base.config import Config
    from base.logger import setup_logger

    conf = Config()
    setup_logger(conf.LOG_FILE)

    classifier = QueryClassifier()

    # 数据不在位时跳过训练, 只验证模型加载/推理链路; 第一次跑必须先有数据
    if DATA_FILE.exists():
        classifier.train_model()
    else:
        logger.warning(f"训练数据不存在, 跳过训练: {DATA_FILE}")

    print(classifier.predict_category("前端课程学习周期大概多久"))
