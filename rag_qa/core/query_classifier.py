# 分类用户查询类型（通用知识 / 专业咨询）
#
# 开发步骤:
#   1. 训练模型: 读 json 数据 -> 8:1:1 划分 -> 分词 -> Dataset -> Trainer 训练 -> 保存
#   2. 模型评估: 验证集上输出分类报告和混淆矩阵
#   3. 模型预测: 单条 query 返回中文类别, 供上层决定走 RAG 还是 MySQL/FAQ
#
# 路径一律锚定项目根, 换模型/数据只传参数, 不改代码, 也不依赖启动时的工作目录


# 导入 json：逐行读取训练数据
import json

# 导入日志模块
import logging

# 导入 Path：拼接模型/数据路径
from pathlib import Path

# 导入 numpy：argmax、指标计算
import numpy as np

# 导入 torch：张量和设备管理
import torch

# 导入分类报告和混淆矩阵
from sklearn.metrics import classification_report, confusion_matrix

# 导入数据集划分函数
from sklearn.model_selection import train_test_split

# 导入 BERT 分类模型、分词器、训练器与训练参数
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    Trainer,
    TrainingArguments,
)

# 直接运行本文件时 sys.path[0] 是 core/ 目录, 先把项目根加进来,
# 否则下面 from base.xxx 会失败; 被 import 时这段不执行
if __name__ == "__main__":
    # 导入 sys：改模块搜索路径
    import sys

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# 初始化日志
logger = logging.getLogger(__name__)

# 项目根: parents[0]=core, parents[1]=rag_qa, parents[2]=项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# rag_qa 目录，模型和数据都相对于它定位
RAG_DIR = PROJECT_ROOT / "rag_qa"

# 预训练底座: 提供中文词表和通用语义, 分类头在训练时随机初始化
BASE_MODEL_DIR = RAG_DIR / "models" / "bert-base-chinese"
# 微调产物目录: 目录里真有权重才加载微调模型, 否则退回底座
MODEL_DIR = RAG_DIR / "bert_query_classifier"
# 权重文件匹配式: 空目录或只拷了 config/分词器时不算可用微调产物
MODEL_WEIGHT_PATTERNS = ("*.safetensors", "*.bin")
# 训练数据: 每行一个 JSON, 字段 query / label
DATA_FILE = RAG_DIR / "data" / "model" / "model_generic_2000.json"
# 训练中间产物: 检查点、日志
OUTPUT_DIR = RAG_DIR / "bert_results"
# tensorboard 日志目录
LOG_DIR = RAG_DIR / "bert_logs"

# 标签映射放在模块级: 类体里的字典推导式读不到类作用域的 LABEL_TO_ID, 会 NameError
LABEL_TO_ID = {"通用知识": 0, "专业咨询": 1}
# 数字标签反查中文类别
ID_TO_LABEL = {label_id: label for label, label_id in LABEL_TO_ID.items()}


class QueryClassifier:
    """
    BERT 查询分类器：把用户问题判成 通用知识 / 专业咨询。
    训练和推理共用同一分词器与标签映射；有微调产物时优先加载微调模型。
    """

    # ---------------------------- 初始化 ----------------------------

    def __init__(self, model_dir=MODEL_DIR, base_model_dir=BASE_MODEL_DIR):
        """加载分词器和分类模型，并放到可用设备上。

        :param model_dir: 微调模型目录，存在则加载它
        :param base_model_dir: bert-base-chinese 底座目录
        """
        # 统一转 Path, 后续用 / 拼接, 不用字符串拼路径
        self.model_dir = Path(model_dir)
        # 底座路径同样转 Path
        self.base_model_dir = Path(base_model_dir)

        # 分词器固定用底座: 微调只更新分类头, 词表不变
        self.tokenizer = BertTokenizer.from_pretrained(str(self.base_model_dir))

        # 模型先置空，加载失败时可判断
        self.model = None
        # 有 GPU 用 GPU, 否则 CPU; 不把设备写死
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载模型权重并迁移设备
        self._load_model()

    def _load_model(self):
        """按 model_dir 里是否有权重选择微调模型或底座，并迁移到目标设备。

        :return: None
        """
        # 只看目录存不存在不够: 空目录/缺权重时 from_pretrained 会直接抛 OSError
        has_weights = self.model_dir.is_dir() and any(
            next(self.model_dir.glob(pattern), None)
            for pattern in MODEL_WEIGHT_PATTERNS
        )

        # 有可用微调产物就用微调模型, 否则加载底座(分类头随机初始化, 只能用于继续训练)
        if has_weights:
            # 加载微调后的分类模型
            self.model = BertForSequenceClassification.from_pretrained(
                str(self.model_dir)
            )
            # 记录加载成功
            logger.info(f"加载 BERT 微调模型成功: {self.model_dir}")
        # 没有可用微调产物，退回底座
        else:
            # 加载底座（分类头随机初始化）
            self.model = BertForSequenceClassification.from_pretrained(
                str(self.base_model_dir)
            )
            # 记录告警: 目录缺失和目录不完整都归到这里
            logger.warning(
                f"未找到可用的微调模型, 使用预训练底座: {self.base_model_dir}"
            )

        # 必须在 from_pretrained 之后移动设备, 否则参数还留在 CPU 上
        self.model.to(self.device)

    # ---------------------------- 推理 ----------------------------

    def predict_category(self, query):
        """单条 query 预测，返回中文类别，供上层选择检索策略。

        :param query: 用户问题
        :return: 中文类别（通用知识/专业咨询）；模型未加载时兜底为通用知识
        """
        # 模型没加载成功时给兜底类别, 不让上游链路因为分类失败而中断
        if self.model is None:
            # 记录错误
            logger.error("模型未加载, 默认返回通用知识")
            # 返回兜底类别
            return ID_TO_LABEL[0]

        # 单条文本分词
        encodings = self.tokenizer(
            query,  # 用户问题
            truncation=True,  # 超长截断
            padding=True,  # 单条预测不需要补齐到固定长度
            max_length=128,  # 最大长度
            return_tensors="pt",  # 返回张量
        )
        # 输入张量必须和模型在同一设备上
        encodings = {key: value.to(self.device) for key, value in encodings.items()}

        # 推理模式: 关闭 dropout, 并且不计算梯度
        self.model.eval()
        # 关闭梯度，省显存
        with torch.no_grad():
            # 前向得到分类 logits
            logits = self.model(**encodings).logits

        # 取最大 logit 的下标
        label_id = int(torch.argmax(logits, dim=1).item())

        # 数字标签转中文类别
        return ID_TO_LABEL[label_id]

    # ---------------------------- 训练 ----------------------------

    def train_model(self, data_file=DATA_FILE):
        """按 8:1:1 划分数据，训练、保存并在验证集上评估。

        流程:
          1. 读数据并按 8:1:1 分成 训练/测试/验证
          2. 分词并封装成 Trainer 需要的 Dataset
          3. 训练 -> 保存 -> 在验证集上评估

        :param data_file: 训练数据路径，每行一个 JSON，含 query/label 字段
        :raises FileNotFoundError: 训练数据文件不存在
        """
        # 参数统一转 Path
        data_file = Path(data_file)
        # 先检查文件, 避免在 train_test_split 之后才抛出难懂的异常
        if not data_file.exists():
            # 文件不存在直接报错
            raise FileNotFoundError(f"训练数据不存在: {data_file}")

        # 每行一个 JSON, 跳过空行, 否则空行会让 json.loads 报错
        with data_file.open("r", encoding="utf-8") as rf:
            # 逐行解析成样本字典
            samples = [json.loads(line) for line in rf if line.strip()]

        # 特征和标签分开取
        x = [item["query"] for item in samples]
        # 标签列表
        y = [item["label"] for item in samples]

        # 8:1:1: 先切出 80% 训练, 剩下的 20% 再对半分成测试和验证
        x_train, x_rest, y_train, y_rest = train_test_split(
            x, y, train_size=0.8, random_state=20
        )

        # 剩余 20% 对半切：10% 测试、10% 验证
        x_test, x_valid, y_test, y_valid = train_test_split(
            x_rest, y_rest, train_size=0.5, random_state=20
        )

        # 记录三份数据的规模
        logger.info(
            f"数据集划分: 训练 {len(x_train)} / 测试 {len(x_test)} / 验证 {len(x_valid)}"
        )

        # 训练集和测试集都要分词; labels 在 preprocess_data 里转成 0/1
        encodings_train, labels_train = self.preprocess_data(x_train, y_train)
        # 测试集同样预处理
        encodings_test, labels_test = self.preprocess_data(x_test, y_test)

        # 封装训练集
        dataset_train = self.create_dataset(encodings_train, labels_train)
        # 封装测试集，训练中每轮评估用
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
            # CPU 上钉住内存没有意义
            dataloader_pin_memory=self.device.type == "cuda",
        )

        # 组装 Trainer
        trainer = Trainer(
            model=self.model,  # 待训练模型
            args=training_args,  # 训练参数
            train_dataset=dataset_train,  # 训练集
            eval_dataset=dataset_test,  # 评估集
            compute_metrics=self.compute_metrics,  # 自定义评估指标
        )

        # 开始训练
        trainer.train()

        # 训练后再保存: load_best_model_at_end=True 时 self.model 已是最优权重
        self.save_model()

        # 用没参与训练和选模型的验证集做最终评估
        self.evaluate_model(x_valid, y_valid)

    def preprocess_data(self, texts, labels):
        """把问题文本分词成模型输入，并把中文标签转成数字。

        :param texts: 问题文本列表
        :param labels: 中文标签列表（通用知识/专业咨询）
        :return: (encodings, labels)，前者是 tokenizer 输出，后者是数字标签列表
        """
        # padding="max_length" 保证同批次张量长度一致; 128 足够覆盖问句
        encodings = self.tokenizer(
            texts,  # 待分词文本
            truncation=True,  # 超长截断
            padding="max_length",  # 补齐到固定长度
            max_length=128,  # 最大长度
            return_tensors="pt",  # 返回 PyTorch 张量
        )

        # 中文标签必须换成数字标签, 模型才能算交叉熵
        labels = [LABEL_TO_ID[label] for label in labels]

        # 返回分词结果和数字标签
        return encodings, labels

    def create_dataset(self, encodings, labels):
        """把分词结果和标签封装成 Trainer 可直接使用的 Dataset。

        :param encodings: tokenizer 输出，含 input_ids/attention_mask 等
        :param labels: 数字标签列表
        :return: torch Dataset 实例
        """

        # 定义轻量 Dataset，只做按索引取样本
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                # 保存分词结果
                self.encodings = encodings
                # 保存数字标签
                self.labels = labels

            def __len__(self):
                # 样本数等于标签数
                return len(self.labels)

            def __getitem__(self, idx):
                # 每个字段取第 idx 个样本; 键名必须是 Trainer 认的 "labels"
                item = {key: value[idx] for key, value in self.encodings.items()}
                # 标签转成张量
                item["labels"] = torch.tensor(self.labels[idx])
                # 返回单条样本
                return item

        # 实例化并返回
        return Dataset(encodings, labels)

    def compute_metrics(self, eval_pred):
        """训练过程中每轮在测试集上算一次准确率。

        :param eval_pred: Trainer 传入的 (logits, labels) 元组
        :return: {"accuracy": 准确率}
        """
        # eval_pred 是 (logits, labels) 元组
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)  # 每行最大值的下标即预测标签

        # 预测正确的比例即准确率
        return {"accuracy": float((predictions == labels).mean())}

    def save_model(self):
        """保存微调后的模型和分词器到 model_dir，供下次直接加载。

        :return: None
        """
        # 保存模型权重和配置
        self.model.save_pretrained(str(self.model_dir))
        # 分词器一起存, 避免以后换底座版本导致词表对不上
        self.tokenizer.save_pretrained(str(self.model_dir))
        # 记录保存位置
        logger.info(f"微调模型已保存: {self.model_dir}")

    def evaluate_model(self, x_valid, y_valid):
        """在验证集上输出分类报告和混淆矩阵。

        :param x_valid: 验证集问题列表
        :param y_valid: 验证集中文标签列表
        :return: None
        """
        # 复用训练时的预处理, 保证分词和标签编码方式完全一致
        encodings, labels = self.preprocess_data(x_valid, y_valid)
        # 封装成 Dataset
        dataset = self.create_dataset(encodings, labels)

        # 只推理不训练: 不传 args 时 Trainer 会用默认参数, 足够跑 predict
        trainer = Trainer(model=self.model)
        # 取预测 logits
        predictions = trainer.predict(dataset).predictions

        # 取每行最大值的下标作为预测标签
        y_pred = np.argmax(predictions, axis=-1)

        # target_names 顺序必须和数字标签一致, 否则报告里的类别名会张冠李戴
        target_names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]
        # 输出 precision/recall/f1
        logger.info(
            f"分类评估报告:\n"
            f"{classification_report(labels, y_pred, target_names=target_names)}"
        )
        # 输出混淆矩阵
        logger.info(f"混淆矩阵:\n{confusion_matrix(labels, y_pred)}")


if __name__ == "__main__":
    # 配置和日志: 日志路径来自 config.ini, 和项目其他入口保持一致
    from base.config import Config
    from base.logger import setup_logger

    # 读取配置
    conf = Config()
    # 初始化日志
    setup_logger(conf.LOG_FILE)

    # 构造分类器（有微调模型就加载微调模型）
    classifier = QueryClassifier()

    # 数据不在位时跳过训练, 只验证模型加载/推理链路; 第一次跑必须先有数据
    if DATA_FILE.exists():
        # 有数据就训练
        classifier.train_model()
    # 没有训练数据只告警
    else:
        # 记录跳过原因
        logger.warning(f"训练数据不存在, 跳过训练: {DATA_FILE}")

    # 实测一条预测
    print(classifier.predict_category("前端课程学习周期大概多久"))
