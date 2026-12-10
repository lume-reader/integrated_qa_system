# -*- coding:utf-8-*-
# 导入标准库
import json
import os
import torch
import sys

# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')
# 获取core文件所在的目录的绝对路径
rag_qa_path = os.path.dirname(current_dir)
# 获取根目录文件所在的绝对位置
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)
# 导入日志
from base import logger
# 导入numpy
import numpy as np
# 导入 Transformers 库
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
# 导入train_test_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


class QueryClassifier:
    def __init__(self, model_path="bert_query_classifier"):
        # 初始化模型路径
        self.model_path = model_path # 此路径是相对路径,指的是微调好之后的模型存储路径
        # 加载 BERT 分词器
        bert_path = os.path.join(rag_qa_path, 'models', 'bert-base-chinese')
        # self.tokenizer = BertTokenizer.from_pretrained("../models/bert-base-chinese") # 相对路径
        self.tokenizer = BertTokenizer.from_pretrained(bert_path) # 绝对路径
        # 初始化模型
        self.model = None
        # 确定设备（GPU 或 CPU）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 记录设备信息
        # logger.info(f"使用设备: {self.device}")
        # 定义标签映射
        self.label_map = {"通用知识": 0, "专业咨询": 1}
        # 加载模型
        self.load_model()

    # 目的:是加载原始的预训练模型(通义:中文文本分类)
    def load_model(self):
        # 检查模型路径是否存在
        if not os.path.exists(self.model_path): # 不存在微调好的模型,只能加载本地基础模型
            # 加载预训练模型
            self.model = BertForSequenceClassification.from_pretrained('../models/bert-base-chinese')
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录加载成功的日志
            logger.info('本地基础预训练模型加载成功!')
        #  初始化新模型
        else:
            # 加载微调后的模型
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录初始化模型的日志
            logger.info('微调后的模型加载成功!')

    def train_model(self, data_file="model_generic_2000.json"):
        pass
        '''
            数据预处理: 提取数据集里面的特征和标签, 数据切分(训练集,测试集,验证集,8:1:1), 分词处理(input_ids,掩码..),数据封装成DataSet)
        '''
        # 加载数据集
        # 1.判断文件是否存在
        if not os.path.exists(data_file):
            raise FileNotFoundError(f'传递的文件:{data_file},不存在') # 抛异常,当前不处理
        # 2.读取文件,并转成json
        with open(data_file,'r',encoding='utf-8') as rf:
            lines = [json.loads(i) for i in rf.readlines()]
        # print(lines)
        # 3.获取问题和标签
        # 3.1获取所有的问题(特征)
        x = [i['query'] for i in lines]
        # 3.2获取所有的标签
        y = [i['label'] for i in lines]

        # 4.数据划分
        x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=30)
        x_test,x_valid,y_test,y_valid = train_test_split(x_test,y_test,test_size=0.5,random_state=20)
        # 5. 数据预处理:训练和测试,分词 + 获取标签类别[0,1]
        encodings_train,labels_train = self.preprocess_data(x_train, y_train)
        encodings_test,labels_test = self.preprocess_data(x_test, y_test)

        # 6.获取dataset对象: create_dataset
        dataset_train = self.create_dataset(encodings_train, labels_train)
        dataset_test = self.create_dataset(encodings_test, labels_test)

        # 7.设置训练参数
        training_args = TrainingArguments(
            output_dir="./bert_results",  # 模型（检查点）以及日志保存的路径等，
            num_train_epochs=3,  # 训练的轮次,从3轮,选择训练测试结果,最准确的一轮,作为最后的模型权重,持久化存储
            per_device_train_batch_size=8,  # 训练的批次
            per_device_eval_batch_size=8,  # 验证批次
            warmup_steps=20,  # 学习率预热的步数
            weight_decay=0.01,  # 权重衰减系数,L2
            logging_dir="./bert_logs",  # 日志保存路径:如果想生成这个文件夹，需要安装tensorboard
            logging_steps=10,  # 每隔多少步打印日志
            eval_strategy="epoch",  # 每轮都进行评估
            save_strategy="epoch",  # 每轮都进行检查点的模型保存
            load_best_model_at_end=True,  # 加载最优的模型
            save_total_limit=1,  # 只保存一个检查点，其他被覆盖
            metric_for_best_model="eval_loss",  # 评估最优模型的指标（验证集损失）,内部自动评估引用
            fp16=True  # 默认值False,指的是运行在CPU上,如果笔记本支持cuda,可以选择fp16=True
        )

        # 8. 初始化Trainer
        trainer = Trainer(
            model=self.model, # 运行在显存/内存
            args= training_args,
            train_dataset=dataset_train, # 训练集
            eval_dataset=dataset_test, # 测试集
            compute_metrics=self.compute_metrics # 在每一轮训练完成之后,自定义的评估指标(准确分),并打印在控制台
        )

        # 9. 训练模型
        # trainer.train()
        # 10. 模型保存
        # self.save_model()

        # 11. 对验证集进行训练好的模型验证
        self.evaluate_model(x_valid,y_valid)

    def preprocess_data(self, texts, labels):
        """预处理数据为 BERT 输入格式"""
        # .tokenizer(xx,truncation=x,padding=xx,max_length=xx,return_tensors=xx)
        encodings =  self.tokenizer(
            texts,
            truncation=True, # 截断
            padding='max_length', # 填充到最大长度
            max_length=128,
            return_tensors='pt'
        )

        # 把标签数据映射到0,1
        labels = [self.label_map[i] for i in labels]
        return encodings,labels

    def save_model(self):
        """保存模型:save_pretrained"""
        self.model.save_pretrained(self.model_path)
        """保存分词器"""
        self.tokenizer.save_pretrained(self.model_path)
        # 日志打印
        logger.info('模型训练并保存成功!')


    def create_dataset(self, encodings, labels):

        # 自定义Dataset类
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                super().__init__()
                self.encodings = encodings
                self.labels = labels

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, idx): # 模型训练的时候,会自动调用 ,idx对应的是数据集里面的第idx条数据 ,每一条数据都有对应的三个字段:input_ids,....
                # for key, value in self.encodings.items():
                #     print(key, value)
                dicts = {key: value[idx] for key, value in self.encodings.items()}
                dicts['labels'] = torch.tensor(self.labels[idx])
                return dicts
        return Dataset(encodings,labels)

    def compute_metrics(self, eval_pred):
        """计算评估指标"""
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)  # 按行取最大值对应的下标id
        accuracy = (predictions == labels).mean() # 统计True占总数的比例,结果就是准确度
        return {"accuracy": accuracy}

    """评估模型性能"""

    def evaluate_model(self, x_test, label_test):
        pass
        # 1.分词处理,labels_test是真实验证集标签
        encodings_test, labels_test = self.preprocess_data(x_test, label_test)

        # 2.获取数据集:create_dataset
        dataset = self.create_dataset(encodings_test, labels_test)

        # 3. 加载训练模型:Trainer
        trainer = Trainer(self.model)
        # 4.模型预测
        predict = trainer.predict(dataset)
        # 5. 获取标签:np.argmax
        pre_label = np.argmax(predict.predictions, axis=1) # 预测标签
        # 6. 模型分类报告,混淆矩阵 : 比较真实标签和预测的标签
        logger.info(f'分类报告:{classification_report(labels_test,pre_label,target_names=["通用知识", "专业咨询"])}')
        logger.info(f'混淆矩阵:{confusion_matrix(labels_test,pre_label)}')


    # 模型分类预测
    def predict_category(self, query):  # query:提示词
        pass
        # 检查模型是否加载
        if self.model is None:
            # 模型未加载，记录错误
            logger.error('模型加载错误')
            # 默认返回通用知识
            return '通用知识'

        # 对查询进行编码
        encodings = self.tokenizer(
            query,
            truncation=True, padding=True,
            max_length=128,
            return_tensors='pt'
        )
        # 将编码移到指定设备
        encodings = {k:v.to(self.device) for k,v in encodings.items()}
        # 不计算梯度，进行预测
        with torch.no_grad():  # 梯度计算主要用在模型的训练
            # 获取预测结果
            output = self.model(**encodings)
            pre = torch.argmax(output.logits, dim=1).item()
        # 根据预测结果返回类别
        return '专业知识' if pre ==1 else '通用知识'

if __name__ == '__main__':
    # 1. 模型加载初始化
    query_classify = QueryClassifier()
    # 2. 训练模型
    data_file = r'/integrated_qa_system/rag_qa/data/model/model_generic_2000.json'

    # 3.模型预测
    # model = query_classify.train_model(data_file)
    result = query_classify.predict_category(query="什么是面向对象编程的三大特性？")
    print(result)