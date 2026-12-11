# RAGAS 评估脚本：读取问答结果，计算忠实度 / 答案相关性 / 上下文精确率 / 召回率
#
# 输入：rag_evaluate_data.json，JSON 数组，每条形如
#   {"question": "...", "context": ["..."], "answer": "...", "ground_truth": "..."}
# 默认放本脚本同目录，也可以通过命令行参数指定
#
# 用法：
#   python rag_qa/rag_assesment/rag_as.py
#   python rag_qa/rag_assesment/rag_as.py <数据文件>
#
# LLM 走 config.ini 的 LLM_*（OpenAI 兼容接口）；
# 向量用本地 rag_qa/models/bge-m3，不依赖额外的 embedding API
# 额外依赖：ragas==0.2.15、langchain-openai==0.2.14、
# langchain-huggingface==0.1.2、tiktoken==0.8.0
# （ragas 0.1.x 依赖 langchain<0.3，会和本项目 langchain 0.3 冲突）

# 导入 json：读取评估数据
import json

# 导入 logging：按模块名取 logger
import logging

# 导入 sys：直接运行时改搜索路径、读命令行参数
import sys

# 导入 Path：锚定项目根、模型和默认数据文件
from pathlib import Path

# 直接运行本文件时 sys.path[0] 是 rag_assesment/，先把项目根加进来，
# 否则下面 from base.xxx 会失败；被 import 时这段不执行
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 导入 torch：判断是否有 GPU
import torch

# 导入 Dataset：构建 RAGAS 需要的数据格式
from datasets import Dataset

# 导入 HuggingFaceEmbeddings：本地 BGE-M3 的 LangChain 封装
from langchain_huggingface import HuggingFaceEmbeddings

# 导入 ChatOpenAI：按 OpenAI 兼容协议调用 config.ini 里的 LLM
from langchain_openai import ChatOpenAI

# 导入 RAGAS 评估函数、指标和 LangChain 包装器
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

# 导入配置类：LLM 地址、密钥、模型名都来自 config.ini
from base.config import Config

# 导入日志初始化
from base.logger import setup_logger

# 初始化日志
logger = logging.getLogger(__name__)

# 项目根：parents[0]=rag_assesment, parents[1]=rag_qa, parents[2]=项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# rag_qa 目录：模型相对它定位
RAG_DIR = Path(__file__).resolve().parents[1]
# 本地 BGE-M3：RAGAS 计算答案相关性时用，避免依赖外部 embedding API
BGE_M3_DIR = RAG_DIR / "models" / "bge-m3"
# 默认评估数据：和脚本放在同一目录
DEFAULT_DATA_FILE = Path(__file__).resolve().parent / "rag_evaluate_data.json"

# 四个评估指标：忠实度、答案相关性、上下文精确率、上下文召回率
METRICS = [
    faithfulness,  # 忠实度
    answer_relevancy,  # 答案相关性
    context_precision,  # 上下文精确率
    context_recall,  # 上下文召回率
]


# ---------------------------- 主流程 ----------------------------


def main(data_file=None):
    """执行 RAGAS 评估并打印结果。

    :param data_file: 评估数据文件；None 时用脚本同目录的 rag_evaluate_data.json
    :return: None
    """
    # 读取配置
    conf = Config()
    # 初始化日志
    setup_logger(conf.LOG_FILE)

    # 解析数据文件路径并确认存在
    data_path = _resolve_data_file(data_file)
    # 读数据并转成 RAGAS 需要的 Dataset
    dataset = _load_dataset(data_path)

    # LLM 走项目配置的 OpenAI 兼容接口，再包成 RAGAS 认的 LLM
    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=conf.LLM_MODEL,
            api_key=conf.LLM_API_KEY,
            base_url=conf.LLM_BASE_URL,
            # 评估要可复现，温度压低
            temperature=0,
        )
    )
    # 向量用本地 BGE-M3，再包成 RAGAS 认的 embeddings
    embeddings = _build_embeddings()

    # 记录评估开始
    logger.info(f"开始 RAGAS 评估: {data_path}")
    # 执行评估
    result = evaluate(
        dataset=dataset,
        metrics=METRICS,
        llm=llm,
        embeddings=embeddings,
    )
    # 打印评估结果
    print(result)


# ---------------------------- 主流程调用的辅助方法 ----------------------------


def _resolve_data_file(data_file):
    """把传入路径解析成绝对路径，并确认文件存在。

    :param data_file: 数据文件路径；None 时用 DEFAULT_DATA_FILE
    :return: 绝对路径
    :raises FileNotFoundError: 文件不存在
    """
    # 不传就用脚本同目录的默认文件
    path = DEFAULT_DATA_FILE if data_file is None else Path(data_file)
    # 相对路径按项目根解析，保证从任意工作目录启动结果一致
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    # 文件不存在直接报错，避免后面读文件时报难懂的异常
    if not path.is_file():
        raise FileNotFoundError(f"评估数据不存在: {path}")
    # 返回绝对路径
    return path


def _load_dataset(data_path):
    """读取 JSON 并转成 RAGAS 的 Dataset。

    :param data_path: 评估数据文件
    :return: datasets.Dataset，含 user_input/retrieved_contexts/response/reference 四列
    :raises ValueError: 数据为空
    """
    # 逐条读取评估数据
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # 空数据没法评估
    if not data:
        raise ValueError(f"评估数据为空: {data_path}")

    # 转成 RAGAS 0.2 约定的字段名；context 允许写成字符串，这里统一成列表
    ragas_dict = {
        "user_input": [item["question"] for item in data],
        "retrieved_contexts": [
            item["context"] if isinstance(item["context"], list) else [item["context"]]
            for item in data
        ],
        "response": [item["answer"] for item in data],
        "reference": [item["ground_truth"] for item in data],
    }
    # 封装成 RAGAS 需要的 Dataset
    return Dataset.from_dict(ragas_dict)


def _build_embeddings():
    """加载本地 BGE-M3，供 RAGAS 计算答案相关性。

    :return: 包成 RAGAS 接口的 Embeddings 实例
    :raises FileNotFoundError: 模型目录不存在
    """
    # 模型不存在时直接报错，避免 sentence-transformers 抛难懂的异常
    if not BGE_M3_DIR.is_dir():
        raise FileNotFoundError(f"BGE-M3 模型目录不存在: {BGE_M3_DIR}")
    # 有 GPU 用 GPU，否则 CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 记录设备，跑得慢时能一眼看出是不是没上 GPU
    logger.info(f"RAGAS 评估使用嵌入设备: {device}")
    # BGE-M3 检索向量做归一化，和向量库里的用法保持一致
    return LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=str(BGE_M3_DIR),
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
    )


# 仅当直接运行本文件时执行；第一个参数作为数据文件
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
