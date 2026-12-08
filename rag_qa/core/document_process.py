# 处理输入文档，分块并准备向量存储
#
# 文档处理三步：
#   1. 解析器映射：按后缀从 document_loaders 选加载器（txt/pdf/docx/ppt/pptx/jpg/png/md）
#   2. 加载文档：遍历目录取后缀，调加载器，补 source/file_path/relative_path/part_id/timestamp
#   3. 父子切块：先切父块再切子块，子块带上 parent_id、parent_content 和稳定 id
#
# 稳定 id 格式 {file_key}_{part_id}_p{j}_child_{k}，与遍历顺序、机器绝对路径无关

import hashlib
import logging
import os
from datetime import datetime, timezone

from edu_text_spliter import ChineseRecursiveTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader

from rag_qa.edu_document_loaders import (
    OCRDOCLoader,
    OCRIMGLoader,
    OCRPDFLoader,
    OCRPPTLoader,
)
from rag_qa.edu_text_spliter import MarkdownTextSplitter

logger = logging.getLogger(__name__)

# 定义支持的文件类型及其对应的加载器字典
document_loaders = {
    ".txt": TextLoader,
    ".pdf": OCRPDFLoader,
    ".docx": OCRDOCLoader,
    ".ppt": OCRPPTLoader,
    ".pptx": OCRPPTLoader,
    ".jpg": OCRIMGLoader,
    ".png": OCRIMGLoader,
    ".md": UnstructuredMarkdownLoader,
}


def load_documents_from_directory(directory_path):
    documents = []

    supported_extensions = document_loaders.keys()

    # 入口归一成绝对路径：之后 walk 出来的 root 全都是绝对的
    directory_path = os.path.abspath(directory_path)

    source = os.path.basename(os.path.normpath(directory_path)).removesuffix("_data")

    # 路径是否正确
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"文档目录不存在: {directory_path}")

    # 固定添加时间
    batch_ts = datetime.now(timezone.utc).isoformat()

    # 遍历指定目录及其子目录
    for root, dirs, files in os.walk(directory_path):
        # 遍历顺序固定，日志和调试时结果可复现
        dirs.sort()
        files.sort()

        # 遍历当前目录下的所有文件
        for file in files:
            # 构建文件的完整路径
            file_path = os.path.join(root, file)
            # 相对路径
            relative_path = os.path.relpath(file_path, directory_path).replace(
                "\\", "/"
            )
            # 获取文件扩展名并转换为小写
            file_extension = os.path.splitext(file_path)[1].lower()
            # 检查文件类型是否在支持的扩展名列表中
            if file_extension in supported_extensions:
                try:
                    # 根据扩展名获取对应的加载器
                    loader_class = document_loaders[file_extension]
                    # 实例化加载器对象，传入文件路径
                    if file_extension == ".txt":
                        loader = loader_class(file_path, autodetect_encoding=True)
                    elif file_extension == ".md":
                        loader = loader_class(file_path, mode="elements")
                    else:
                        loader = loader_class(file_path)
                    # 调用加载器对象加载文件内容，返回文档列表(可能是多个部分)
                    loaded_docs = loader.load()
                    # 遍历加载的内容
                    for fallback_index, doc in enumerate(loaded_docs):
                        # 添加类别信息
                        doc.metadata["source"] = source
                        # 添加原文档路径
                        doc.metadata["file_path"] = file_path
                        doc.metadata["relative_path"] = relative_path
                        # 用元素正文做标识：不依赖页号/顺序，同页多元素也不会撞
                        part_id = hashlib.sha256(
                            doc.page_content.encode("utf-8")
                        ).hexdigest()[:8]
                        doc.metadata["part_id"] = f"{part_id}_{fallback_index}"
                        # 添加 文档添加的时间戳
                        doc.metadata["timestamp"] = batch_ts

                    # 将加载的文档添加到总列表中
                    documents.extend(loaded_docs)
                    # 记录日志
                    logger.info(f"成功加载文件: {file_path}")
                except Exception:
                    logger.exception(f"加载文件 {file_path} 失败")
            else:
                logger.warning(f"不支持的文件类型: {file_path}")

    return documents


# 定义函数，处理文档并进行分层切分，返回子块结果
def process_documents(
    directory_path,
    parent_chunk_size,
    child_chunk_size,
    chunk_overlap,
):
    # 从指定目录加载所有文档
    documents = load_documents_from_directory(directory_path)
    # 记录加载的文档总数日志
    logger.info(f"加载的文档数量: {len(documents)}")

    # 初始化父块和子块分词器(通用)
    parent_splitter = ChineseRecursiveTextSplitter(
        chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap
    )
    child_splitter = ChineseRecursiveTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=chunk_overlap
    )
    # 初始化md专用分词器
    markdown_parent_splitter = MarkdownTextSplitter(
        chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap
    )
    markdown_child_splitter = MarkdownTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=chunk_overlap
    )

    child_chunks = []
    # 遍历每个原始文档带上索引i
    for doc in documents:
        # 获取文件扩展名
        file_extension = os.path.splitext(doc.metadata.get("file_path"))[1].lower()

        # 选择切分器
        is_markdown = file_extension == ".md"
        if is_markdown:
            parent_splitter_to_use = markdown_parent_splitter
            child_splitter_to_use = markdown_child_splitter
        else:
            parent_splitter_to_use = parent_splitter
            child_splitter_to_use = child_splitter

        # 文件级稳定前缀 + 元素标识，和遍历顺序、机器路径都无关
        file_key = _file_key(doc.metadata["source"], doc.metadata["relative_path"])
        part_id = doc.metadata["part_id"]

        # 使用父块分词器将文档切分为父块
        parent_docs = parent_splitter_to_use.split_documents([doc])
        # 遍历每个父块，带上索引 j
        for j, parent_doc in enumerate(parent_docs):
            # 为父块生成唯一 ID，格式为 "doc_i_parent_j"
            parent_id = f"{file_key}_{part_id}_p{j}"
            # 将父块 ID 添加到元数据
            parent_doc.metadata["parent_id"] = parent_id
            # 将父块内容存储到元数据
            parent_doc.metadata["parent_content"] = parent_doc.page_content

            # 使用子块分词器将父块切分为子块
            sub_chunks = child_splitter_to_use.split_documents([parent_doc])
            # 遍历每个子块，带上索引 k
            for k, sub_chunk in enumerate(sub_chunks):
                # 为子块生成唯一 ID，格式为 "parent_id_child_k"
                sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"
                # 将子块添加到子块列表中
                child_chunks.append(sub_chunk)

    # 记录子块总数日志
    logger.info(f"子块数量: {len(child_chunks)}")
    # 返回所有子块列表
    return child_chunks


def _file_key(subject, relative_path):
    # 统一成正斜杠，避免 Windows 与 Linux 算出不同的哈希
    raw = f"{subject}/{relative_path}".replace("\\", "/")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
