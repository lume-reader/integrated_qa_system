# 处理输入文档，分块并准备向量存储
#
# 文档处理三步：
#   1. 解析器映射：按后缀从 document_loaders 选加载器（txt/pdf/docx/ppt/pptx/jpg/png/md）
#   2. 加载文档：遍历目录取后缀，调加载器，补 source/file_path/relative_path/part_id/timestamp
#   3. 父子切块：先切父块再切子块，子块带上 parent_id、parent_content 和稳定 id
#
# 稳定 id 格式 {file_key}_{part_id}_p{j}_child_{k}，与遍历顺序、机器绝对路径无关

# 导入 hashlib：给元素正文和文件路径算稳定哈希
import hashlib
# 导入日志模块
import logging
# 导入 os：遍历目录、拼路径、取扩展名
import os
# 导入时间工具：给本批文档打同一个 UTC 时间戳
from datetime import datetime, timezone

# 直接运行本文件时 sys.path[0] 是 core/ 目录，先把项目根加进来，
# 否则下面 from rag_qa.xxx 的包内绝对导入会失败；被 import 时这段不执行
if __name__ == "__main__":
    # 导入 sys：修改模块搜索路径
    import sys
    # 导入 Path：定位项目根目录
    from pathlib import Path

    # 把项目根目录插到搜索路径最前面
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 统一写成包内绝对导入，避免依赖 sys.path 里恰好有 rag_qa 目录
# 导入中文递归切分器：按中文标点递归切块
from rag_qa.edu_text_spliter import ChineseRecursiveTextSplitter
# 导入纯文本加载器
from langchain_community.document_loaders import TextLoader
# 导入 Markdown 加载器：按元素解析
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader
# MarkdownTextSplitter 是 langchain 自带的切分器，不属于本项目切分器包
from langchain_text_splitters import MarkdownTextSplitter

# 导入本项目四个 OCR 加载器：Word、图片、PDF、PPT
from rag_qa.edu_document_loaders import (
    OCRDOCLoader,
    OCRIMGLoader,
    OCRPDFLoader,
    OCRPPTLoader,
)

# 初始化日志
logger = logging.getLogger(__name__)

# 定义支持的文件类型及其对应的加载器字典
document_loaders = {
    ".txt": TextLoader,  # 纯文本
    ".pdf": OCRPDFLoader,  # PDF（OCR）
    ".docx": OCRDOCLoader,  # Word（OCR）
    ".ppt": OCRPPTLoader,  # PPT（OCR）
    ".pptx": OCRPPTLoader,  # PPTX（OCR）
    ".jpg": OCRIMGLoader,  # 图片（OCR）
    ".png": OCRIMGLoader,  # 图片（OCR）
    ".md": UnstructuredMarkdownLoader,  # Markdown
}


# ---------------------------- 文档加载 ----------------------------

def load_documents_from_directory(directory_path):
    """遍历目录，按后缀选择加载器并补全文档元数据。

    :param directory_path: 待处理目录，可含子目录
    :return: Document 列表；每项带 source/file_path/relative_path/
             part_id/timestamp
    :raises FileNotFoundError: 目录不存在
    """
    # 汇总所有加载出来的文档
    documents = []

    # 取出支持的扩展名集合
    supported_extensions = document_loaders.keys()

    # 入口归一成绝对路径：之后 walk 出来的 root 全都是绝对的
    directory_path = os.path.abspath(directory_path)

    # 学科名 = 目录名去掉 _data 后缀，作为 source 元数据
    source = os.path.basename(os.path.normpath(directory_path)).removesuffix("_data")

    # 路径是否正确
    if not os.path.isdir(directory_path):
        # 目录不存在直接报错，避免空跑
        raise FileNotFoundError(f"文档目录不存在: {directory_path}")

    # 固定添加时间
    batch_ts = datetime.now(timezone.utc).isoformat()

    # 遍历指定目录及其子目录
    for root, dirs, files in os.walk(directory_path):
        # 遍历顺序固定，日志和调试时结果可复现
        dirs.sort()
        # 文件也排序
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
                # 单个文件失败不影响其他文件
                try:
                    # 根据扩展名获取对应的加载器
                    loader_class = document_loaders[file_extension]
                    # 实例化加载器对象，传入文件路径
                    if file_extension == ".txt":
                        # 文本文件自动探测编码
                        loader = loader_class(file_path, autodetect_encoding=True)
                    elif file_extension == ".md":
                        # Markdown 按元素解析，保留标题等结构
                        loader = loader_class(file_path, mode="elements")
                    else:
                        # OCR 类加载器只接收路径
                        loader = loader_class(file_path)
                    # 调用加载器对象加载文件内容，返回文档列表(可能是多个部分)
                    loaded_docs = loader.load()
                    # 遍历加载的内容
                    for fallback_index, doc in enumerate(loaded_docs):
                        # 添加类别信息
                        doc.metadata["source"] = source
                        # 添加原文档路径
                        doc.metadata["file_path"] = file_path
                        # 记录相对路径，跨机器保持稳定
                        doc.metadata["relative_path"] = relative_path
                        # 用元素正文做标识：不依赖页号/顺序，同页多元素也不会撞
                        part_id = hashlib.sha256(
                            doc.page_content.encode("utf-8")
                        ).hexdigest()[:8]
                        # 正文哈希 + 同页序号，得到元素级 id
                        doc.metadata["part_id"] = f"{part_id}_{fallback_index}"
                        # 添加 文档添加的时间戳
                        doc.metadata["timestamp"] = batch_ts

                    # 将加载的文档添加到总列表中
                    documents.extend(loaded_docs)
                    # 记录日志
                    logger.info(f"成功加载文件: {file_path}")
                # 加载失败只记录，继续处理下一个文件
                except Exception:
                    # 带上完整堆栈
                    logger.exception(f"加载文件 {file_path} 失败")
            # 不支持的后缀只告警
            else:
                # 记录不支持的文件
                logger.warning(f"不支持的文件类型: {file_path}")

    # 返回本目录加载出的全部文档
    return documents


# ---------------------------- 父子切块 ----------------------------

def process_documents(
    directory_path,
    parent_chunk_size,
    child_chunk_size,
    chunk_overlap,
):
    """加载目录下文档并做父子两级切块，返回子块。

    :param directory_path: 待处理目录，可含子目录
    :param parent_chunk_size: 父块大小
    :param child_chunk_size: 子块大小
    :param chunk_overlap: 切块重叠长度
    :return: 子块 Document 列表；每块带 id/parent_id/parent_content 及来源元数据
    """
    # 从指定目录加载所有文档
    documents = load_documents_from_directory(directory_path)
    # 记录加载的文档总数日志
    logger.info(f"加载的文档数量: {len(documents)}")

    # 初始化父块和子块分词器(通用)
    parent_splitter = ChineseRecursiveTextSplitter(
        chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap
    )
    # 子块切分器：块更小，用于向量召回
    child_splitter = ChineseRecursiveTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=chunk_overlap
    )
    # 初始化md专用分词器
    markdown_parent_splitter = MarkdownTextSplitter(
        chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap
    )
    # Markdown 子块切分器
    markdown_child_splitter = MarkdownTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=chunk_overlap
    )

    # 收集所有子块
    child_chunks = []
    # 遍历每个原始文档带上索引i
    for doc in documents:
        # 获取文件扩展名
        file_extension = os.path.splitext(doc.metadata.get("file_path"))[1].lower()

        # 选择切分器
        is_markdown = file_extension == ".md"
        # Markdown 用按结构切分的切分器
        if is_markdown:
            # 父块用 Markdown 切分器
            parent_splitter_to_use = markdown_parent_splitter
            # 子块用 Markdown 切分器
            child_splitter_to_use = markdown_child_splitter
        # 其他类型用中文递归切分器
        else:
            # 父块用通用切分器
            parent_splitter_to_use = parent_splitter
            # 子块用通用切分器
            child_splitter_to_use = child_splitter

        # 文件级稳定前缀 + 元素标识，和遍历顺序、机器路径都无关
        file_key = _file_key(doc.metadata["source"], doc.metadata["relative_path"])
        # 取出元素级标识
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


# ---------------------------- 稳定 ID ----------------------------

def _file_key(subject, relative_path):
    """由学科 + 相对路径算文件级稳定前缀，与机器路径和遍历顺序无关。

    :param subject: 数据目录名去掉 _data 后缀得到的学科标识
    :param relative_path: 相对数据目录的文件路径
    :return: 10 位十六进制 file_key
    """
    # 统一成正斜杠，避免 Windows 与 Linux 算出不同的哈希
    raw = f"{subject}/{relative_path}".replace("\\", "/")
    # 取 SHA-256 前 10 位十六进制作为文件前缀
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


if __name__ == "__main__":
    # 导入 shutil：自测结束删临时目录
    import shutil
    # 导入 Path：拼临时目录路径
    from pathlib import Path

    # 导入日志初始化
    from base.logger import setup_logger

    # 初始化日志
    setup_logger()

    # 语料写在项目目录下的临时文件夹，跑完清理（受限环境下系统 %TEMP% 可能不可写）
    project_root = Path(__file__).resolve().parents[2]
    # 自测专用临时目录
    tmp_dir = project_root / "_doc_process_selftest"
    # 放语料的子目录，目录名带 _data 会被去掉作为 source
    doc_dir = tmp_dir / "python_data"
    # 递归创建目录
    doc_dir.mkdir(parents=True, exist_ok=True)
    # 不管断言是否失败都要清理临时目录
    try:
        # 写一个能切成多块的中文样本文档
        (doc_dir / "基础.txt").write_text(
            "Python 列表是可变序列，支持增删改查。\n" * 6
            + "字典的键必须可哈希。\n" * 6,
            encoding="utf-8",
        )
        # 只放 txt：Markdown 加载依赖 unstructured + nltk 语料，自测不强行依赖外部资源；
        # 需要验证 .md 分支时，把 Markdown 文件放进真实目录再调 process_documents 即可
        # chunk 参数取得比较小，保证样本文档能被切成多个父块/子块
        chunks = process_documents(str(doc_dir), 120, 40, 10)
    # 清理临时语料
    finally:
        # 无论成功失败都删掉临时语料，避免污染工作区
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 校验切块结果的基本约束
    assert chunks, "没有切出任何子块"
    # 取出所有子块 id
    ids = [chunk.metadata["id"] for chunk in chunks]
    # id 必须全局唯一
    assert len(ids) == len(set(ids)), "子块 id 存在重复"
    # 子块 id 的前缀必须等于 parent_id
    assert all(
        chunk.metadata["id"].split("_child_")[0] == chunk.metadata["parent_id"]
        for chunk in chunks
    ), "子块 id 与 parent_id 不对应"
    # 每个子块都要带父块正文
    assert all(
        chunk.metadata.get("parent_content") for chunk in chunks
    ), "parent_content 为空"
    # 不能有空子块
    assert all(chunk.page_content.strip() for chunk in chunks), "存在空子块"

    # 打印子块总数
    print(f"OK: {len(chunks)} 个子块")
    # 抽样打印前三个子块
    for chunk in chunks[:3]:
        # 打印 id、来源和正文前 20 字
        print(
            f"  {chunk.metadata['id']} | "
            f"source={chunk.metadata['source']} | "
            f"{chunk.page_content[:20].strip()}"
        )
