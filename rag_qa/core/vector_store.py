# 管理向量数据库，进行文档存储和检索
#
# 检索链路（父子块）：
#   1. 建表：业务字段 + 稠密/稀疏向量，两种向量各建 IP 索引
#   2. 入库：子块编码后连同父块正文一起写入，主键用 document_process 生成的 metadata["id"]
#   3. 检索：稠密+稀疏混合召回（粗排）→ 按 parent_id 去重取父块 → BGE-Reranker 精排

import logging
import os
import sys

import torch

# 导入 Document 类，用于创建文档对象
from langchain_core.documents import Document
from milvus_model.hybrid import BGEM3EmbeddingFunction

# 导入 Milvus 相关类，用于操作向量数据库
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker

# 导入 CrossEncoder，用于重排序和 NLI 判断
from sentence_transformers import CrossEncoder

logger = logging.getLogger("EduRAG.vector_store")

# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')
# 获取core文件所在的目录的绝对路径
rag_qa_path = os.path.dirname(current_dir)
# print(f'rag_qa_path--》{rag_qa_path}')
sys.path.insert(0, rag_qa_path)
# 获取根目录文件所在的绝对位置
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)


# core/vector_store.py
# 定义 VectorStore 类，封装向量存储和检索功能
class VectorStore:
    # 初始化方法，设置向量存储的基本参数
    def __init__(
        self,
        collection_name,
        host,
        port,
        database,
        retrieval_k,
        candidate_m,
    ):
        # 设置 Milvus 集合名称
        self.collection_name = collection_name
        # 设置 Milvus 主机地址
        self.host = host
        # 设置 Milvus 端口号
        self.port = port
        # 设置 Milvus 数据库名称
        self.database = database

        # 检查 CUDA 是否可用：有 GPU 就把编码和重排都放到 GPU 上
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 记录本次使用的设备，跑不上 GPU 时能从日志里直接看出来
        logger.info(f"使用设备：{self.device}")

        # 初始化 BGE-Reranker 模型，用于重排序检索结果
        reranker_path = os.path.join(rag_qa_path, "models", "bge-reranker-large")
        self.reranker = CrossEncoder(reranker_path, device=self.device)

        # 初始化 BGE-M3 嵌入函数，使用 CPU 设备，不启用 FP16
        m3_path = os.path.join(rag_qa_path, "models", "bge-m3")
        # use_fp16 表示权重类型的精度,其中fp16只支持GPU
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=m3_path,
            use_fp16=(self.device == "cuda"),
            device=self.device,
        )

        # 获取稠密向量的维度
        self.dense_dim = self.embedding_function.dim["dense"]

        # 初始化 Milvus 客户端，连接到指定主机和数据库
        self.client = MilvusClient(
            uri=f"http://{self.host}:{self.port}", db_name=self.database
        )

        self.retrieval_k = retrieval_k
        self.candidate_m = candidate_m

        # 调用方法创建或加载 Milvus 集合
        self._create_or_load_collection()

    # 定义私有方法，创建或加载 Milvus 集合
    def _create_or_load_collection(self):
        # 检查指定集合是否已存在
        if not self.client.has_collection(self.collection_name):
            # 创建集合 Schema，禁用自动 ID，启用动态字段
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加 ID 字段，作为主键，VARCHAR 类型，最大长度 100
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=100,
            )
            # 添加文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(
                field_name="text", datatype=DataType.VARCHAR, max_length=65535
            )
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=self.dense_dim,
            )
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(
                field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR
            )
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(
                field_name="parent_id", datatype=DataType.VARCHAR, max_length=100
            )
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(
                field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535
            )
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(
                field_name="source", datatype=DataType.VARCHAR, max_length=50
            )
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(
                field_name="timestamp", datatype=DataType.VARCHAR, max_length=50
            )

            # 创建索引参数对象
            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加 IVF_FLAT 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128},  # 簇
            )
            # 为稀疏向量字段添加 SPARSE_INVERTED_INDEX 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                # 建索引时丢掉权重最小的 20% 词项，降噪的同时缩小索引
                params={"drop_ratio_build": 0.2},
            )

            # 创建 Milvus 集合，应用定义的 Schema 和索引参数
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )
            # 记录创建集合的日志
            logger.info(f"已创建集合 {self.collection_name}")
        # 如果集合已存在
        else:
            # 记录加载集合的日志
            logger.info(f"已加载集合 {self.collection_name}")
        # Milvus 存储与查询分离：不 load 的话数据还留在磁盘，搜索会直接报未加载
        self.client.load_collection(self.collection_name)

    # 定义方法，向向量存储添加文档
    def add_documents(self, documents):
        # 提取所有文档的内容列表
        texts = [doc.page_content for doc in documents]
        # 使用 BGE-M3 嵌入函数生成文档的嵌入
        embeddings = self.embedding_function(texts)
        # 初始化空列表，用于存储插入的数据
        data = []
        # 遍历每个文档，带上索引 i
        for i, doc in enumerate(documents):
            # 主键沿用上游算好的稳定 ID，不再用正文哈希
            doc_id = doc.metadata.get("id")
            if not doc_id:
                # 没有 id 说明不是 document_process 产出的块，宁可报错也别静默写坏数据
                raise ValueError(
                    f"文档缺少 metadata['id']: {doc.metadata.get('file_path')}"
                )
            # 超出字段存储上限
            if len(doc_id) > 100:
                raise ValueError(f"id 超长({len(doc_id)}): {doc_id}")

            # 初始化稀疏向量字典
            sparse_vector = {}
            # 获取第 i 行的稀疏向量数据
            row = embeddings["sparse"].getrow(i)
            # 获取稀疏向量的非零值索引
            indices = row.indices
            # 获取稀疏向量的非零值
            values = row.data
            # 将索引和值配对，填充稀疏向量字典
            # 稀疏向量的索引/值是 numpy 类型，转成 Python 原生类型再交给 pymilvus
            for idx, value in zip(indices, values):
                sparse_vector[int(idx)] = float(value)
            # 创建数据字典，包含所有字段
            # 子块行里冗余存一份父块正文：命中子块就能直接拿到父块，不用回表再查一次
            data.append(
                {
                    "id": doc_id,
                    "text": doc.page_content,
                    # 稠密向量转成 list，避免部分版本序列化 ndarray 失败
                    "dense_vector": embeddings["dense"][i].tolist(),
                    "sparse_vector": sparse_vector,
                    "parent_id": doc.metadata["parent_id"],
                    "parent_content": doc.metadata["parent_content"],
                    "source": doc.metadata.get("source", "unknown"),
                    "timestamp": doc.metadata.get("timestamp", "unknown"),
                }
            )
        # 检查是否有数据需要插入
        if data:
            # 分批写入：单次 gRPC 请求过大会被 Milvus 拒绝（默认上限约 64MB）
            batch_size = 500
            for start in range(0, len(data), batch_size):
                # 取当前批次，最后一批可能不足 batch_size
                batch = data[start : start + batch_size]
                # upsert 以主键为单位覆盖，同一批数据重复执行结果一致
                self.client.upsert(collection_name=self.collection_name, data=batch)
                # 打印累计进度，大目录入库时能看出卡在哪一批
                logger.info(f"已写入 {start + len(batch)}/{len(data)} 个文档")

    # 两阶段检索：混合召回负责快，BGE-Reranker 负责准；返回的是去重后的父块
    def hybrid_search_with_rerank(self, query, k=None, source_filter=None):
        # 不传就用构造时给的默认值
        k = self.retrieval_k if k is None else k

        # 使用 BGE-M3 嵌入函数生成查询的嵌入
        query_embeddings = self.embedding_function([query])
        # 获取查询的稠密向量，转成 list 再放进检索请求
        dense_query_vector = query_embeddings["dense"][0].tolist()
        # 初始化查询的稀疏向量字典
        sparse_query_vector = {}
        # 获取查询稀疏向量的第 0 行数据
        row = query_embeddings["sparse"].getrow(0)
        # 获取稀疏向量的非零值索引
        indices = row.indices
        # 获取稀疏向量的非零值
        values = row.data
        # 将索引和值配对，填充稀疏向量字典，同样转原生类型
        for idx, value in zip(indices, values):
            sparse_query_vector[int(idx)] = float(value)

        # 不传来源时 expr 传 None，避免空字符串被当成非法表达式
        if source_filter and ("'" in source_filter or '"' in source_filter):
            raise ValueError(f"非法的来源过滤值: {source_filter}")

        filter_expr = f"source == '{source_filter}'" if source_filter else None

        # 创建稠密向量搜索请求
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            # nprobe 只探测最近的 10 个簇：用少量召回率换查询速度
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr,
        )
        # 创建稀疏向量搜索请求
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr,
        )

        # 加权粗排：权重按 reqs 顺序给（dense=1.0、sparse=0.7），内部会先归一化再融合
        ranker = WeightedRanker(1.0, 0.7)
        # 执行混合搜索，返回 Top-K 结果
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=k,
            output_fields=[
                "id",
                "text",
                "parent_id",
                "parent_content",
                "source",
                "timestamp",
            ],
        )[0]

        # 将搜索结果转换为 Document 对象列表
        sub_chunks = [self._doc_from_hit(hit["entity"]) for hit in results]
        # 从子块中提取去重的父文档
        parent_docs = self._get_unique_parent_docs(sub_chunks)
        # 如果只有1个文档，直接返回跳过重排序
        if len(parent_docs) < 2:
            return parent_docs[: self.candidate_m]
        # 如果有父文档，进行重排序
        if parent_docs:
            # 创建查询与文档内容的配对列表
            pairs = [[query, doc.page_content] for doc in parent_docs]
            # 使用 BGE-Reranker 计算每个配对的得分
            scores = self.reranker.predict(pairs)
            # 根据得分从高到低排序文档
            ranked_parent_docs = [
                doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)
            ]
        # 如果没有父文档，返回空列表
        else:
            ranked_parent_docs = []

        # 返回前 k 个重排序后的文档
        return ranked_parent_docs[: self.candidate_m]

    # 定义私有方法，从检索到的子块中提取去重后的父文档
    def _get_unique_parent_docs(self, sub_chunks):
        # 记录出现过的父块 ID，按“身份”去重，避免正文相同的不同父块被误合并
        seen_parent_ids = set()
        # 初始化结果列表，保证每个父块只出现一次
        unique_docs = []
        # 遍历混合检索返回的每个子块
        for chunk in sub_chunks:
            # 取出子块所属父块的唯一 ID，由 document_process 写入并随 split_documents 深拷贝下来
            parent_id = chunk.metadata.get("parent_id")
            # 取出父块正文；兼容没有该字段的老数据，退回使用子块正文
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            # 缺少 parent_id 视为脏数据直接跳过，不退回按正文去重，否则又会误合并
            if not parent_id:
                continue
            # 同一父块被多个子块命中时只保留第一次；正文空白的父块也跳过
            if parent_id in seen_parent_ids or not parent_content:
                continue
            # 用父块正文加子块元数据构造父文档，保留 source / parent_id 等来源信息
            unique_docs.append(
                Document(page_content=parent_content, metadata=dict(chunk.metadata))
            )
            # 标记该父块已入结果，后续同 ID 的子块在下一轮循环里被跳过
            seen_parent_ids.add(parent_id)
        # 返回去重后的父文档列表，交给重排序环节
        return unique_docs

    # 定义私有方法，从 Milvus 查询结果创建 Document 对象
    def _doc_from_hit(self, hit):
        # 创建并返回 Document 对象，填充内容和元数据
        return Document(
            page_content=hit.get("text"),
            metadata={
                # 带上主键：以后要把这些父文档再写回库时才不会缺 id
                "id": hit.get("id"),
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp"),
            },
        )

    # 清理某个文件的旧块：文件内容一变 part_id 就变，不删旧的会和重新入库的块一起被召回
    def delete_by_file_key(self, file_key):
        # file_key 是 _file_key() 生成的 10 位十六进制，格式不对直接拒绝，避免拼出全匹配
        if not file_key or len(file_key) != 10:
            raise ValueError(f"非法的 file_key: {file_key!r}")
        self.client.delete(
            collection_name=self.collection_name,
            filter=f'id like "{file_key}%"',
        )
        logger.info(f"已删除文件 {file_key} 的旧块")
