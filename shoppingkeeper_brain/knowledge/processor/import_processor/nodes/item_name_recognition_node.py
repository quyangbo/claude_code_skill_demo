from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from langchain_openai import OpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import MilvusClient, DataType
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from knowledge.processor.import_processor.base import BaseNode, setup_logging
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import (
    StateFieldError,
    ValidationError,
    LLMError,
)
from knowledge.utils.client.ai_clients import AIClients
from knowledge.prompts.import_prompt import *
from knowledge.utils.client.storage_clients import StorageClients


class ItemNameRecognitionNode(BaseNode):

    name = "item_name_recognition_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        主要职责：
        1. 负责利用LLM提取具体的商品型号（名）
        2. 嵌入商品具体型号（名）
        3. 存储到Milvus中（Mysql：模糊查询不会考虑语义）
        Args:
            state:

        Returns:

        """

        # 1. 参数校验
        file_title, chunks, item_name_chunk_k = self._validate_state(state)

        # 2. 构建上下文
        item_name_context = self._prepare_llm_context(chunks, item_name_chunk_k)

        # 3. 调用LLM模型获取商品名成
        item_name: str = self._recognition_item_name(file_title, item_name_context)

        # 4. 向量化
        dense_vector, sparse_vector = self._embedding_item_name(item_name)

        # 5. 入库
        self._insert_milvus(
            dense_vector,
            sparse_vector,
            file_title,
            item_name,
        )

        # 6. 回填（更新LLM提取到的item_name)
        self._fill_item_name(state, chunks, item_name)

        return state

    def _validate_state(self, state: ImportGraphState) -> Tuple[str, List, int]:
        """

        Args:
            state:

        Returns:

        """
        # 1. 获取文档标题(给商品具体型号名兜底）
        file_title = state.get("file_title")

        # 2.判断文档标题
        if not file_title:
            raise StateFieldError(
                node_name=self.name, field_name="file_title", expected_type=str
            )

        # 3. 获取chunks（供LLM作为上下文信息）
        chunks = state.get("chunks")

        # 4. 判断chunks
        if not chunks or not isinstance(chunks, list):
            raise StateFieldError(
                node_name=self.name, field_name="chunks", expected_type=list
            )

        # 5. 获取item_name_chunk_k(3) 和 item_name_chunk_size(2500)
        item_name_chunk_k = self.config.item_name_chunk_k

        if not item_name_chunk_k or item_name_chunk_k <= 0:
            raise ValidationError(message="商品名识别的辅助切片数量不合法")

        # 6. 返回
        return file_title, chunks, item_name_chunk_k

    def _prepare_llm_context(self, chunks: List[Dict], item_name_chunk_k: int) -> str:
        """
        准备商品名识别的上下文
        Args:
            chunks:该文档的所有切块
            item_name_chunk_k:准备使用的块数

        Returns:

        """

        final_context = []
        # 1. 遍历
        for index, chunk in enumerate(chunks[:item_name_chunk_k]):

            # 1.1 不是字典类型，直接过滤掉该块
            if not isinstance(chunk, dict):
                continue

            # 1.2 获取chunk的content
            content = chunk.get("content")

            splice_context = f"【切片】- {index}-{content}"

            final_context.append(splice_context)

        # 1.3 返回
        return "\n".join(final_context)

    def _recognition_item_name(self, file_title: str, item_name_context: str) -> str:

        # 1. 调用LLM客户端
        try:
            llm_client = AIClients.get_llm_client(response_format=False)
        except ConnectionError as e:
            self.logger.error(
                f"Open AI的客户端创建失败，LLM提取商品名失败，降级使用文件名{file_title}作为商品名：{str(e)}"
            )
            return file_title

        # 2. 调用LLM模型

        # 2.1 获取商品名识别的LLM系统提示词
        system_prompt = ITEM_NAME_SYSTEM_PROMPT

        # 2.2 获取商品名识别的LLM用户提示词
        user_prompt = ITEM_NAME_USER_PROMPT_TEMPLATE.format(
            file_title=file_title, context=item_name_context
        )

        # 3. 调用，返回的是AIMessage对象
        try:
            llm_response = llm_client.invoke(
                [
                    SystemMessage(system_prompt),
                    HumanMessage(user_prompt),
                ]
            )
            llm_result = llm_response.content.strip()
            if not llm_result or llm_result == "UNKNOWN":
                return file_title

            self.logger.info(f"LLM为文档：{file_title} 提取的商品名称：{llm_result}")
            return llm_result
        except Exception as e:
            self.logger.error(
                f"LLM提取商品名失败，降级使用文件名{file_title}作为商品名：{str(e)}"
            )
            return file_title

    def _embedding_item_name(
        self, item_name: str
    ) -> Tuple[Optional[List], Optional[Dict[str, Any]]]:
        """
        商品名嵌入
        Args:
            item_name:

        Returns:

        """
        # 1. 获取嵌入模型
        try:
            bge_client: BGEM3EmbeddingFunction = AIClients.get_bge_client()
        except ConnectionError as e:
            self.logger.error(f"BGE_M3嵌入模型客户端创建失败：{str(e)}")
            return None, None

        # 2. 计算稠密和稀疏向量
        try:
            vector = bge_client.encode_documents(documents=[item_name])

            # 3. 解析稠密和稀疏向量
            # 3.1 获取稠密向量
            dense_vector = vector.get("dense")[0].tolist()

            # 3.2 获取稀疏向量矩阵
            sparse_vector = vector.get("sparse")
            # 3.3 获取行索引
            start_index = sparse_vector.indptr[0]
            end_index = sparse_vector.indptr[1]
            # 3.4 获取token_id
            token_id = sparse_vector.indices[start_index:end_index].tolist()
            # 3.5 获取weight
            weight = sparse_vector.data[start_index:end_index].tolist()
            # 3.6 构建字典{"token_id":"weight"}
            sparse_vector = dict(zip(token_id, weight))
            self.logger.info(f"计算出来的稠密向量的维度：{len(dense_vector)}")
            return dense_vector, sparse_vector
        except Exception as e:
            self.logger.error(f"BGE_M3嵌入模型计算{item_name}向量失败:{str(e)}")
            return None, None

    def _insert_milvus(
        self,
        dense_vector: List,
        sparse_vector: Dict[str, Any],
        file_title: str,
        item_name: str,
    ):
        """

        Args:
            dense_vector:
            sparse_vector:
            file_title:
            item_name:

        Returns:

        """
        # 1. 判断稀疏和稠密向量是否都存在
        if not dense_vector or not sparse_vector:
            return

        # 2. 获取Milvus客户端
        try:
            milvus_client: MilvusClient = StorageClients.get_milvus()
        except ConnectionError as e:
            self.logger.error(f"Milvus客户端创建失败，原因{str(e)}")
            return

        # 3. 获取集合名称
        item_name_collection_name = self.config.item_name_collection

        # 4. 创建Milvus集合（幂等性校验）
        try:
            if not milvus_client.has_collection(item_name_collection_name):
                self._create_collection(item_name_collection_name, milvus_client)

            # 5. 构建数据行
            item_name_collection_row = {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector,
            }

            # 6. 插入数据
            insert_result = milvus_client.insert(
                collection_name=item_name_collection_name,
                data=[item_name_collection_row],
            )
            self.logger.info(
                f"插入的结果：{insert_result}, 主键值：{insert_result.get('ids')}"
            )
        except Exception as e:
            self.logger.error(f"商品名{item_name}插入失败，{str(e)}")

    def _create_collection(
        self, item_name_collection_name: str, milvus_client: MilvusClient
    ):
        """
        创建商品名的集合
        Args:
            item_name_collection_name:
            milvus_client:

        Returns:

        """
        # 1. 创建约束
        schema = milvus_client.create_schema()
        # 1.1 创建主键字段约束
        schema.add_field(
            field_name="pk",
            datatype=DataType.VARCHAR,
            auto_id=True,
            is_primary=True,
            max_length=10,
        )
        # 1.2 创建标量字段约束
        schema.add_field(
            field_name="file_title", datatype=DataType.VARCHAR, max_length=65535
        )
        schema.add_field(
            field_name="item_name", datatype=DataType.VARCHAR, max_length=65535
        )

        # 1.3 创建向量字段约束
        # 1.3.1 创建稠密向量字段约束
        schema.add_field(
            field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024
        )
        # 1.3.2 创建稀疏向量字段约束
        schema.add_field(
            field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR
        )

        # 2. 创建索引
        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",  # BM25
        )

        # 3. 创建集合
        collection = milvus_client.create_collection(
            collection_name=item_name_collection_name,
            schema=schema,
            index_params=index_params,
        )

        self.logger.info(f"创建{item_name_collection_name}集合成功")

    def _fill_item_name(
        self, state: ImportGraphState, chunks: List[Dict], item_name: str
    ):
        """
        回填给chunk，方便下游模型使用
        回填给state，方便其他节点使用
        Args:
            state:
            item_name:

        Returns:

        """
        # 1. 更新chunks中的item_name
        for chunk in chunks:
            chunk["item_name"] = item_name

        # 2. 更新state中的item_name
        state["item_name"] = item_name


import json

if __name__ == "__main__":
    import json

    setup_logging()

    # 1. 读取chunk.json
    temp_dir = Path(
        r"G:\AI\Python\Langchain\PythonProject\shoppingkeeper_brain\knowledge\processor\import_processor"
    )

    chunk_json_path = temp_dir / "chunks.json"
    output_path = temp_dir / "chunks_item_name.json"

    with open(chunk_json_path, "r", encoding="utf-8") as f:
        chunk_content = json.load(f)

    # 2. 构建state
    state = {"file_title": "万用表的使用", "chunks": chunk_content}

    # 3. 实例化节点
    node = ItemNameRecognitionNode()

    # 4. 调用process
    result = node.process(state)

    # 5. 输出结果
    print(f"商品名: {result.get('item_name')}")
    print(f"chunks数量: {len(result.get('chunks', []))}")
    print(f"首个chunk是否含item_name: {'item_name' in result['chunks'][0]}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"item_name:{result.get('item_name')}生成完成，结果已保存至:\n{output_path}")
