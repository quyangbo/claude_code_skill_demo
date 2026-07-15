from dataclasses import dataclass
from typing import Tuple, List, Dict, Any, Sequence, Optional

from pymilvus import MilvusClient, DataType

from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.exceptions import StateFieldError, ValidationError, MilvusError
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.utils.client.storage_clients import StorageClients


@dataclass
class _SCALAR_FIELD_SPC:
    field_name:str
    datatype:DataType
    max_length:Optional[int]=None

_SCALAR_FIELDS: Sequence[_SCALAR_FIELD_SPC] = (
    _SCALAR_FIELD_SPC(field_name="content", datatype=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name="title", datatype=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535),
)



class _MilvusSchemaBuilder():


    @staticmethod
    def build_schema(milvus_client: MilvusClient, dim:int):

        # 1. 创建schema
        schema = milvus_client.create_schema(enable_dynamic_field = True)

        # 2. 添加字段约束
        # 2.1 添加主键字段约束
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)

        # 2.2 添加向量字段约束
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 2.3 添加标量字段约束
        for field in _SCALAR_FIELDS:
            kwargs: Dict[str, Any] = {
                "field_name": field.field_name,
                "datatype": field.datatype,
            }

            if field.max_length:
                kwargs["max_length"] = field.max_length

            schema.add_field(**kwargs)

        return schema


class _MilvusIndexBuilder:

    @staticmethod
    def build_index_params(milvus_client: MilvusClient):
        index = milvus_client.prepare_index_params()

        # 稠密向量：AUTOINDEX
        index.add_index(field_name="dense_vector",
                        index_name="dense_vector_index",
                        index_type="AUTOINDEX",
                        metric_type="COSINE")

        # 稀疏向量：倒排索引
        index.add_index(field_name="sparse_vector",
                        index_name="sparse_vector_index",
                        index_type="SPARSE_INVERTED_INDEX",
                        metric_type="IP")

        return index


class _MilvusInsert:

    def __init__(self, milvus_client: MilvusClient, collection_name: str):
        self._milvus_client = milvus_client
        self._collection_name = collection_name

    def insert_rows(self, collection_name:str, data:List[Dict[str, Any]]):

        # 1. 插入
        inserted_result = self._milvus_client.insert(collection_name, data)

        # 2. 得到每一个chunk的ids
        chunk_ids = inserted_result.get('ids')

        # 3. 回填到chunk中
        for chunk_id, chunk in zip(chunk_ids,data):
            chunk["chunk_id"] = chunk_id







class ImportMilvusNode(BaseNode):
    """
    角色：充当门面（门面模式）
    """

    name = "import_milvus_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:

        # 1. 校验state
        validated_chunks, dim = self._validate_state(state)

        # 2. 获取Milvus客户端
        try:
            milvus_client = StorageClients.get_milvus()
        except ConnectionError as e:
            self.logger.error(f"Milvus客户端获取失败，原因{str(e)}")
            raise MilvusError(message=f"Milvus客户端获取失败，原因{str(e)}", node_name=self.name)

        # 3. 获取chunks集合名称
        chunks_collection = self.config.chunks_collection

        # 4. 创建集合
        milvus_collection = self._create_chunks_collection(chunks_collection, milvus_client, dim)

        # 5. 插入数据
        _inserter = _MilvusInsert(milvus_client, chunks_collection)
        _inserter.insert_rows(chunks_collection, validated_chunks)

        return state

    def _validate_state(self, state: ImportGraphState) -> Tuple[List[Dict[str, Any]], int]:

        # 1. 获取chunks
        chunks = state.get('chunks')

        # 2. 校验是否为空
        if not chunks:
            raise ValidationError("待入库的切块chunk不存在", self.name)

        # 3. 校验是否有混合向量
        validated_chunks = []
        for chunk in chunks:
            if chunk.get('dense_vector') and chunk.get('sparse_vector'):
                validated_chunks.append(chunk)
            else:
                self.logger.error("待入库的切块chunk的混合向量不存在")

        # 4. 判断有效集合
        if not validated_chunks:
            raise ValidationError("入库的chunk都无效", self.name)

        # 5. 获取向量维度
        dim = len(validated_chunks[0].get('dense_vector'))
        self.logger.info(f"有效chunks：{len(validated_chunks)},dense向量维度：{dim}")

        return validated_chunks, dim

    def _create_chunks_collection(self, chunks_collection: str, milvus_client: MilvusClient, dim:int):

        # 1. 判断集合
        if milvus_client.has_collection(chunks_collection):
            self.logger.info(f"{chunks_collection}已经存在，跳过创建")
            return

        # 2. 创建schema
        schema = _MilvusSchemaBuilder.build_schema(milvus_client, dim)

        # 3. 创建索引
        index_params = _MilvusIndexBuilder.build_index_params(milvus_client)

        # 4. 创建集合
        milvus_collection = milvus_client.create_collection(collection_name=chunks_collection, schema=schema, index_params=index_params)

        return milvus_collection



def _cli_main() -> None:
    import json
    from pathlib import Path
    setup_logging()

    temp_dir = Path(
        r"G:\AI\Python\Langchain\PythonProject\shoppingkeeper_brain\knowledge\processor\import_processor"
        )
    input_path = temp_dir / "chunks_vector.json"
    output_path = temp_dir / "chunks_vector_ids.json"

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        content = json.load(f)

    state: ImportGraphState = {"chunks": content.get('chunks')}

    node = ImportMilvusNode()
    result_state = node.process(state)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_state, f, ensure_ascii=False, indent=4)

    print(f"结果已保存至: {output_path}")


if __name__ == "__main__":
    _cli_main()

