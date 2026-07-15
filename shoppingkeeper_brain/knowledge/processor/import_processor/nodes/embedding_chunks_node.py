from pathlib import Path
from typing import Any, List, Dict

from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.exceptions import (
    StateFieldError,
    ValidationError, EmbeddingError,
)
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.utils.client.ai_clients import AIClients


class EmbeddingChunksNode(BaseNode):
    name = "embedding_chunks_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:

        # 1. 校验状态
        self.log_step(step_name="step1", message="校验chunks的数据结构")
        validated_chunks = self._validate_state(state)

        # 2. 获取模型
        self.log_step(step_name="step2", message="获取嵌入模型BGE-M3")
        try:
            embed_model = AIClients.get_bge_client()
        except ConnectionError as e:
            self.logger.error(f"BGE-M3嵌入模型创建失败，失败原因{str(e)}", node_name=self.name)
            raise EmbeddingError(message=f"BGE-M3嵌入模型创建失败，失败原因{str(e)}", node_name=self.name)

        # 3. 批量嵌入
        # 3.1 获取批量阈值
        batch_size = self.config.embedding_batch_size

        # 3.2 获取chunks的总数
        total = len(validated_chunks)

        # 3.3 获取当前这一批
        final_chunks = []
        for i in range(0, total, batch_size):
            batch = validated_chunks[i : i + batch_size]
            # 3.3.1 获取当前这一批最后一个元素编号
            batch_end = i + len(batch)
            self.logger.info(f"嵌入批次：[{i+1}-{batch_end}] / {total}")

            current_chunks = self._embed_chunks(batch, embed_model)
            final_chunks.extend(current_chunks)

        # 4. 更新state
        state["chunks"] = final_chunks

        # 5. 返回state
        return state


    def _validate_state(self, state: ImportGraphState) -> List[Dict[str, Any]]:

        # 1. 获取chunks
        chunks = state.get("chunks")

        # 2. 校验chunks类型
        if not chunks or not isinstance(chunks, list):
            raise StateFieldError(
                node_name=self.name, field_name="chunks", expected_type=list
            )

        # 3. 遍历检验每一个chunk数据类型
        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, dict):
                raise ValidationError(
                    message=f"[chunk_{index + 1}类型和期望类型不匹配，实际的类型{type(chunk).__name__}]",
                    node_name=self.name,
                )

        return chunks

    def _embed_chunks(self, batch: List[Dict[str, Any]], embed_model) -> List[Dict[str, Any]]:
        """
        批量嵌入chunks
        Args:
            batch:
            embed_model:

        Returns:

        """
        # 1. 获取要嵌入的内容
        embedding_documents = [f"{chunk.get('item_name','')}\n{chunk.get('content','')}" for chunk in batch]

        # 2. 嵌入chunks
        try:
            embed_vector = embed_model.encode_documents(embedding_documents)
        except EmbeddingError as e:
            raise EmbeddingError(message=f"嵌入失败，原因{str(e)}", node_name=self.name)

        if not embed_vector:
            raise EmbeddingError(message=f"嵌入结果不存在")

        # 3. 遍历这一批的每一个chunk
        sparse_csr = embed_vector.get("sparse")
        for i, chunk in enumerate(batch):
            chunk["dense_vector"] = embed_vector.get("dense")[i].tolist()
            chunk["sparse_vector"] = self._extract_sparse_vector(sparse_csr, i)

        return batch
    def _extract_sparse_vector(self, sparse_csr, i:int):
        """
        从稀疏矩阵中提取当前chunk的稀疏向量
        Args:
            sparse_csr:
            i:

        Returns:

        """
        # 1. 从行索引中提取当前chunk的开始和结束索引
        start_index = sparse_csr.indptr[i]
        end_index = sparse_csr.indptr[i + 1]

        # 2. 利用索引提取token_id
        token_id = sparse_csr.indices[start_index:end_index].tolist()

        # 3. 利用缩影提取weight
        weight = sparse_csr.data[start_index:end_index].tolist()

        return dict(zip(token_id, weight))

if __name__ == "__main__":
    import json

    setup_logging()

    base_dir = Path(
        r"G:\AI\Python\Langchain\PythonProject\shoppingkeeper_brain\knowledge\processor\import_processor"
    )
    input_path = base_dir / "chunks_item_name.json"
    output_path = base_dir / "chunks_vector.json"

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    node = EmbeddingChunksNode()
    result_state = node.process({"chunks": chunks_data.get("chunks")})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_state, f, ensure_ascii=False, indent=4)

    print(f"向量生成完成，结果已保存至:\n{output_path}")
