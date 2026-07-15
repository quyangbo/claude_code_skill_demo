import math
from typing import Any, Dict, List
from FlagEmbedding import FlagReranker
from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients


class RerankerNode(BaseNode):

    name = "reranker_node"

    @staticmethod
    def _sigmoid(score:float) -> float:
        return 1 / (1 + math.exp(-score))

    def process(self, state: QueryGraphState) -> QueryGraphState:

        # 1. 获取用户问题
        user_query = state.get("rewritten_query") or state.get("original_query")

        # 2. 获取两路检索结果（rrf和网络检索这两路的）
        reranker_inputs:List[Dict[str,Any]] = self._collect_reranker_input(state)

        # 3. 利用Reranker模型进行精排
        refined_result: List[Dict[str,Any]] = self._refine_rank(user_query, reranker_inputs)

        # 4. 生成动态top_k的方法
        reranked_doc = self._cliff_cutoff(refined_result, self.config.rerank_min_top_k, self.config.rerank_max_top_k)

        state["reranked_docs"] = reranked_doc
        return state

    def _collect_reranker_input(self, state: QueryGraphState) -> List[Dict[str,Any]]:

        # 1. 获取本地检索结果
        rrf_result = state.get("rrf_chunks") or []

        final_docs = []
        for chunk in rrf_result:
            # 1.1 判断chunk
            if not chunk or not isinstance(chunk, Dict):
                continue

            # 1.2 获取chunk中的content
            content = chunk.get("content","")
            if not content:
                continue

            # 1.3 获取chunk中的title
            title = chunk.get("title","")
            if not title:
                continue

            # 1.4 获取chunk中的chunk_id(一定有）
            chunk_id = chunk.get("chunk_id")

            # 1.5 格式化文档（本地）
            formatted_local_doc = self._format_document(content=content, title=title, chunk_id=chunk_id, source="local")

            final_docs.append(formatted_local_doc)

        # 2. 获取网络检索结果
        web_search_result = state.get("web_search_docs") or []

        for doc in web_search_result:

            # 2.1 判断doc
            if not doc or not isinstance(doc, Dict):
                continue

            # 2.2 获取content
            content = doc.get("snippet","")

            # 2.3 获取title
            title = doc.get("title","")

            # 2.4 获取url
            url = doc.get("url","")

            # 2.5 格式化文档
            formatted_web_doc = self._format_document(content=content, title=title, url=url, source="web")

            final_docs.append(formatted_web_doc)

        self.logger.info(f"获取Reranker阶段需要的搜索结果个数：{len(final_docs)}")
        return final_docs


    def _format_document(self, content: str, title: str = "", chunk_id: str = "", source: str = "", url: str = "") -> Dict[str,Any]:


        return {
            "content": content,
            "title": title,
            "chunk_id": chunk_id,
            "source": source,
            "url": url,
        }

    def _refine_rank(self, user_query: str, reranker_inputs: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
        """

        Args:
            user_query:
            reranker_inputs:

        Returns:
            输入字典中多添加一个key：score
        """
        # 1. 获取重排序模型
        try:
            reranker_client: FlagReranker = AIClients.get_bge_rerank_client()
        except ConnectionError as e:
            self.logger.error(f"获取BGE_M3重排序模型客户端失败，原因{str(e)}")
            return [{**d, "score":None} for d in reranker_inputs]

        # 2. 构建Q->D的pair对
        query_doc_pairs = [(user_query, d.get("content")) for d in reranker_inputs]

        # 3. 计算
        try:
            rerank_scores = reranker_client.compute_score(query_doc_pairs)

            # 4. 组合结果
            doc_score = [{**d, "score":self._sigmoid(float(s))} for d,s in zip(reranker_inputs, rerank_scores)]

            # 5. 排序
            sorted_doc_score = sorted(doc_score, key=lambda d: d["score"], reverse=True)

            return sorted_doc_score

        except Exception as e:
            self.logger.error(f"BGE_M3重排序模型计算失败，原因{str(e)}")
            return [{**d, "score":None} for d in reranker_inputs]

    def _cliff_cutoff(self, refined_result:List[Dict[str,Any]], rerank_min_top_k: int, rerank_max_top_k: int) -> List[Dict[str,Any]]:

        # 1. 定义两个索引
        upper_bound = min(rerank_max_top_k, len(refined_result))
        lower_bound = min(rerank_min_top_k, upper_bound)

        # 2. 遍历
        cut_off = upper_bound
        max_gap = 0
        for i in range(0, upper_bound-1):
            # 2.1 当前文档的分数
            current_doc_score = refined_result[i].get("score")

            # 2.2 下一个文档的分数
            next_doc_score = refined_result[i+1].get("score")

            # 2.3 判断
            if not current_doc_score or not next_doc_score:
                continue

            # 2.4 获得相邻两文档的分数差
            abs_gap = current_doc_score - next_doc_score

            # 2.5 判断是否需要截取
            if abs_gap > 0.15 and abs_gap > max_gap:
                max_gap = abs_gap
                cut_off = i + 1
                self.logger.info(f"列表索引[{cut_off}]位置处发生了断崖")


        return refined_result[:cut_off]






if __name__ == "__main__":
    print("=" * 60)
    print("开始测试: 重排序节点 (RerankNode)")
    print("=" * 60)

    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {"chunk_id": "local_1", "title": "主板维修手册",
             "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
            {"chunk_id": "local_2", "title": "闲聊",
             "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
        ],
        "web_search_docs": [
            {"url": "https://example.com/repair", "title": "短路查修指南",
             "snippet": "主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。"},
            {"url": "https://example.com/news", "title": "科技新闻",
             "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
        ],
    }

    print("【输入状态】:")
    print(f"  查询: {mock_state['rewritten_query']}")
    print(f"  本地文档: {len(mock_state['rrf_chunks'])} 篇")
    print(f"  网络文档: {len(mock_state['web_search_docs'])} 篇")
    print("-" * 60)

    node = RerankerNode()
    result = node.process(mock_state)
    print(result)