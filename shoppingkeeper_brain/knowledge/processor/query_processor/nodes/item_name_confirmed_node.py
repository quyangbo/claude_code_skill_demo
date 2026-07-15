import json
import re
from typing import Dict, Any, List, Tuple
import logging
from json import JSONDecodeError
from langchain_core.messages import SystemMessage, HumanMessage

from knowledge.processor.query_processor.config import get_config
from knowledge.prompts.query_prompt import ITEM_NAME_USER_EXTRACT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from knowledge.utils.mongo_history_util import get_recent_messages

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState


class _ItemNameExtractor():
    def extract_item_name(self, original_query: str, history_context: str) -> Dict[str, Any]:
        """

        Args:
            original_query:
            history_context:

        Returns:

        """
        # 1. 定义LLM默认输出结果
        llm_result = {"item_names":[],"rewritten_query":original_query}

        # 2. 获取LLM客户端对象
        try:
            llm_client = AIClients.get_llm_client(response_format=True)
        except ConnectionError as e:
            logger.error(f"LLM客户端获取失败，原因{str(e)}")
            return llm_result

        # 3. 获取商品名提取的提示词
        # 3.1 获取系统提示词
        item_name_system_prompt = "您是一位商品名提取专家，请从用户的问题以及历史对话中提取相关的商品名以及改写原始查询"
        # 3.2 获取用户提示词
        item_name_user_prompt = ITEM_NAME_USER_EXTRACT_TEMPLATE.format(history_text=history_context.strip() if history_context else "暂无历史上下文",
                                                                       query=original_query)

        # 4. 调用LLM
        try:
            llm_response = llm_client.invoke([
                SystemMessage(content=item_name_system_prompt),
                HumanMessage(content=item_name_user_prompt)
            ])
        except Exception as e:
            logger.error(f"调用LLM失败，原因{str(e)}")
            return llm_result

        # 5. 获取LLM输出的内容
        llm_response_content = llm_response.content

        # 6. 判断LLM输出
        if not llm_response_content:
            return llm_result

        # 7. 清洗（判断输出内容的类型和空格）和解析（反序列化）
        parse_result: Dict[str, Any] = self._clean_and_parse(llm_response_content)

        # 8. 组装数据
        llm_result["item_names"] = parse_result.get("item_names")
        llm_result["rewritten_query"] = parse_result.get("rewritten_query") if parse_result.get("rewritten_query") else original_query

        # 9. 返回
        return llm_result

    def _clean_and_parse(self, llm_response_content:str) -> Dict[str, Any]:

        """

        Args:
            llm_response_content:

        Returns:

        """
        # 1. 取出json代码块围栏标记```{}```防止以后切换模型或者底层API升级后失效
        cleaned = re.sub(r"^```(?:json)?\s*", "", llm_response_content.strip())
        content = re.sub(r"\s*```$", "", cleaned)

        # 2. 反序列化为Dict
        try:
            llm_content_obj = json.loads(content)

            # 2.1 判断类型以及清洗
            raw_item_name = llm_content_obj.get("item_names")

            # 2.2 判断列表
            if not isinstance(raw_item_name, list):
                item_names = []
            else:
                item_names = [item_name.strip() for item_name in raw_item_name if isinstance(item_name,str) and item_name.strip()]

            # 2.3 获取重写查询
            raw_rewritten_query = llm_content_obj.get("rewritten_query")
            if not raw_rewritten_query:
                rewritten_query = ""
            else:
                rewritten_query = raw_rewritten_query.strip()

            # 2.4 返回
            return {
                "item_names": item_names,
                "rewritten_query": rewritten_query
            }

        except JSONDecodeError as e:
            logger.error(f"llm输出结果{llm_response_content}反序列化失败，原因{str(e)}")
            raise JSONDecodeError(
                msg=e.msg,
                doc=e.doc,
                pos=e.pos,
            )

class _ItemNameAligner():

    def __init__(self):
        self._config = get_config()
    def search_and_aligner(self, item_names: List[str]) -> Tuple[List[str], List[str]]:
        """
        检索向量数据库中的商品名并且对齐，最终返回确定商品名列表和待选商品名列表
        Args:
            item_names:

        Returns:

        """
        # 1. 混合检索向量数据库

        search_result:List[Dict[str,Any]] = self._search_vector(item_names)
        if not search_result:
            return [], []

        # 2. 根据混合向量检索到的结果做对齐
        confirmed, options = self._align(search_result)

        # 3. 返回确定的confirmed和options容器
        if len(confirmed) > 1:
            confirmed = self._item_name_score_filter(confirmed, search_result)

        return confirmed, options


    def _search_vector(self, item_names: List[str]) -> List[Dict[str,Any]]:

        """
        对LLM提取到的商品名进行混合检索
        Args:
            item_names:

        Returns:
        Dict[str,Any]：{"extracted_item_names":LLM提取到的商品名称， "matched_item_names":[{milvus检索到的一条内容},{}]}

        """

        final_search_result = []
        # 1. 获取milvus客户端
        try:
            milvus_client = StorageClients.get_milvus()
        except ConnectionError as e:
            logger.error(f"Milvus客户端获取失败，原因{str(e)}")
            return final_search_result
        # 获取BGE-M3嵌入模型
        try:
            bge_m3_client = AIClients.get_bge_client()
        except ConnectionError as e:
            logger.error(f"BGE-M3客户端获取失败，原因{str(e)}")
            return final_search_result

        # 2. 商品名列表向量化
        try:
            hybrid_vector_result = generate_bge_m3_hybrid_vectors(bge_m3_client, item_names)
        except Exception as e:
            logger.error(f"商品名列表{item_names}生成混合向量失败，原因{str(e)}")
            return final_search_result

        # 3. 混合向量检索
        # 3.1 构建dense和sparse的ANNSearchQuest实例对象
        # 3.2 构建WeightReranker对象
        # 3.3 milvus_client.hybrid_search()

        for index, item_name in enumerate(item_names):
            # 3.1 构建稠密以及混合向量的检索请求
            hybrid_requests = create_hybrid_search_requests(hybrid_vector_result["dense"][index],hybrid_vector_result["sparse"][index])

            # 3.2 执行混合检索
            hybrid_search_result = execute_hybrid_search_query(milvus_client=milvus_client,
                                                               collection_name=self._config.item_name_collection,
                                                               search_requests=hybrid_requests,
                                                               ranker_weights=(0.5,0.5),
                                                               norm_score=True,
                                                               limit=5,
                                                               output_fields=["item_name"]
                                                               )

            # 3.3 解析结果
            matches = [{"score":item_search_res["distance"],"item_name":item_search_res["entity"]["item_name"]} for item_search_res in (hybrid_search_result[0] if hybrid_search_result else [])]

            # 3.4 封装
            final_search_result.append({
                "extracted_item_names":item_name,
                "matches":matches
            })

        return final_search_result


    def _align(self,search_result: List[Dict[str,Any]]) -> Tuple[List[str], List[str]]:

        # 1. 定义两个容器
        confirmed = []
        options = []

        # 2. 遍历所有商品名从Milvus检索到的结果
        for item_sea_re in search_result:

            # 2.1 获取extracted_name
            llm_extracted_item_names = item_sea_re.get("extracted_item_names")

            # 2.2 获取matches（某个商品名下的搜索结果）
            item_name_matches = item_sea_re.get("matches")

            # 2.3 (可选), 对某一个商品名下的搜索结果根据分数进行降序排序
            item_name_matches_sorted = sorted(item_name_matches, key=lambda x: x["score"], reverse=True)

            # 2.4 收集分数值大于0.7的搜索结果（高置信度）
            high = [h for h in item_name_matches_sorted if h.get("score") > self._config.item_name_high_confidence]

            # 2.5 高置信度的有
            if high:
                # 判断高置信度的商品名是否和LLM提取的商品名完全一致，
                extract = next((h for h in high if h.get("item_name") == llm_extracted_item_names),None)

                if extract: # 该条件很难触发
                    picked = extract.get("item_name")
                    if picked not in confirmed:
                        confirmed.append(picked)
                elif len(high) == 1:
                    picked = high[0].get("item_name")
                    if picked not in confirmed:
                        confirmed.append(picked)
                else:
                    # 有多个分数值大于阈值的商品名
                    top_score = high[0].get("score")
                    if top_score - high[1]["score"] >= self._config.item_name_score_gap:
                        picked = high[0].get("item_name")
                        if picked not in confirmed:
                            confirmed.append(picked)
                    else:
                        for h in high[:self._config.item_name_max_options]:
                            picked = h.get("item_name")
                            if picked not in confirmed and picked not in options:
                                options.append(picked)
            # 不是高置信度，是中等置信度，或者不是
            else:
                mid = [m for m in item_name_matches_sorted if
                       m.get("score") > self._config.item_name_mid_confidence
                       and m.get("item_name") not in confirmed
                       and m.get("item_name") not in options]

                if mid:
                    for m in mid[:self._config.item_name_max_options]:
                        options.append(m.get("item_name"))

        return confirmed, options[:self._config.item_name_max_options]

    def _item_name_score_filter(self, confirmed: List[str], search_result:List[Dict[str,Any]]):
        # 1. 构建 商品名 → 最高分数 的映射
        item_name_score = {}
        for res in search_result:
            matches = res.get('matches', [])
            for m in matches:
                score = m.get('score', 0)
                item_name = m.get('item_name')
                if item_name in confirmed:
                    item_name_score[item_name] = max(item_name_score.get(item_name, 0), score)

        # 2. 防御性检查：如果没有收集到任何分数，直接返回原始 confirmed
        if not item_name_score:
            return confirmed

        # 3. 取出分数值最大的作为基准
        max_score = max(item_name_score.values())
        return [name for name, score in item_name_score.items() if
                max_score - score <= self._config.item_name_score_gap]


class ItemNameConfirmedNode(BaseNode):

    def __init__(self):
        super().__init__()
        self._extractor = _ItemNameExtractor()
        self._aligner = _ItemNameAligner()

    name = 'item_name_confirmed_node'

    def process(self, state: QueryGraphState):
        """
        1. 利用LLM提取商品名和改写查询
        Args:
            state:

        Returns:

        """

        # 1. 获取用户原始问题
        original_query = state.get("original_query")
        session_id = state.get("session_id")

        # 2. 从mongodb中获取历史对话
        history_context = get_recent_messages(session_id=session_id, limit=10) # 10条也就是5轮对话
        formatted_history = []
        for message in history_context:
            role = message.get("role","")
            text = message.get("text","")
            formatted_context = f"角色：{role}, 内容：{text}"
            formatted_history.append(formatted_context)

        formatted_history_str = " ".join(formatted_history)

        # 3. 利用LLM进行商品名提取和查询重写
        llm_result:Dict[str,Any] = self._extractor.extract_item_name(original_query, formatted_history_str)

        # 3.1 获取LLM结果
        item_names = llm_result.get("item_names")
        rewritten_query = llm_result.get("rewritten_query")

        # 4. 根据item_names做判断
        if item_names:
            confirmed,options = self._aligner.search_and_aligner(item_names)
        else:
            confirmed, options = [],[]

        # 5. 决策
        self._decide(confirmed, options, state, item_names, rewritten_query)

        # 6. 更新state的历史对话(从MongoDB中查询出来)
        state['history'] = history_context
        return state

    def _decide(self, confirmed:List[str], options:List[str], state:QueryGraphState, item_names:List[str], rewritten_query:str):

        """
        根据confirmed和options来判断是继续检索还是返回用户提示信息
        Args:
            confirmed:
            options:
            state:
            item_names:
            rewritten_query:

        Returns:

        """

        if confirmed:
            state["item_names"] = confirmed
            state["rewritten_query"] = rewritten_query
        elif options:
            state["answer"] = (
                f"我不确定您指的是哪款产品。"
                f"您是在询问以下产品吗：{'、'.join(options)}？"
            )
        else:
            state["answer"] = "抱歉，我无法识别您询问的具体产品名称，请提供更准确的产品名称或型号。"

if __name__ == '__main__':
    item_name_confirmed_node = ItemNameConfirmedNode()
    state = {
        # "original_query":"RS-12数字万用表和华为擎云 L420x测量电阻"
        "original_query":"RS-12数字万用表和RS-13数字万用表的操作区别是什么"
    }
    result = item_name_confirmed_node.process(state)

    print(result)
