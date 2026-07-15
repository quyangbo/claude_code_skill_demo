from typing import Any, Dict, List, Tuple

from langchain_openai import ChatOpenAI

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.prompts.query_prompt import ANSWER_PROMPT
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.task_util import set_task_result


class AnswerOutputNode(BaseNode):

    name = "answer_output_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        核心逻辑：
        从state中获取answer的value值，
        如果该值有，则表示返回前端让用户选择确认商品名称
        如果没有，则进行了三路检索，需要继续把检索结果提供给LLM生成最终答案
        Args:
            state:

        Returns:

        """

        # 1. 获取是否是流式
        is_stream = state.get("is_stream")

        # 2. 获取任务id
        task_id = state.get("task_id")

        # 3. 判断state中是否有answer
        if state.get("answer"):
            # 3.1 推送出去
            self._push_exist_answer(task_id, is_stream, state)
            is_streamed = False
        else:
            # 3.2 组装提示词，
            prompt = self._build_prompt(state)
            state["prompt"] = prompt

            # 3.3 调用LLM生成答案(流式调用和非流式)
            self._generate_answer(prompt, task_id, state)
            is_streamed = is_stream
        # 4. 保存历史对话
        self._save_history(state)
        # 5. 告诉前端SSE通道可以关闭
        if is_stream:
            # 2. 判断是SSE通道是否已经流过数据了（1.answer字段有值且流式开关为打开：未流过；2.answer字段无值且流式开关为打开：流过）
            if is_streamed:
                push_sse_event(
                    task_id=task_id,
                    event=SSEEvent.FINAL,
                    data={},
                )
            else:
                push_sse_event(
                    task_id=task_id,
                    event=SSEEvent.FINAL,
                    data={"answer": state.get("answer")},
                )

        return state


    def _push_exist_answer(self, task_id: str, is_stream: bool, state: QueryGraphState):

        # 1. 判断不是流式（普通队列）
        if not is_stream:
            set_task_result(task_id=task_id, key="answer", value=state.get("answer"))


    def _build_prompt(self, state: QueryGraphState) -> str:

        max_content_chars = self.config.max_context_chars
        # 1. 获取用户原始问题
        user_query = state.get("rewritten_query")

        # 2. 获取商品名列表
        item_names = state.get("item_names") or []

        # 3. 构建检索的上下文
        retrieved_context = state.get("reranked_docs") or []
        formatted_context, usage_chars = self._format_retrieval_context(
            retrieved_context, max_content_chars
        )

        # 4. 构建历史上下文
        chat_history_context = state.get("history") or []
        formatted_history = self._format_history_context(chat_history_context, usage_chars)

        # 5. 格式化提示词模板
        return ANSWER_PROMPT.format(
            context = formatted_context or "暂无检索到的上下文",
            history = formatted_history or "暂无历史上下文",
            item_names = ",".join(item_names),
            question = user_query,
        )

    def _format_retrieval_context(
        self, retrieved_context: List[Dict[str, Any]], max_content_chars: int
    ) -> Tuple[str, int]:
        """
        自己拼接一些元数据：让LLM学习，回答的更准确
        Args:
            retrieved_context:
            max_content_chars:

        Returns:

        """

        # 1. 遍历
        formatted_lines = []
        usage = 0
        for i, chunk in enumerate(retrieved_context):

            # 1.1 获取内容
            context = chunk.get("content") or ""

            # 1.2 判断
            if not chunk:
                continue

            # 1.3 获取元数据
            metadata_context = [f"[文档={i}]"]

            # 1.4 定义其他元数据
            for field, template in [
                ("chunk_id", "[chunk_id={}]"),
                ("title", "[title={}]"),
                ("source", "[source={}]"),
                ("url", "[url={}]"),
            ]:

                # a.获取元数据
                field_metadata = str(chunk.get(field, "")).strip()

                # b.格式化模版中的占位符
                if field_metadata:
                    metadata_context.append(template.format(field_metadata))

            # 1.5 获取得分
            doc_score = chunk.get("score")

            # 1.6 判断得分
            if doc_score is not None:
                metadata_context.append(f"[score={float(doc_score):.6f}]")

            # 1.7 构建完整行的数据（元数据+获取的内容）
            formatted_line = " ".join(metadata_context) + "\n" + context

            # 1.8 计算行与行之间的字符数
            sep_char = 2 if formatted_lines else 0

            line_length = sep_char + len(formatted_line)

            # 1.9 计算总长度
            if usage + line_length > max_content_chars:
                break
            else:
                formatted_lines.append(formatted_line)
                usage += line_length

        return "\n\n".join(formatted_lines), max_content_chars - usage

    def _generate_answer(self, prompt: str, task_id: str, state: QueryGraphState):

        # 1. 获取LLM客户端
        try:
            llm_client = AIClients.get_llm_client(response_format=False)
        except ConnectionError as e:
            self.logger.error(f"获取LLM客户端失败，原因{str(e)}")
            state["answer"] =  "LLM暂无回答任何内容"

        # 2. 判断是否是流式
        if state.get("is_stream"):
            # 2.1 流式调用
            # 获取LLM调用结果
            state["answer"] = self._stream_llm(task_id, prompt, llm_client)
            # 写入SSE队列
        else:
            # 2.2 非流式调用
            state["answer"] = self._invoke_llm(prompt, llm_client)
            # 写到任务结果队列中（非流式调用）
            set_task_result(task_id=task_id, key="answer", value=state["answer"])


    def _invoke_llm(self, prompt: str, llm_client: ChatOpenAI) -> str:

        try:
            # 1. 同步调用
            llm_response = llm_client.invoke(prompt)

            # 2. 获取内容
            llm_content = getattr(llm_response, "content","") or ""

            # 3. 判断
            if not llm_content:
                return "LLM暂无回答任何内容"

            return llm_content
        except Exception as e:
            return "LLM暂无回答任何内容"

    def _stream_llm(self, task_id: str, prompt: str, llm_client: ChatOpenAI) -> str:

        accelerate_token = "" # 获取全量数据

        # 1. 流式调用
        try:
            for token in llm_client.stream(prompt):

                # 1. 获取token内容
                token_content = getattr(token, "content","") or ""

                if token_content:
                    push_sse_event(task_id=task_id, event=SSEEvent.DELTA, data={"delta": token_content})
                    accelerate_token += token_content
        except Exception as e:
            return "LLM暂无回答任何内容 "

        return accelerate_token

    def _save_history(self, state: QueryGraphState):

        # 1. 获取session_id
        session_id = state.get("session_id")

        # 2. 获取用户原始问题
        origin_query = state.get("original_query")

        # 3. 获取改写后的问题
        rewritten_query = state.get("rewritten_query")

        # 4. 获取商品列表
        item_names = state.get("item_names") or []

        try:
            if state.get("answer"):
                # 5.1 保存用户角色的消息
                save_chat_message(
                    session_id=session_id,
                    role="user",
                    text=origin_query,
                    rewritten_query=rewritten_query,
                    item_names=item_names,
                )

                # 5.2 保存AI角色的消息
                save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=state.get("answer"),
                    rewritten_query=rewritten_query,
                    item_names=item_names,
                )
        except Exception as e:
            self.logger.error(f"保存历史对话到Mongodb失败，原因{str(e)}")

    def _format_history_context(self, chat_history_context: List[Dict[str, Any]], usage_chars: int) -> str:

        formatted_lines = []
        used_chars = 0
        # 1. 遍历格式化后的文档
        role_map = {"user": "用户", "assistant": "助手"}
        for msg in chat_history_context:

            # 1.1 获取消息角色
            role = msg.get('role', '')

            # 1.2 获取消息内容
            text = msg.get('text', '')

            # 1.3 获取格式化后的行
            if not text or role not in role_map:
                continue

            formatted_line = f"{role_map[role]}: {text}"

            # 1.4 计算分割符长度
            seperator_usage = 1 if formatted_lines else 0

            # 1.5 计算总长度
            total_usage = seperator_usage + len(formatted_line)

            if used_chars + total_usage > usage_chars:
                break

            formatted_lines.append(formatted_line)
            used_chars += total_usage

        return "\n".join(formatted_lines)


