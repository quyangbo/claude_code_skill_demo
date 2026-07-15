import os
# 如果还是不行，在本地测试时甚至可以直接清空 HTTP_PROXY 环境变量
# os.environ["HTTP_PROXY"] = ""
# os.environ["HTTPS_PROXY"] = ""
import asyncio
import json
from json import JSONDecodeError
from typing import List, Dict, Any, Union

from agents.mcp import MCPServerStreamableHttp

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.exceptions import StateFieldError
from knowledge.processor.query_processor.state import QueryGraphState


class WebMCPSearchNode(BaseNode):

    name = "web_mcp_search_node"

    def process(self, state: QueryGraphState) -> Union[QueryGraphState, Dict[str, Any]]:

        # 1. 参数校验
        rewritten_query = self._validate_state(state)

        # 2. 定义并且执行mcp的调用
        # 调用方调用一个异步方法，只有两种方式：1. 放到一个异步环境中(调用方是同步时使用)；2. 调用对象前面加await关键词
        # web_search_result = asyncio.run(self._execute_mcp_server(rewritten_query))
        web_search_result = asyncio.run(self._execute_mcp_server(rewritten_query))

        # 3. 判断
        if not web_search_result:
            return state

        # 4. 封装
        state["web_search_docs"] = web_search_result

        return {"web_search_docs": web_search_result}

    def _validate_state(self, state: QueryGraphState) -> str:

        # 1. 用户的问题（LLM重写后的）
        rewritten_query = state.get("rewritten_query")

        # 2. 校验
        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(
                node_name=self.name, field_name="rewritten_query", expected_type=str
            )

        return rewritten_query

    async def _execute_mcp_server(self, rewritten_query: str) -> List[Dict[str, Any]]:
        """
        一个MCP服务下可能有多个MCP工具（其实就是函数）
        Args:
            rewritten_query:

        Returns:

        """
        # 1.定义MCP客户端（StreamableHTTP方式）
        async with MCPServerStreamableHttp(
            name="联网搜索",
            params={
                "url": self.config.mcp_dashscope_base_url,
                "headers": {"Authorization": f"Bearer {self.config.bailian_api_key}"},
                "timeout": 60,
            },
            cache_tools_list=True, # 缓存MCP的工具列表
            max_retry_attempts=3,
        ) as mcp_client:
                # 2. 调用工具
                web_search_result = await mcp_client.call_tool(tool_name="bailian_web_search", arguments={"query":rewritten_query,"count":3})

                # 3. 解析数据
                # 3.1 获取文本块对象
                text_content = web_search_result.content[0]
                if not text_content:
                    return []

                # 3.2 获取文本块对象的内容
                text_content_text = text_content.text
                if not text_content_text:
                    return []

                # 3.3 反序列化
                try:
                    text_content_obj = json.loads(text_content_text)

                    # 3.4 获取真正的网页内容
                    pages = text_content_obj.get("pages",[])
                    if not pages:
                        return []

                    # 3.5 遍历
                    web_search_results = []
                    for page in pages:
                        web_search_results.append({
                            "snippet": page.get("snippet","").strip(),
                            "title": page.get("title","").strip(),
                            "url": page.get("url","").strip(),
                        })

                    return web_search_results
                except JSONDecodeError as e:
                    self.logger.error(f"WebSearch检索失败，失败原因：{e.msg}, 失败的内容：{e.doc}, 失败位置：{e.pos}")
                    return []


if __name__ == '__main__':

    web_search_node = WebMCPSearchNode()

    mock_state = {
        "rewritten_query": "今天天气怎么样？",
        "item_names": ["RS-12 数字万用表"],
    }

    result = web_search_node.process(mock_state)
    print(result)

