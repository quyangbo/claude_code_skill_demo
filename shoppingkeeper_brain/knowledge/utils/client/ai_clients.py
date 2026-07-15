import json
import threading
from typing import Optional

from langchain_openai import ChatOpenAI
from openai import OpenAI
from dotenv import load_dotenv
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from FlagEmbedding import FlagReranker
from knowledge.utils.client.base import BaseClientManager, logger

load_dotenv()


class AIClients(BaseClientManager):
    """AI 模型类客户端：OpenAI(VLM)"""

    _openai_client: Optional[OpenAI] = None
    _openai_lock = threading.Lock()

    _openai_llm_json_client: Optional[ChatOpenAI] = None
    _openai_llm_json_lock = threading.Lock()

    _openai_llm_text_client: Optional[ChatOpenAI] = None
    _openai_llm_text_lock = threading.Lock()

    _openai_bge_client: Optional[BGEM3EmbeddingFunction] = None
    _openai_bge_lock = threading.Lock()

    _openai_bge_rerank_client: Optional[FlagReranker] = None
    _openai_bge_rerank_lock = threading.Lock()

    # ── OpenAI / VLM ──

    @classmethod
    def get_openai_client(cls) -> OpenAI:
        return cls._get_or_create(
            "_openai_client", cls._openai_lock, cls._create_vlm_client
        )

    @classmethod
    def _create_vlm_client(cls) -> OpenAI:
        try:
            api_key = cls._require_env("OPENAI_API_KEY")
            base_url = cls._require_env("OPENAI_API_BASE")

            client = OpenAI(api_key=api_key, base_url=base_url)
            logger.info(f"OpenAI 客户端初始化成功 (base_url={base_url})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"OpenAI 客户端创建失败: {e}")
            raise ConnectionError(f"OpenAI 连接失败: {e}") from e

    # ── OpenAI / LLM ──

    @classmethod
    def _create_llm_client(cls, response_format: bool = True) -> ChatOpenAI:
        try:
            api_key = cls._require_env("OPENAI_API_KEY")
            base_url = cls._require_env("OPENAI_API_BASE")
            model_name = cls._require_env("LLM_DEFAULT_MODEL")

            model_kwargs = {}
            if response_format:
                model_kwargs["response_format"] = {"type": "json_object"}

            llm_client = ChatOpenAI(
                model_name=model_name,
                temperature=0,
                openai_api_key=api_key,
                openai_api_base=base_url,
                model_kwargs=model_kwargs,
            )
            logger.info(f"OpenAI 客户端初始化成功 (base_url={base_url})")
            return llm_client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"OpenAI 客户端创建失败: {e}")
            raise ConnectionError(f"OpenAI 连接失败: {e}") from e

    # ── OpenAI / LLM ──

    @classmethod
    def get_llm_client(cls, response_format: bool = True) -> ChatOpenAI:
        if response_format:
            return cls._get_or_create(
                "_openai_llm_json_client",
                cls._openai_llm_json_lock,
                lambda: cls._create_llm_client(response_format),
            )
        else:
            return cls._get_or_create(
                "_openai_llm_text_client",
                cls._openai_llm_text_lock,
                lambda: cls._create_llm_client(response_format),
            )


        # ── OpenAI / BGE ──

    @classmethod
    def get_bge_client(cls):
        return cls._get_or_create(
            "_openai_bge_client",
            cls._openai_bge_lock,
            cls._create_bge_client,
        )

    @classmethod
    def _create_bge_client(cls):
        try:
            # 1. 获取环境变量
            model_name = cls._require_env("BGE_M3_PATH")
            device = cls._require_env("BGE_DEVICE")
            use_fp16 = cls._require_env("BGE_FP16")

            use_fp16 = use_fp16.lower() in ("true", "1")

            # 2. 创建
            bge_m3_ef = BGEM3EmbeddingFunction(
                model_name=model_name,  # Specify the model name
                device=device,  # Specify the device to use, e.g., 'cpu' or 'cuda:0'
                use_fp16=use_fp16,  # Specify whether to use fp16. Set to `False` if `device` is `cpu`.
            )
            return bge_m3_ef

        except EnvironmentError:
            raise
        except Exception as e:
            raise ConnectionError(f"BGEM3嵌入模型客户端创建失败: {e}") from e

        # ── OpenAI / BGE_RERANK ──

    @classmethod
    def get_bge_rerank_client(cls):
        return cls._get_or_create(
            "_openai_bge_rerank_client",
            cls._openai_bge_rerank_lock,
            cls._create_bge_rerank_client,
        )

    @classmethod
    def _create_bge_rerank_client(cls):
        try:
            # 1. 获取环境变量
            model_name = cls._require_env("BGE_RERANKER_LARGE")
            device = cls._require_env("BGE_RERANKER_DEVICE")
            use_fp16 = cls._require_env("BGE_RERANKER_FP16")

            use_fp16 = use_fp16.lower() in ("true", "1")

            # 2. 创建
            reranker = FlagReranker(
                model_name_or_path=model_name,
                device=device,
                use_fp16=use_fp16,
            )
            return reranker

        except EnvironmentError:
            raise
        except Exception as e:
            raise ConnectionError(f"BGEM3重排序模型客户端创建失败: {e}") from e

if __name__ == "__main__":
    # import os
    #
    # # 1. 模拟你的 .env 配置文件写入的环境变量
    # os.environ["BGE_FP16"] = "False"
    #
    # # 2. 模拟你原先的读取代码
    # raw_value = os.environ.get("BGE_FP16")
    # print(f"1. 原始读取值: '{raw_value}', 类型: {type(raw_value)}")
    #
    # # 3. 验证如果不做转换，直接送入条件判断或模型初始化会发生什么
    # if raw_value:
    #     print("❌ 验证结果：Python 认为关键字 'False' 是【真值 (True)】！")
    # else:
    #     print("这是假值")
    #
    # # 4. 专家级修复后的转换验证
    # fp16_str = raw_value.strip().lower()
    # correct_value = fp16_str in ("true", "1", "yes")
    # print(f"2. 经过安全转换后的值: {correct_value}, 类型: {type(correct_value)}")

    print(AIClients.get_bge_rerank_client())