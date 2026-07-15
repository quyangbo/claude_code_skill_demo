import threading
from typing import Optional
from typing import TypeVar, Optional
import logging

from pymongo import MongoClient
from pymongo.synchronous.database import Database

logger = logging.getLogger(__name__)


from minio import Minio
from pymilvus import MilvusClient
from dotenv import load_dotenv
from knowledge.utils.client.base import BaseClientManager

load_dotenv()


class StorageClients(BaseClientManager):
    """存储类客户端：MinIO、Milvus"""

    _minio_client: Optional[Minio] = None
    _minio_lock = threading.Lock()

    _milvus_client: Optional[MilvusClient] = None
    _milvus_lock = threading.Lock()

    _mongo_db: Optional[Database] = None
    _mongo_lock = threading.Lock()

    # ── MinIO ──

    @classmethod
    def get_minio(cls) -> Minio:
        return cls._get_or_create("_minio_client", cls._minio_lock, cls._create_minio)

    @classmethod
    def _create_minio(cls) -> Minio:
        try:
            endpoint = cls._require_env("MINIO_ENDPOINT")
            access_key = cls._require_env("MINIO_ACCESS_KEY")
            secret_key = cls._require_env("MINIO_SECRET_KEY")
            bucket_name = cls._require_env("MINIO_BUCKET_NAME")

            client = Minio(
                endpoint, access_key=access_key, secret_key=secret_key, secure=False
            )

            if not client.bucket_exists(bucket_name):
                client.make_bucket(bucket_name)
                logger.info(f"MinIO bucket '{bucket_name}' 已自动创建")
            else:
                logger.info(f"MinIO bucket '{bucket_name}' 已存在")

            logger.info(f"MinIO 客户端初始化成功 (endpoint={endpoint})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"MinIO 客户端创建失败: {e}")
            raise ConnectionError(f"MinIO 连接失败: {e}") from e

    # ── Milvus ──

    @classmethod
    def get_milvus(cls):
        return cls._get_or_create(
            "_milvus_client", cls._milvus_lock, cls._create_milvus
        )

    @classmethod
    def _create_milvus(cls):
        try:

            # 1. 强制重载环境变量（核心修复点：添加 override=True）
            from dotenv import load_dotenv

            load_dotenv(override=True)

            milvus_url = cls._require_env("MILVUS_URL")

            # 2. 打印运行时真实值（必须看到 192.168.10.66 才能继续往下走）
            import logging

            logger.warning(
                f"====== [DEBUG] 准备连接 Milvus, 目标 URL: {milvus_url} ======"
            )

            # 如果打印出来的还是 localhost，立即去检查你的 .env 文件内容！
            # 确保你的 .env 里面写的是：MILVUS_URL="http://192.168.10.66:19530"
            milvus_client = MilvusClient(uri=milvus_url)
            return milvus_client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Milvus 客户端创建失败: {e}")
            raise ConnectionError(f"Milvus 连接失败: {e}") from e

        # ── MongoDB ──

    @classmethod
    def get_mongo_db(cls) -> Database:
        return cls._get_or_create("_mongo_db", cls._mongo_lock, cls._create_mongo_db)

    @classmethod
    def _create_mongo_db(cls) -> Database:
        try:
            mongo_url = cls._require_env("MONGO_URL")
            db_name = cls._require_env("MONGO_DB_NAME")

            # 1. 实例化客户端
            client = MongoClient(mongo_url)

            # 2. 根据客户端获取数据库对象
            db = client[db_name]

            logger.info(f"MongoDB 客户端初始化成功 (db={db_name})")

            # 3. 返回数据库对象
            return db
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"MongoDB 客户端创建失败: {e}")
            raise ConnectionError(f"MongoDB 连接失败: {e}") from e


if __name__ == "__main__":
    storage_clients = StorageClients.get_milvus()

    # milvus_client = MilvusClient(url="192.168.10.66:19530")
    print(storage_clients)
