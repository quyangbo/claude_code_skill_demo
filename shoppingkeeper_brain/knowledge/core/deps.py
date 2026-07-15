from functools import cache, lru_cache

from knowledge.service.query_service import QueryService
from knowledge.service.upload_service import UploadService



@cache # 缓存注解（将实例对象缓存一份）
# @lru_cache
def get_upload_file_service():
    return UploadService()

@cache
def get_query_service():
    return QueryService()
