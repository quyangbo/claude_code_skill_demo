import os

import uvicorn
from fastapi import FastAPI, UploadFile, File, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from knowledge.core.deps import get_upload_file_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import UploadResponse, TaskStatusResponse
from knowledge.service.upload_service import UploadService
from knowledge.utils.task_util import get_task_info


def _create_app():

    # 1. 实例化
    app = FastAPI(description="掌柜智库导入的应用", version="0.0.1")

    # 2. 跨域配置
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 3. 挂载静态文件（import.html）
    page_dir = get_front_page_dir()

    if page_dir and os.path.exists(page_dir):
        app.mount("/front", StaticFiles(directory=page_dir))


    # 3. 注册路由
    register_router(app)

    # 4. 返回fastapi实例
    return app


def register_router(app: FastAPI):

    @app.get("/")
    def hello_world():
        return "Hello World!"

    # 1. 上传请求
    @app.post("/upload", response_model=UploadResponse)
    def upload_endpoint(file: UploadFile,
                        background_tasks: BackgroundTasks,
                        upload_service: UploadService=Depends(get_upload_file_service)):
        # 1. 将上传的文件写入到本地临时目录和Minio中
        task_id, import_file_path, file_dir = upload_service.process_upload_file(file)

        # 2. 运行整个导入的图谱
        background_tasks.add_task(upload_service.run_import_graph, task_id, import_file_path, file_dir)

        # 3. 返回上传后的响应
        return UploadResponse(message=f"{file.filename}上传成功",task_id =task_id)

        # 4. 查询上传任务状态的请求

    # 2. 查询上传任务状态的请求
    @app.get("/status/{task_id}")
    def get_task_status_endpoint(task_id: str):

        task_info = get_task_info(task_id)
        return TaskStatusResponse(**task_info)


if __name__ == "__main__":
    uvicorn.run(_create_app(), host="0.0.0.0", port=8000, log_level="info")