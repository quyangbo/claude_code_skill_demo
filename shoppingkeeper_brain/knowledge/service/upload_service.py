import logging
import os
import shutil
import time
import uuid
from datetime import datetime

from Crypto.SelfTest.Cipher.test_CFB import file_name
from fastapi import UploadFile
from minio import Minio

from knowledge.core.paths import LOCAL_BASE_DIR
from knowledge.processor.import_processor.exceptions import FileProcessingError
from knowledge.processor.import_processor.main_graph import import_app
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.task_util import update_task_status, TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, \
    TASK_STATUS_FAILED, add_running_task, add_done_task, add_node_duration

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UploadService:
    """
    处理文件上传相关的逻辑
    """
    def get_base_dir(self):
        return os.path.join(LOCAL_BASE_DIR, datetime.now().strftime('%Y%m%d'))

    def run_import_graph(self, task_id:str, import_file_path:str, file_dir:str):

        # 1. 更新任务状态为processing
        update_task_status(task_id, TASK_STATUS_PROCESSING)

        # 2. 定义运行graph流程的状态
        graph_state = {
            "task_id": task_id,
            "import_file_path": import_file_path,
            "file_dir": file_dir,
        }

        # 2. 迭代整个graph图状态
        try:
            for event in import_app.stream(graph_state):
                for node_name, state in event.items():
                    logger.info(f"当前正在执行的节点：{node_name}")

            update_task_status(task_id, TASK_STATUS_COMPLETED)
        except Exception as e:
            logger.error(f"[{task_id}]执行导入过程出现异常，原因{str(e)}")
            update_task_status(task_id, TASK_STATUS_FAILED)


    def process_upload_file(self, file: UploadFile):

        """
        处理文件的上传
        Args:
            file:

        Returns:

        """
        # 1. 生成任务id
        task_id = str(uuid.uuid4().hex[:8]) # 真正的随机
        add_running_task(task_id, "upload_file")
        start_time = time.time()

        # 2. 生成日期目录并且将该目录和临时目录拼接到一起
        base_file_dir = self.get_base_dir()

        # 3. 构建文档完整归属目录
        file_dir = os.path.join(base_file_dir, task_id)

        # 4. 保存文件到临时目录
        import_file_path = self.save_upload_file_to_local(file, file_dir)

        # 5. 保存文件到Minio中
        self.save_upload_file_to_minio(import_file_path, file.filename)
        end_time = time.time()

        add_done_task(task_id, "upload_file")
        add_node_duration(task_id, "upload_file", end_time - start_time)

        # 6. 返回图谱的信息
        return task_id, import_file_path, file_dir

    def save_upload_file_to_local(self, file:UploadFile, file_dir:str):
        """

        Args:
            file:
            file_dir:

        Returns:

        """
        # 1，创建文件的归属目录
        os.makedirs(file_dir, exist_ok=True)

        # 2. 构建导入文件的路径
        import_file_path = os.path.join(file_dir, file.filename)

        # 3. 写入
        try:
            with open(import_file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)  # 适用不同操作系统和python版本
        except IOError as e:
            logger.error(f"{file.filename}写入临时目录失败，原因 {str(e)}")
            raise FileProcessingError(message=f"{file.filename}写入临时目录失败，原因 {str(e)}")

        # 4. 返回导入文件的路径
        return import_file_path

    def save_upload_file_to_minio(self, import_file_path:str, file_name:str):

        # 1. 获取Minio的客户端
        try:
            minio_client = StorageClients.get_minio()
        except ConnectionError as e:
            logger.error(f"MinIO客户端获取失败，原因{str(e)}")
            return

        # 2. 获取minio相关信息
        bucket_name = os.getenv("MINIO_BUCKET_NAME")
        object_name = f"origin_files/{datetime.now().strftime('%Y%m%d')}/{file_name}"

        # 3. 上传到minio中
        try:
            minio_client.fput_object(bucket_name, object_name, import_file_path)
        except Exception as e:
            logger.error(f"{file_name}文件上传失败，原因{str(e)}")
            raise FileProcessingError(message=f"MinIO 上传失败: {str(e)}")