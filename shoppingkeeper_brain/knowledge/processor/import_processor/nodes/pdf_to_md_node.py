# 1. 内置包
import json
import subprocess
import time
from typing import Tuple
from pathlib import Path
# 2. 三方包
# 3. 自己包
from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.exceptions import StateFieldError
from knowledge.processor.import_processor.state import ImportGraphState




class PDFToMDNode(BaseNode):
    name = "pdf_to_md_node"
    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 核心逻辑（接受pdf文件的path，利用mineru解析工具解析成markdown）

        # 1. 获取导入文件路径以及输出目录
        import_file_path_obj, file_dir_obj = self._validate_state(state)

        # 2. 执行mineru解析（命令：mineru -p input_path -o output_path --source=local）
        processed_code = self._execute_mineru_parse(import_file_path_obj, file_dir_obj)
        if processed_code != 0:
            raise StateFieldError(message="Mineru解析PDF失败", node_name=self.name)

        # 3. 获取解析后的md_path
        md_path = self._get_md_path(import_file_path_obj, file_dir_obj)

        # 4. 更新state["md_path"]
        state["md_path"] = md_path

        # 5. 返回state
        return state

    def _validate_state(self, state: ImportGraphState) -> Tuple[Path, Path]:

        self.log_step("step1", "准备校验和获取解析文件路径和输出目录")

        # 1. 获取解析的文件path
        import_file_path = state.get("import_file_path", "")

        # 2. 判断是否为空
        if not import_file_path:
            raise StateFieldError(node_name=self.name, field_name="import_file_path", expected_type=str)

        # 3. 标准化解析文件的路径
        import_file_path_obj = Path(import_file_path)

        # 4. 判断是否是一个有效路径
        if not import_file_path_obj.exists():
            raise StateFieldError(node_name=self.name, field_name="import_file_path", expected_type=str, message="解析文件路径不存在")

        # 5. 获取输出文件目录
        file_dir = state.get("file_dir", "")

        # 6. 判断输出文件目录
        if not file_dir:
            # 6.1 获取导入文件的目录
            file_dir = import_file_path_obj.parent

        # 7. 标准化输出目录
        file_dir_obj = Path(file_dir)

        # 8. 判断是否是一个有效路径
        if not file_dir_obj.exists():
            raise StateFieldError(node_name=self.name, field_name="file_dir", expected_type=str, message="输出目录不存在")

        self.logger.info(f"解析的文件路径{import_file_path}")
        self.logger.info(f"输出的文件目录{file_dir}")

        # 9. 返回校验通过的
        return import_file_path_obj, file_dir_obj

    def _execute_mineru_parse(self, import_file_path_obj, file_dir_obj) -> int:
        # 1. 子进程执行cmd命令

        # 1.1 定义cmd
        cmd = [
            "mineru",
            "-p",
            str(import_file_path_obj),
            "-o",
            str(file_dir_obj),
            "--source",
            "local",
            "-b",
            "pipeline"
        ]
        start_time = time.time()
        # 1.2 利用子进程执行cmd命令（子进程解析的日志（错误和正确都要））
        # 子进程（执行子进程产生的日志（错误，正确）---- 管子 ---- 外部线程）
        proc = subprocess.Popen(
            args=cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            encoding="utf-8",
            bufsize=1,
        )

        # 1.3 实时打印日志
        for line in proc.stdout:
            self.logger.info(f"Mineru解析产生的日志{line}")

        # 1.4 主线程等待子进程做完
        processed_result = proc.wait()
        end_time = time.time()
        if processed_result == 0:
            self.logger.info(f"Mineru解析PDF成功,耗时{end_time - start_time:.2f}s")
        else:
            self.logger.info("Mineru解析PDF失败")

        return processed_result

    def _get_md_path(self, import_file_path_obj, file_dir_obj):
        # Path对象的吉祥三宝：name, stem, suffix

        file_name = import_file_path_obj.stem

        return str(file_dir_obj / file_name / "auto" / f"{file_name}.md")


# 测试
if __name__ == "__main__":
    setup_logging()

    # 1. 构建节点实例
    pdf_to_md_node = PDFToMDNode()

    # 2. 构建节点状态
    init_state = {
        "import_file_path": r"G:\AI\Python\Langchain\PythonProject\shoppingkeeper_brain\knowledge\processor\import_processor\tmp_dir\万用表RS-12的使用.pdf",
        "file_dir": r"G:\AI\Python\Langchain\PythonProject\shoppingkeeper_brain\knowledge\processor\import_processor\tmp_dir",
    }

    # 3. 直接调用process
    result = pdf_to_md_node.process(init_state)

    # 4. 序列化
    result_str = json.dumps(result, indent=4, ensure_ascii=False)
    print(result_str)
