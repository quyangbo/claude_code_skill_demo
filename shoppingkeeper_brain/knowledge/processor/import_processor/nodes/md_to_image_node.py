import base64
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from logging import Logger
from typing import List, Tuple, Dict, Set, Optional, Deque
from pathlib import Path

from agents.extensions.experimental.codex import TodoItem
from openai import OpenAI

from knowledge.processor.import_processor import config
from knowledge.processor.import_processor.base import BaseNode, setup_logging
from knowledge.processor.import_processor.exceptions import (
    StateFieldError,
    FileProcessingError,
)
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients


@dataclass
class ImageContext:
    """
    主要职责：
    """

    head: str  # 上文标题内容
    pre_text: str  # 上文内容
    post_text: str  # 下文内容


@dataclass
class ImageInfo:
    """
    主要职责：
    """

    name: str  # 图片全名
    path: str  # 图片地址
    image_context: ImageContext  # 图片上下文信息


class _MdFileHandler:
    """
    主要职责：
    1. 读取md内容，md_path，图片目录
    2. 备份新的md_context(方便测试观察）
    """

    def __init__(self, logger: Logger, node_name: str):
        self.logger = logger
        self.node_name = node_name

    def validate_and_read_md(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        """
        核心逻辑：
        1. 读取md内容
        2. 读取md路径
        3. 读取图片目录
        Args:
            state: 上一个节点更新后的state

        Returns:
            Tuple[str, Path, Path]

        """
        # 1. 从state中获取md_path
        md_path = state.get("md_path", "")

        # 2. 非空判断
        if not md_path:
            raise StateFieldError(
                node_name=self.node_name, field_name="md_path", expected_type=str
            )

        # 3. Path标准化
        md_path_obj = Path(md_path)

        # 4. 判断路径是否存在
        if not md_path_obj.exists():
            raise StateFieldError(
                node_name=self.node_name, field_name="md_path", expected_type=Path
            )

        # 5. 读取md_content
        try:
            with open(md_path_obj, "r", encoding="utf-8") as f:
                md_content = f.read()
        except IOError as e:
            self.logger.error(f"MD文件：{md_path_obj.name}打开失败")
            raise FileProcessingError(message="文件打开失败", node_name=self.node_name)

        # 6. 获取图片目录
        img_dir = md_path_obj.parent / "images"

        # 7. 返回
        return md_content, md_path_obj, img_dir

    def _backup_new_md_file(self, md_path_obj: Path, new_md_content: str) -> str:
        """
        备份新的 MD 文件
        """
        self.logger.info("[step5]备份新文件")

        new_file_path = md_path_obj.with_name(
            f"{md_path_obj.stem}_new{md_path_obj.suffix}"
        )

        try:
            with open(new_file_path, "w", encoding="utf-8") as f:
                f.write(new_md_content)
            self.logger.info(f"处理后的文件已备份至: {new_file_path}")
        except IOError as e:
            self.logger.error(f"写入新文件失败 {new_file_path}: {e}")
            raise FileProcessingError(f"文件写入失败: {e}", node_name=self.node_name)

        return str(new_file_path)


class _ImageScanner:
    """
    主要职责：
    1. 根据图片目录，得到该目录下有效的图片文件
    2. 去到md文件中定位图片的位置
    3. 获取该图片在md中上下文内容（给VLM模型提供上下文信息，帮助模型识别更加准确）
    4. 最终组装所有图片的上下文内容（List）
    """

    def __init__(self, logger: Logger):
        self.logger = logger

    def scan_image_dir(
        self,
        img_dir_obj: Path,
        md_content: str,
        img_content_length: int,
        image_extensions: str,
    ) -> List[ImageInfo]:
        """
        核心逻辑：
        1. 扫描指定图片目录下的所有图片文件
        2. 遍历每一个图片获取在MD文件中的位置（上下文）
        2.1 上文信息（标题 + 上文内容）
        2.2 下文信息（下文内容）

        3. 将每一个图片的上下文信息（ImageContext）放到封装好的图片容器中（ImageInfo）

        4. 将容器返回


        Args:
            img_dir_obj: 图片目录
            md_content: MD内容
            img_content_length: 上下文长度（各自最大不能超过200）

        Returns:
            List[ImageInfo]
        """

        img_info_list = []
        # 1. 遍历图片目录
        for img_path in img_dir_obj.iterdir():

            # 1.1 过滤调子目录
            if not img_path.is_file():
                self.logger.error(f"{img_path}不是一个有效文件")
                continue

            # 1.2 过滤掉不合法的图片文件
            if not img_path.suffix in image_extensions:
                self.logger.error(f"{img_path}不是允许的图片后缀格式")
                continue

            # 1.3 找该图片的上下文
            ctx = self._find_context(img_path.name, md_content, img_content_length)
            if not ctx:
                self.logger.info(f"MD中未找到该图片{img_path.name}的引用")
                continue

            # 1.4 封装ImageInfo对象并且放到容器中
            img_info_list.append(
                ImageInfo(name=img_path.name, path=str(img_path), image_context=ctx)
            )

        self.logger.info(f"MD中找到{len(img_info_list)}个图片引用")
        # 2. 最终返回
        return img_info_list

    def _find_context(
        self, img_name: str, md_content: str, img_content_length: int
    ) -> Optional[ImageContext]:

        # 1. 预编译正则规则（主要目的：从MD中抓取这个图片）
        # ![](images/abc.png "abc")
        # 正则在大模型中应用特别多
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")

        # 2. 按行切割md_content
        md_lines = md_content.split("\n")

        # 3. 遍历每一行以及对应的行索引
        for md_index, md_line in enumerate(md_lines):

            # 3.1 当前行不是图片
            if not pattern.match(md_line):
                continue

            # 3.2 当前行包含当前图片
            # 上文
            # 上文标题作为开始索引
            head, prev_index = self._find_heading_up(md_lines, md_index)
            pre_lines = md_lines[prev_index + 1 : md_index]
            prev_context = self._extract_limited_context(
                pre_lines, img_content_length, direction="front"
            )

            # 下文
            # 下文标题作为结束索引
            next_index = self._find_heading_down(md_lines, md_index)
            next_lines = md_lines[md_index + 1 : next_index]
            post_context = self._extract_limited_context(
                next_lines, img_content_length, direction="back"
            )

            return ImageContext(
                head=head,
                pre_text=prev_context,
                post_text=post_context,
            )
        return None

    def _find_heading_up(self, md_lines: List[str], from_index: int) -> Tuple[str, int]:
        """

        Args:
            md_lines:
            md_index:

        Returns:

        """
        for i in range(from_index - 1, -1, -1):
            if re.match(r"^#{1,6}\s+", md_lines[i]):
                return md_lines[i], i

        return "", -1

    def _find_heading_down(self, md_lines: List[str], from_index: int) -> int:
        """

        Args:
            md_lines:
            md_index:

        Returns:

        """
        for i in range(from_index, len(md_lines)):
            if re.match(r"^#{1,6}\s+", md_lines[i]):
                return i
        return len(md_lines)

    def _extract_limited_context(
        self, extracted_md_lines: List[str], img_content_length: int, direction: str
    ) -> str:
        """

        Args:
            extracted_md_lines:
            img_content_length:
            direction:

        Returns:

        """
        current_paragraph = []
        paragraphs = []
        for line in extracted_md_lines:
            # 1.1 定义自然而然的段落规则
            is_blank_line = not line.strip()
            # 1.2 定义人为设计的图片规则
            is_other_image = re.match(r"^!\[.*?\]\(.*?\)$", line.strip())

            # 1.3 当前行是空行或者其他图片行
            if is_blank_line or is_other_image:
                if current_paragraph:
                    paragraphs.append("\n".join(current_paragraph))
                    current_paragraph = []
                continue
            # 1.4 当前行不是空行也不是其他图片行
            current_paragraph.append(line)

        # 2. 处理最后的段落
        if current_paragraph:
            paragraphs.append("\n".join(current_paragraph))

        # 3. 反转（就近原则）
        if direction == "front":
            paragraphs.reverse()

        # 4. 遍历段落列表
        total = 0
        selected = []
        for paragraph in paragraphs:
            if total + len(paragraph) > img_content_length and selected:
                break
            selected.append(paragraph)
            total += len(paragraph)

        # 5. 再次反转（保证收集到的顺序和原文档顺序一致，方便VLM参考）
        if direction == "front":
            selected.reverse()

        # 4. 将列表转换为一个字符串
        return "\n\n".join(selected)


class _VLMSummarizer:
    """
    主要职责：
    主要根据每一张图片信息，以及每一张图片上下文信息，生成对应摘要信息
    """

    def __init__(self, logger: Logger, requests_per_minute: int):
        self.logger = logger
        self.requests_per_minute = requests_per_minute

    def _summary_all(
        self, doc_name: str, image_info_list: List[ImageInfo], vl_model: str
    ) -> Dict[str, str]:
        """

        Args:
            doc_name:
            image_info_list:
            vl_model:

        Returns:

        """
        summaries = {}
        request_timestamps: Deque[float] = deque()
        # 1. 获取VLM客户端
        try:
            vlm_client = AIClients().get_openai_client()
        except Exception as e:
            for image_info in image_info_list:
                summaries[image_info.name] = "暂无摘要"
            return summaries

        # 2. 调用VLM ，为每一张图片生成摘要
        for image_info in image_info_list:
            self._enforce_rate_limit(request_timestamps, self.requests_per_minute)
            summaries[image_info.name] = self._summary_one(
                doc_name, image_info, vlm_client, vl_model
            )

        self.logger.info(f"生成{len(summaries)}张图片摘要")
        return summaries

    def _summary_one(
        self,
        document_title: str,
        image_info: ImageInfo,
        vlm_client: OpenAI,
        vl_model: str,
    ) -> str:
        """
        调用VLM模型为当前图片生成摘要信息
        Args:
            image_info:
            vlm_client:
            vl_model:

        Returns:

        """
        # 1. 构造VLM需要的上下文（标题名，上文内容，下文内容）
        parts = [
            p
            for p in (
                image_info.image_context.head,
                image_info.image_context.pre_text,
                image_info.image_context.post_text,
            )
            if p
        ]

        # 2. 构建最终上下文
        final_context = "\n".join(parts) if parts else "暂无上下文"

        # 3. 根据图片地址获取图片内容
        try:
            with open(image_info.path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode("utf-8")
        except IOError as e:
            self.logger.error(f"读取图片文件{image_info.path}内容失败：{e}")
            return "暂无图片"

        # 4. 利用vlm客户端调用VLM模型
        try:
            response = vlm_client.chat.completions.create(
                model=vl_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                # 修改此处：使用括号把多个 f-string 拼起来
                                "text": (
                                    f"任务：为Markdown文档中的图片生成一个简短的中文标题。\n"
                                    f"背景信息：\n"
                                    f'  1. 所属文档标题："{document_title}"\n'
                                    f"  2. 图片上下文：{final_context}\n"
                                    f"请结合图片视觉内容和上述上下文信息，"
                                    f"用中文简要总结这张图片的内容，"
                                    f"生成一个精准的中文标题（不要包含图片二字）。"
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_data}"
                                },
                            },
                        ],
                    }
                ],
            )
            summary = response.choices[0].message.content.strip()
            return summary
        except Exception as e:
            self.logger.warning(f"图片摘要生成失败 {image_info.path}: {e}")
            return "暂无图片描述"

    def _enforce_rate_limit(
        self,
        timestamps: Deque[float],
        max_requests: int,
        window: int = 60,
    ):
        now = time.time()
        while timestamps and now - timestamps[0] >= window:
            timestamps.popleft()

        if len(timestamps) >= max_requests:
            sleep_dur = window - (now - timestamps[0])
            if sleep_dur > 0:
                self.logger.info(f"达到速率限制，暂停 {sleep_dur:.2f} 秒...")
                time.sleep(sleep_dur)
            now = time.time()
            while timestamps and now - timestamps[0] >= window:
                timestamps.popleft()

        timestamps.append(now)


class _ImageUpLoader:
    """
    主要职责：
    1. 将本地图片上传到MinIo中，得到该图片在MinIo中可访问的远程地址
    2. 替换md中的摘要和图片地址
    """

    def __init__(self, logger: Logger):
        self.logger = logger

    def upload_and_replace(
        self,
        obj_dir_name: str,
        md_content: str,
        summaries: Dict[str, str],
        image_info_list: List[ImageInfo],
        minio_url: str,
        minio_bucket_name: str,
    ) -> str:
        """
        上传文件图片到MinIo并且更新md中图片地址以及摘要
        Args:
            obj_dir_name: minio对象目录
            md_content:   md内容
            summaries:    图片摘要
            image_info_list: 图片信息
            minio_url:minio地址
            minio_bucket_name:桶名

        Returns:
            更新后的md

        """
        # 1. 上传
        remote_urls = self._upload_all(
            obj_dir_name, image_info_list, minio_url, minio_bucket_name
        )

        # 2. 更新
        md_content = self._update_md(md_content, remote_urls, summaries)

        return md_content

    def _upload_all(
        self,
        obj_dir_name: str,
        image_info_list: List[ImageInfo],
        minio_url: str,
        minio_bucket_name: str,
    ) -> Dict[str, str]:

        remote_urls = {}
        # 1. 得到MinIo客户端
        try:
            client = StorageClients.get_minio()
        except Exception as e:
            for image_info in image_info_list:
                remote_urls[image_info.name] = image_info.path
            return remote_urls

        # 2. 遍历上传每一个图片
        for image_info in image_info_list:
            object_name = f"{obj_dir_name}/{image_info.name}"
            try:
                client.fput_object(
                    minio_bucket_name,
                    object_name,
                    image_info.path,
                )
                self.logger.info(f"成功将图片{image_info.name}上传到minio中")
                # 2.1 自己拼装路径
                # http://192.168.10.66:9000/桶名/对象名
                remote_urls[image_info.name] = (
                    f"{minio_url}/{minio_bucket_name}/{object_name}"
                )
            except Exception as e:
                self.logger.warn(
                    f"上传图片{image_info.name}到minio失败,用本地路径做兜底"
                )
                remote_urls[image_info.name] = image_info.path

        self.logger.info(f"获取到远程的{len(remote_urls)}张图片地址")
        return remote_urls

    def _update_md(
        self, md_content: str, remote_urls: Dict[str, str], summaries: Dict[str, str]
    ) -> str:
        """
        更新md中图片摘要和远程图片地址
        Args:
            md_content:md内容
            remote_urls:图片远程地址
            summaries:VLM生成的摘要

        Returns:
        新md
        """
        # 利用正则定位每张图片在md中的位置
        pattern = re.compile(r"!\[(.*?)\]\((.*?)\)")

        def replacer(match: re.Match) -> str:
            """

            Args:
                match:

            Returns:
            ![摘要](远程图片地址)
            """
            for img_name, img_summary in summaries.items():
                origin_img_path = match.group(2)
                origin_img_name = Path(origin_img_path).name
                if img_name == origin_img_name:
                    return f"![{img_summary}]({remote_urls[img_name]})"
            return match.group(0)

        return pattern.sub(replacer, md_content)


class MarkDownToImageNode(BaseNode):

    def __init__(self):
        super().__init__()  # 显式调用父类的构造方法
        self._mdfile_handler = _MdFileHandler(self.logger, self.name)
        self._image_scanner = _ImageScanner(self.logger)
        self._vlm_summarizer = _VLMSummarizer(
            self.logger, self.config.requests_per_minute
        )
        self._image_uploader = _ImageUpLoader(self.logger)

    name = "md_to_image_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:

        config = self.config
        # 1. 操作_md_file_handler
        self.log_step("step1", "读取MD内容、路径以及图片的内容")

        md_content, md_path_obj, img_dir_obj = (
            self._mdfile_handler.validate_and_read_md(state)
        )

        # 1.1 判断图片目录存在不存在
        if not img_dir_obj.exists():
            state["md_content"] = md_content
            return state

        # 2. 操作_image_scanner
        self.log_step(step_name="step2", message="准备开始扫描图片目录")
        image_info_list: List[ImageInfo] = self._image_scanner.scan_image_dir(
            img_dir_obj,
            md_content,
            self.config.img_content_length,
            self.config.image_extensions,
        )

        # 3. 操作_vlm_summarizer
        self.log_step(step_name="step3", message="利用VLM提取摘要")
        summaries: Dict[str, str] = self._vlm_summarizer._summary_all(
            md_path_obj.stem, image_info_list, config.vl_model
        )

        # 4. 操作_img_uploader
        self.log_step(step_name="step4", message="上传文件到Minio")
        new_content = self._image_uploader.upload_and_replace(
            md_path_obj.stem,
            md_content,
            summaries,
            image_info_list,
            config.get_minio_base_url(),
            config.minio_bucket,
        )

        # 5. 备份
        self._mdfile_handler._backup_new_md_file(md_path_obj, new_content)

        state["md_content"] = new_content

        return state


if __name__ == "__main__":
    setup_logging()
    node = MarkDownToImageNode()

    init_state = {
        "md_path": r"G:\AI\Python\Langchain\PythonProject\shoppingkeeper_brain\knowledge\processor\import_processor\tmp_dir\万用表RS-12的使用\auto\万用表RS-12的使用.md"
    }

    node.process(init_state)
