# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

该项目是一个知识管理系统，主要功能是：
- 知识文档的处理和导入
- 知识库的结构化存储和管理
- 文档内容的自动分析处理

## 目录结构

核心目录：
- `shoppingkeeper_brain/`: 包含知识处理的Python代码
- `knowledge/`: 存放各类知识文档和数据集
- `.claude/`: Claude工具的配置文件
- `.idea/`: PyCharm IDE的配置文件

## 开发环境

- **语言**: Python (从文件扩展名判断)
- **依赖管理**: 建议创建requirements.txt文件管理依赖包
- **虚拟环境**: 推荐使用venv或conda创建隔离环境

## 常用命令

由于项目尚未包含构建系统，建议添加：

1. 初始化虚拟环境：
```bash
python -m venv .venv
```

2. 激活虚拟环境：
```powershell
# Windows
.venv\Scripts\activate
```

3. 安装依赖(需要先创建requirements.txt)：
```bash
pip install -r requirements.txt
```

4. 运行主程序：
```bash
python shoppingkeeper_brain/main.py
```

## Claude使用指南

1. **处理文档文件时**：
   - 优先操作knowledge目录下的文档
   - 文档处理代码位于processor/import_processor目录

2. **修改代码注意事项**：
   - 保持知识处理的连贯性和一致性
   - 新增处理器模块应放在processor目录下

3. **安全提示**：
   - 不要修改.venv/Lib/site-packages中的第三方包代码
   - 避免将敏感信息(如API密钥)提交到仓库

4. **扩展建议**：
   - 增加单元测试目录tests
   - 创建requirements.txt记录依赖
