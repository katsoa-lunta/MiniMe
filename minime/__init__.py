"""MiniMe：数字分身微调（单机自用本地工具）。

核心包只依赖标准库，内置玩具级字符 n-gram 管线，离线验证数据到生成全流程。
可选真实后端使用 LLaMA-Factory QLoRA，导出与推理由本机 llama.cpp/GGUF 完成。
"""

__version__ = "0.2.0"
