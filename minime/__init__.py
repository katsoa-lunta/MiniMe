"""MiniMe：数字分身微调（单机自用本地工具）。

核心包只依赖标准库，内置一个玩具级训练管线（字符 bigram 计数模型），
用于离线、无 GPU 环境下验证「数据集 → 训练 → 玩具权重 → 推理生成」全流程。
真实训练后端（unsloth / llama-factory QLoRA）与 llama.cpp GGUF 导出为
可选增强路径，默认不启用，见 README.md。
"""

__version__ = "0.1.0"
