# 变更记录

## [0.2.0]

### 新增

- `minime train --backend llamafactory`：ShareGPT JSONL → LLaMA-Factory ShareGPT
  JSON 与 `dataset_info.json`，生成带上下文截断、rank、学习率与步数取舍的
  QLoRA 配置，通过本机 `llamafactory-cli` 启动真实训练。
- CUDA/torch 检测：GPU 可用时默认 4bit QLoRA；无可用 CUDA 时明确提示只能
  玩具规模冒烟，自动改为 CPU LoRA 并限制最多 2 步。外部训练默认 1800 秒硬超时。
- 真实后端复用四要素与评测集哈希泄漏硬闸；`MINIME_TESTS_ALLOW_TRAIN=1`
  仍是显式训练开关。语料转换副本、配置、adapter、合并模型与 GGUF 强制落在
  仓库外，省略 `--out` 时使用系统用户数据目录。
- `minime export`：LLaMA-Factory merge LoRA → llama.cpp HF→GGUF → 可选量化；
  `minime infer`：调用本机 `llama-cli` 对已合并 GGUF 做单轮对话推理。
- `[train]` 可选依赖组、真实训练安装/显存/隐私教程、llama.cpp 安装步骤及
  双开关真实冒烟测试（默认跳过）。
- 新增离线回归：数据转换、CUDA/CPU 配置、GPU 检测、真实后端硬闸、默认训练
  护栏、模拟外部训练、GGUF 命令编排与真实推理接口。

## [0.1.0] - 2026-12-03

### 新增

- 聊天导出清洗管线：原始导出（编造格式）→ ShareGPT 风格 JSONL，
  中间产物同格式，落盘计数报告（`minime/export.py`）。
- 清洗红线（`minime/sanitize.py`）：默认剔除手机号、邮箱、身份证样式、
  支付账号、详细地址、真实姓名直呼（配置化词表，词表不入库），
  每类剔除都有计数，不许静默吞数据。
- 玩具训练管线（`minime/train.py`）：纯标准库字符级 8 阶 n-gram 计数模型，
  确定性、秒级、离线可跑；`train_report.json` 落盘随机种子、基座模型版本、
  LoRA 配置、数据集哈希四要素，缺一样拒绝启动；启动时校验评测集哈希不在
  训练数据里（防泄漏硬闸）。
- 玩具推理（`minime/infer.py`）：确定性贪心解码 + 最长上下文回退。
- 玩具评测（`minime/evaluate.py`）：eval/ 评测集产出 eval_report.json。
- 导出打包（`minime/package.py`）：拒绝夹带语料/评测集/命中泄露模式的内容。
- 命令行入口（清洗/训练/评测/生成/打包）与可选极简本地 Web 界面
  （http.server，仅绑 127.0.0.1）。
- 测试护栏（`tests/_bootstrap.py`）：默认无条件禁止真实下载与真实训练。
- tests/：清洗对抗用例、数据集格式、可复现性、防泄漏硬闸、隐私护栏、
  端到端冒烟（秒级）。
