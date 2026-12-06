# MiniMe · 数字分身微调

**[English](README.md) | 简体中文**

[![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)
[![local-first](https://img.shields.io/badge/local--first-privacy_by_default-6f42c1)](#隐私红线与实现一致)

MiniMe 是**单机自用**的本地工具：用你自己的聊天记录清洗出对话数据集，微调一个
小模型模仿你的说话风格，全部在本机完成。默认玩具管线离线秒级可跑；v0.2 可选接入
LLaMA-Factory QLoRA 真实训练与 llama.cpp GGUF 导出/推理。

## Part of the Local Privacy Toolbox

| 项目 | 用途 |
| --- | --- |
| [ChatScope](https://github.com/katsoa-lunta/ChatScope) | 本地聊天导出的语义搜索 |
| [VoiceTrail](https://github.com/katsoa-lunta/VoiceTrail) | 本地语音消息转写与分析 |
| [MineDB](https://github.com/katsoa-lunta/MineDB) | 支持 Text2SQL 的个人数据仓库 |
| [GroupGraph](https://github.com/katsoa-lunta/GroupGraph) | 群聊社交关系图分析 |
| [PhotoNest](https://github.com/katsoa-lunta/PhotoNest) | 本地智能相册 |
| **[MiniMe](https://github.com/katsoa-lunta/MiniMe)** | **本地数字分身微调（本项目）** |

## Demo：清洗 → 训练 → 生成

![MiniMe 使用合成语料运行清洗、玩具训练与生成管线](docs/demo.png)

图片由真实 toy 管线跑 `tests/fixtures/raw_export_synthetic.json` 后渲染，不是手写输出。
全部语料均为编造合成对话；复现方式：

```bash
python -m pip install Pillow
python tools/make_demo_image.py
```

## 隐私红线（与实现一致）

- 仓库里**只允许**出现编造语料（`tests/fixtures/` 下的合成对话）与用合成语料
  训出的**玩具权重**（体积小、无任何真实信息）。
- 真实聊天记录、真实数据集、用真实语料微调出的**模型权重与 LoRA adapter**、
  真实模型的**生成样本截图**、由真实语料算出的**数字**（语料条数、loss 绝对值、
  评测分数）、`.env` 与任何 Key——一律不得入库。`.gitignore` 覆盖路径，但拦不住
  手写进文档/注释/提交信息的数字，自查。
- 真实训练会在仓库外生成 `train.json` 语料转换副本；它与 adapter、合并模型、
  F16/GGUF 中间产物都按语料同级秘密处理。**真实语料与权重永不出本机、永不上传。**
  基座模型下载可以联网，但训练/导出不开启 W&B 等外部报告，也不会上传语料。
- 真实训练与 GGUF 导出会拒绝仓库内的输出路径，即使该路径已被 `.gitignore` 忽略。
  想分享效果时，只用合成语料另训一个演示模型。
- 清洗红线（`minime/sanitize.py`，等同安全闸）：默认剔除手机号、邮箱、身份证样式、
  支付账号、详细地址、真实姓名直呼（配置化词表，词表本身不入库）；**每剔除一类
  都有计数报告，不许静默吞数据**。
- `minime package` 会校验并拒绝夹带语料/评测集/命中泄露模式的内容；发布物永远
  不包含任何模型权重。

## 安装（默认离线玩具管线）

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

核心包零第三方运行时依赖。最低支持 Python 3.10；真实训练建议使用 **Python 3.12**，
不要默认用 3.13+ 安装训练栈。

## 玩具管线（默认，离线、无 GPU、秒级）

内置字符级 8 阶 n-gram 计数模型与确定性贪心解码，用于验证
「数据集 → 训练 → 玩具权重 → 推理生成」全流程：

```bash
# 1. 清洗：原始导出（编造格式）→ ShareGPT 风格 JSONL + 计数报告
minime clean --raw raw_export.json --out data/cleaned.jsonl --self-name 我 \
    --name-list ~/.config/minime/names.txt

# 2. 玩具训练（缺任何可复现性要素即拒绝启动）
minime train --backend toy --dataset data/cleaned.jsonl --seed 42 \
    --base-model toy-base-v0 --lora-config '{"rank": 8, "alpha": 16}' \
    --out runs/demo --eval-dir eval/

# 3. 玩具评测 / 推理 / 打包
minime eval --weights runs/demo/weights.json --eval-dir eval/ --out eval_report.json
minime generate --weights runs/demo/weights.json --prompt "周末干嘛去"
minime package --out dist/export runs/demo/weights.json runs/demo/train_report.json

# 4. 可选极简本地 Web 界面（只绑 127.0.0.1）
minime web --weights runs/demo/weights.json --port 8765
```

`--backend toy` 是默认值，旧命令无需修改。`generate`、`eval`、`web` 只处理玩具
`weights.json`，不会假装能直接读取真实 adapter。

## 真实训练（LLaMA-Factory QLoRA）

### 硬件与系统取舍

| 路径 | 建议环境 | 用途 |
| --- | --- | --- |
| CUDA QLoRA | Linux 或 WSL2；7B 建议至少 8GB 显存 | 真正训练个人 adapter |
| 无可用 CUDA | Python 3.12 + CPU；135M/0.5B 小基座、几条合成数据 | 只验证真实框架接线，**只能玩具规模冒烟** |

- 默认 `rank=8`、`alpha=16`、`q_proj,v_proj`、batch 1、梯度检查点、上下文
  `cutoff_len=1024`，优先控制显存；8GB 可训 7B 是该配置级别的目标，不代表任意
  长上下文/大 batch 都能容纳。OOM 时先把 `cutoff_len` 降到 512。
- GPU 默认可训 3 个 epoch，也可用 `--max-steps` 限定。CPU 自动移除
  bitsandbytes 量化、改为普通 LoRA，且**强制最多 2 步**，防止误把 CPU 冒烟当长训。
- 检测依据是当前 torch 的 `cuda.is_available()`，不是只看 `nvidia-smi`。
- 原生 Windows 的 `[train]` extras 不强行安装 bitsandbytes；CUDA QLoRA 推荐 WSL2。

### 安装训练栈

Windows 原生 CPU 冒烟示例（PowerShell）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

CUDA 版 torch 请按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)
先安装与驱动匹配的 wheel，再安装 `.[train]`。WSL2 中可用 `python3.12 -m venv .venv`。
如 Hugging Face 下载慢，可在当前终端设置镜像（只影响基座下载）：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

### 启动训练

以下示例目标基座为 `Qwen/Qwen2.5-7B-Instruct`；无 GPU 可换用
`HuggingFaceTB/SmolLM2-135M-Instruct`（搭配 `--template smollm2`）或
`Qwen/Qwen2.5-0.5B-Instruct` 做一步/两步冒烟，不期待效果。其他模型族需相应修改
`--template`，不能只换模型名。

```powershell
# 真实训练的显式二次确认；未设置时一律拒启，CI 也不会误触训练。
$env:MINIME_TESTS_ALLOW_TRAIN = "1"

minime train --backend llamafactory `
    --dataset "$env:LOCALAPPDATA\MiniMe\data\cleaned.jsonl" `
    --seed 42 `
    --base-model Qwen/Qwen2.5-7B-Instruct `
    --template qwen `
    --lora-config '{"rank":8,"alpha":16,"dropout":0.05,"target_modules":["q_proj","v_proj"]}' `
    --eval-dir "$env:LOCALAPPDATA\MiniMe\eval" `
    --cutoff-len 1024 `
    --timeout-seconds 1800
```

省略 `--out` 时，每次训练写入独立目录：

- Windows：`%LOCALAPPDATA%\MiniMe\runs\<时间戳>\`
- macOS：`~/Library/Application Support/MiniMe/runs/<时间戳>/`
- Linux：`${XDG_DATA_HOME:-~/.local/share}/minime/runs/<时间戳>/`

也可用 `MINIME_DATA_DIR` 改根目录；显式 `--out` 仍必须在仓库外。目录内容包括：

```text
train_config.yaml          # JSON 是合法 YAML，核心包无需 PyYAML
train_report.json          # 种子 / 基座版本 / LoRA 配置 / 原 JSONL 数据集 SHA256
llamafactory_data/         # 私有语料转换副本 + dataset_info.json
adapter/                   # 私有 LoRA adapter（含 adapter_config.json）
```

四要素缺失、空数据集或评测集会话哈希与训练集重叠时，**真实后端与玩具后端一样
直接拒启**，且拒绝发生在语料转换和外部训练进程之前。超时、外部工具非零退出、
未实际生成 adapter 都不会被报告为成功。

## GGUF 导出（merge LoRA → GGUF → 量化）

### 自行安装 llama.cpp

llama.cpp 不随 MiniMe 附带，也不自动下载。把源码和编译产物放在仓库外，例如：

```powershell
git clone https://github.com/ggml-org/llama.cpp.git "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp"
cmake -S "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp" `
      -B "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp\build"
cmake --build "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp\build" --config Release -j 4
.\.venv\Scripts\python.exe -m pip install -r `
    "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp\requirements.txt"
```

需要 CMake、C++ 编译器与支持 GGUF 转换的 Python 依赖。MiniMe 会查找当前及旧版
`convert_hf_to_gguf.py` / `convert-hf-to-gguf.py`，并兼容 Windows
`build/bin/Release/` 与常见 `build/bin/` 的 `llama-quantize`、`llama-cli`。

### 导出与推理

```powershell
minime export `
    --adapter "<上一步运行目录>\adapter" `
    --base-model Qwen/Qwen2.5-7B-Instruct `
    --template qwen `
    --llama-cpp-dir "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp" `
    --out "$env:LOCALAPPDATA\MiniMe\exports\persona.gguf" `
    --quantization Q4_K_M `
    --timeout-seconds 1800

minime infer `
    --gguf "$env:LOCALAPPDATA\MiniMe\exports\persona.gguf" `
    --llama-cpp-dir "$env:LOCALAPPDATA\MiniMe\tools\llama.cpp" `
    --prompt "周末干嘛去" --max-tokens 128 --temperature 0.7
```

- 默认合并目录在系统用户数据目录；可用仓库外的 `--merge-dir` 覆盖。
- `--quantization f16` 跳过量化器，直接产出 F16 GGUF。合并模型与 F16 中间文件
  默认保留，仍然都是私有权重。
- llama.cpp **不直接加载 LoRA adapter**，所以 `infer` 的输入是先 merge 再转换的
  GGUF。推理仅调用本机 `llama-cli --single-turn`，不会上传 prompt。

## 数据集与硬闸

清洗产物只有一种格式：`datasets/schema.md` 定义的 ShareGPT 风格 JSONL
（`{"messages": [{"role": ..., "content": ...}]}`）。任何清洗器、过滤器、
增强器的输入输出都必须是这个格式，中间产物也必须可独立 diff 和抽查。

- 训练入口必须接受并记录随机种子、基座模型版本、LoRA 配置、数据集哈希；
  `train_report.json` 落盘这四样，**缺一样训练拒绝启动**。
- 评测集（`eval/`）由用户自己维护、**不许进训练管线**；启动时校验评测集哈希不在
  训练数据里，这是硬闸，不是提示。

## 测试

```bash
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
```

默认测试完全离线：socket 禁网、真实训练护栏关闭、真实冒烟跳过。新增的模拟
LLaMA-Factory/llama.cpp 用例不会下载模型或启动真实训练。

### 可选真实冒烟（默认不跑）

先把小型基座下载到仓库外，再同时设置双开关、**本地模型目录**和对应模板；
子进程强制 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`，训练一步且有 180 秒硬超时。
以下 135M 示例适合 CPU；0.5B 在某些 CPU 上可能触发该超时：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir "$env:LOCALAPPDATA\MiniMe\models\SmolLM2-135M-Instruct"
$env:MINIME_SMOKE_BASE_MODEL = "$env:LOCALAPPDATA\MiniMe\models\SmolLM2-135M-Instruct"
$env:MINIME_SMOKE_TEMPLATE = "smollm2"
$env:MINIME_RUN_REAL_SMOKE = "1"
$env:MINIME_TESTS_ALLOW_TRAIN = "1"
python -m unittest discover -s tests -p "test_real_training_smoke.py" -v
```

## 参与开发与安全

见 [CONTRIBUTING.md](CONTRIBUTING.md)。漏洞请走**私密通道**，不要开公开 issue——
见 [SECURITY.md](SECURITY.md)。

## License

本项目使用 [MIT License](LICENSE)，Copyright (c) 2026 katsoa-lunta。
