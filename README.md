# MiniMe · 数字分身微调

MiniMe 是**单机自用**的本地工具：用你自己的聊天记录清洗出对话数据集，微调一个
小模型模仿你的说话风格，全部在本机完成。项目产出的是"只属于你的模型"——
这也意味着本项目的红线比兄弟项目都多一层。

## 隐私红线（与实现一致）

- 仓库里**只允许**出现编造语料（`tests/fixtures/` 下的合成对话）与用合成语料
  训出的**玩具权重**（体积小、无任何真实信息）。
- 真实聊天记录、真实数据集（`data/`、`datasets/` 下的真实产物）、用真实语料
  微调出的**模型权重与 LoRA adapter**、真实模型的**生成样本截图**、由真实语料
  算出的**数字**（语料条数、loss 绝对值、评测分数）、`.env` 与任何 Key——
  一律不得入库。`.gitignore` 覆盖路径，但拦不住手写进文档/注释/提交信息的数字，自查。
- 你可以在自己机器上用真实语料训练、把玩、评测，但请默认**权重永远不出你的机器**。
  想分享效果时，用合成语料训一个演示模型来分享。
- 清洗红线（`minime/sanitize.py`，等同安全闸）：默认剔除手机号、邮箱、身份证样式、
  支付账号、详细地址、真实姓名直呼（配置化词表，词表本身不入库）；**每剔除一类
  都有计数报告，不许静默吞数据**。
- 导出打包（`minime package`）会校验并拒绝夹带语料/评测集/命中泄露模式的内容。
- **发布物里永远不包含任何模型权重。**

## 安装

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

最低支持 Python 3.10，CI 跑 3.10 / 3.12（训练栈对 3.13+ 的依赖尚不稳定）。

## 玩具管线（默认，离线、无 GPU、秒级）

核心包只依赖标准库，内置一个**玩具级训练管线**（字符级 8 阶 n-gram 计数模型，
确定性贪心解码），用于验证「数据集 → 训练 → 玩具权重 → 推理生成」全流程：

```bash
# 1. 清洗：原始导出（编造格式）→ ShareGPT 风格 JSONL + 计数报告
minime clean --raw raw_export.json --out data/cleaned.jsonl --self-name 我 \
    --name-list ~/.config/minime/names.txt

# 2. 训练玩具权重（缺任何可复现性要素即拒绝启动）
minime train --dataset data/cleaned.jsonl --seed 42 \
    --base-model toy-base-v0 --lora-config '{"rank": 8, "alpha": 16}' \
    --out runs/demo --eval-dir eval/

# 3. 评测（eval/ 由用户自己维护，不许进训练管线）
minime eval --weights runs/demo/weights.json --eval-dir eval/ --out eval_report.json

# 4. 风格模仿生成（确定性）
minime generate --weights runs/demo/weights.json --prompt "周末干嘛去"

# 5. 导出打包（校验不夹带语料/评测集）
minime package --out dist/export runs/demo/weights.json runs/demo/train_report.json

# 6. 可选极简本地 Web 界面（只绑 127.0.0.1）
minime web --weights runs/demo/weights.json --port 8765
```

## 真实训练后端（可选增强路径，默认不启用）

- 训练用 unsloth / llama-factory（QLoRA，8GB 显存可训 7B；无 GPU 时 CPU 只能跑
  玩具规模冒烟）。接口占位在 `minime.train.run_real_backend_training`，默认被
  测试护栏禁用，显式设 `MINIME_TESTS_ALLOW_TRAIN=1` 才放行（几分钟级玩具任务，
  CI 不跑这条路径）。
- 本地推理用 llama.cpp（GGUF 导出后 CPU 可跑）。
- **模型基座与权重不进仓库**：首次运行下载到 `~/.cache/minime/models/`。
- 训练 PR 必须声明目标基座、显存需求、预期耗时（在什么卡上测的）；任何 PR 不许
  把最低可训配置推高到 16GB 显存以上。

## 数据集格式（最重要的约定）

清洗产物只有一种格式：`datasets/schema.md` 定义的 ShareGPT 风格 JSONL
（`{"messages": [{"role": ..., "content": ...}]}`）。任何清洗器、过滤器、
增强器的输入输出都必须是这个格式——**中间产物也是**，每一步都能独立 diff 和抽查。

## 可复现性与防泄漏硬闸

- 训练入口必须接受并记录随机种子、基座模型版本、LoRA 配置、数据集哈希；
  `train_report.json` 落盘这四样，**缺一样训练拒绝启动**。
- 评测集（`eval/`）由用户自己维护、**不许进训练管线**：`train.py` 启动时校验
  评测集哈希不在训练数据里，这是硬闸，不是提示。

## 提交前请全跑一遍

```bash
python -m unittest discover -s tests -v     # 与 CI 完全一致的跑法
python -m ruff check .
python -m ruff format --check .
```

测试护栏（`tests/_bootstrap.py`）：**默认无条件禁止真实下载与真实训练**，
即使本机有 GPU。

## 参与开发与安全

见 [CONTRIBUTING.md](CONTRIBUTING.md)。漏洞请走**私密通道**，不要开公开 issue——
见 [SECURITY.md](SECURITY.md)。
