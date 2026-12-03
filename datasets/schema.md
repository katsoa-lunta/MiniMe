# ShareGPT 风格 JSONL 数据约定

本项目清洗产物（以及任何清洗器、过滤器、增强器的输入输出，**含中间产物**）
只有一种格式：ShareGPT 风格 JSONL。每一步产物都能独立 diff 和抽查。

## 结构

每行一个 JSON 对象（UTF-8，不转义中文）：

```json
{"messages": [{"role": "user", "content": "周末干嘛去"}, {"role": "assistant", "content": "爬山啊，山是我的充电桩"}]}
```

## 规则

- 顶层只允许 `messages` 一个键——多余键一律视为脏数据（防止清洗器顺手把
  原始导出的元数据带进数据集）。
- `messages` 为非空列表，每条消息恰好含 `role` / `content` 两键。
- `role ∈ {"system", "user", "assistant"}`，`content` 为非空字符串。
- 文件级哈希（SHA256，字节级）记入 `train_report.json` 的 `dataset_hash`，
  保证可复现。

校验实现见 `minime/schema.py`；读写工具见 `minime/dataset.py`。

## 真实产物不得入库

本文件只是格式约定。`datasets/` 下由真实聊天记录清洗出的**真实产物不得入库**
（`.gitignore` 已覆盖）。仓库里只允许 `tests/fixtures/` 的合成语料。
