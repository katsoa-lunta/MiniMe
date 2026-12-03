# eval/ 评测集（用户自己维护）

这里放你自己的评测集（ShareGPT 风格 JSONL，格式见 `datasets/schema.md`）。

两条硬规则：

1. **不许进训练管线**：`minime train --eval-dir eval/` 启动时校验评测集哈希
   不在训练数据里，违例拒绝启动（硬闸，不是提示）。
2. **不许入库**：`eval/*.jsonl` 已被 `.gitignore` 覆盖。真实评测集和真实
   语料一样是隐私数据。
