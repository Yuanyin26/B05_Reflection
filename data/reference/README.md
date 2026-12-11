# 公开核验数据

- `public-cases.zip`：10份公开自测输入和对应可行见证，仅保留`run/inputs`与`run/rethink`，不含聊天或模型请求。
- `optimality_bounds.json`：与这些输入SHA256匹配的已保存上界权重及数值，供独立核验。

运行`python -B -X utf8 scripts/verify_optimality_bounds.py`复算，无模型调用。当前基线资格审计也使用此数据，因此干净克隆不依赖被忽略的outputs目录。

原始数值输入和可行见证逐字保留，压缩包内bundle-manifest.json列出每份文件的SHA256。它们仅用于离线测试；运行时上界从当前输入重新生成，不向模型提供保存的最优值、见证或权重。
