# B05 Reflection

强基线、模型反思、可追溯的 SQLite 知识图谱。比赛主路径仍以 P/v 为输入，程序负责约束与精确核算，模型决定试验和提交。图谱只提供有来源的历史观察。

[37 题四组消融实验](docs/reports/ablation-20261214/README.md) · [图谱使用与收尾验证](docs/reports/closing-20261214/README.md) · [早期 A/B/C 对照](docs/reports/abc-20261214/README.md) · [旧版六例记录](docs/reports/v0.9.1/README.md) · [阶段报告](阶段报告.md) · [工程修复](docs/review-fixes.md)

**最新实测**　2026 年 12 月 14 日用 Qwen3.8-27B 在 37 题上跑了 4 组。148 组中 117 组正常完成、31 组部分完成。在 10 道公开指派题上，图谱反思前后的平均 F/U 均为 98.6909%。加上 18 道压力题后，28 题平均 F/U 从基线 96.6767% 提至 96.9853%，无图谱反思为 96.9243%。仅 3 题在开关图谱后出现分差，尚未证明图谱稳定提分。详见[逐题记录](docs/reports/ablation-20261214/cases.csv)。

## 流程

三份贪心与最终强基线、固定上界 → 模型解构任务 → 比较加入增量/撤出减量并提出假设 → 显式工具试验 → 合并候选并重评 → 模型提交已验证最高分 → 对比最初基线与上界 → 必要时进入下一轮，最多3轮。

首次分析提供完整 v、三种贪心的规则和分配、实际基线、评分与差距。P 不超过 4,096 个单元格时完整传入，超过时先展示最多 16×16 的窗口，其余按原编号查询。评价始终使用完整输入。历史计划、工具结果和候选保留在本地，后续请求使用精简视图。非法参数、数值前提错误和合并冲突会被拒绝。候选须由模型明确提交。

默认基线取三种固定贪心排序中的最好起点，再运行两遍单移动/交换改善。它不依赖模型，不根据已知最优或隐藏答案调参；90%资格须用匹配上界另行核验。显式`--initial-solution-root`可固定同一基线做对照。

## 运行

```bash
python -B -X utf8 src/main.py --config configs/config.example.toml --dry-run
python -B -X utf8 src/main.py --task scheduling --config configs/submission.toml --env-file .env --data-root data/local/official --out-dir outputs/current
python -B -X utf8 src/main.py --mode baseline --config configs/submission.toml --data-root data/examples --out-dir outputs/baseline
python -B -X utf8 scripts/verify_adaptive_run.py outputs/current --data-root data/local/official
python -B -X utf8 -m unittest discover -s tests -v
```

`.env` 中的认证信息不进入报告或镜像。`run.sh --task all --test` 为比赛入口，真实模型会消耗额度。每例最多 3 轮、10 次模型、9 次工具、36 次环境评价、180 秒，单请求最多 90 秒、输出 8,192 Token。提交配置按每例 12 万、单次运行 120 万 Token 做本地预算管理。预算不足时优先让模型明确收尾，仍不够则保留有效解并报告未完成。

按近期响应耗时预留查询后的明确提交；基线通过约束检查即保存到两个比赛目录，准备阶段或首次模型失败也保留有效答案。单请求采用总时限，截止时终止本地传输进程。反思未完成标为partial，reflection_execution另记执行状态。B05运行记录的initial_score/final_score为F/U，initial_value/final_value为原始F。输出JSON格式仍只含results。

运行开始冻结run_manifest.json中的预定样例；独立核验拒绝空结果、重复和漏测。实验子集以冻结清单为准；没有清单的旧运行可显式传入`--cases case1.json case2.json`，并同时指定原始数据目录。

## 输入输出与边界

输入仅需`P`矩阵和`v`向量。每个资源恰好指派一个目标，目标ID从1开始。输出`norethink/`和`rethink/`中的同名JSON，只含`results`。

同一内核还支持受限表达式修复与场景离线复盘。这两类任务单独评价。提交配置默认使用输出目录的 `knowledge.sqlite3`，用 `--graph-db 路径` 可复用已有库，用 `--no-graph` 可关闭图谱。新输出目录默认为空库，公开回放须先导入。切换数据集前请确认是否希望共享历史。

### 场景包与离线验证

[岚序关场景报告](data/battlefield_command/B05_方案/B05_红蓝对抗场景描述报告.md)对应 [10 个用例](data/battlefield_command/B05_方案/B05_Scene)，双策略交叉回放共 20 场、160 回合。[公共信标的 4 个用例](data/beacon_race/B05_方案/B05_Scene)仍用于原有实验。两套数据有同名文件，请分别指定输入、输出目录。

在仓库根目录执行以下 PowerShell 命令即可检查岚序关数据、生成回放并导入独立图谱，全程无需模型调用。

```powershell
$env:PYTHONPATH = "$PWD/src"
$scenes = "data/battlefield_command/B05_方案/B05_Scene"
python -B -X utf8 src/main.py --check-only --data-root $scenes --out-dir outputs/battlefield_check
python -B -X utf8 -m b05_reflection.scenarios.simulate $scenes --output outputs/battlefield_replays.json
python -B -X utf8 -m b05_reflection.memory --db outputs/battlefield_graph.sqlite ingest outputs/battlefield_replays.json
python -B -X utf8 -m unittest discover -s tests -p test_battlefield_scenario.py
```

官方基线门槛为有限时间参考最优的90%。低于门槛会通过λ折减效果分；价值比例、相对上界比例及本地λ不能冒充官方成绩。大模型反思实际作用仍需独立验证，工程跑通不等于官方验收。

## 文件

- `src/`：当前运行代码。
- `tests/`：当前功能测试。
- `experiments/run_actions_stress.py`：固定六例真实模型实验。
- `scripts/`：独立计分、上下文/动作审计及基线证明检查。
- `data/`：示例、冻结六例和自包含的公开核验数据。
- `docs/reports/v0.9.1/`：阶段结果、来源说明与完整压缩实验记录。
- `outputs/`：运行时生成，不进入Git。

[运行细节](docs/agent-runtime.md) · [赛题边界](docs/requirements.md) · [迁移接口](docs/adaptive-reflection.md)
