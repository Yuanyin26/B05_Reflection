# B05 Reflection

v0.10.0 将 B05 的默认基线改为大模型调度智能体。它读取 P/v，提出策略，按需调用工具并明确提交第一份指派。反思从同一份指派开始，沿用原有的精确评分、验收和 SQLite 经验图谱。

[本版验证与逐题结果](docs/reports/agent-20261215/README.md) · [运行逻辑](docs/agent-runtime.md) · [交付要求](docs/requirements.md)

[37 题四组消融实验](docs/reports/ablation-20261214/README.md) · [图谱使用与收尾验证](docs/reports/closing-20261214/README.md) · [早期 A/B/C 对照](docs/reports/abc-20261214/README.md) · [旧版六例记录](docs/reports/v0.9.1/README.md) · [阶段报告](阶段报告.md) · [工程修复](docs/review-fixes.md)

**本地实测**　10 道公开调度题分组运行，计入两道故障题的复测后，平均 F/U 从 94.6401% 升至 94.8481%，2 题改善，8 题持平。12 月 14 日的[旧实验](docs/reports/ablation-20261214/cases.csv)使用确定性强基线，公开十题的反思前后都为 98.6909%。本次更换提高了模型对初始决策的参与度，绝对质量仍低于旧记录。以上都是本地指标。

## 流程

1. 初始决策借鉴 [ReAct](https://react-lm.github.io/) 的行动与观察循环。模型可直接交出完整指派，也可用 `dispatch_by_keys` 自定资源排序、目标优先级和部分固定指派。工具只执行一次规则，模型看过结果后还须提交。
2. 程序验证方案并立即写入两个答案目录。反思接收初始解、任务拆解、生成规则、假设、实测价值 F、固定上界 U 和差距。
3. 模型按需试算加入与撤出的边际变化、联合修改和合并。程序复核明确提交的方案，只把验证通过且严格改善的方案写入 `rethink`。最多三轮。

模型可见完整 v。P 超过 4,096 格时先显示最多 16×16 的窗口，其他单元按原编号查询。批量执行和评分始终使用完整矩阵。旧三种贪心与局部搜索仅保留作离线研究。显式导入 `--initial-solution-root` 可冻结起点做对照。

## 运行

```bash
python -B -X utf8 src/main.py --config configs/config.example.toml --dry-run
python -B -X utf8 src/main.py --task scheduling --config configs/submission.toml --env-file .env --data-root data/local/official --out-dir outputs/current
python -B -X utf8 src/main.py --mode baseline --config configs/submission.toml --env-file .env --data-root data/examples --out-dir outputs/baseline
python -B -X utf8 scripts/verify_adaptive_run.py outputs/current --data-root data/local/official
python -B -X utf8 -m unittest discover -s tests -v
```

`.env` 中的认证信息不进入报告或镜像。`run.sh --task all --test` 为比赛入口，真实模型会消耗额度。每例最多 3 轮、10 次模型、9 次工具、36 次环境评价、180 秒，单请求最多 90 秒、输出 8,192 Token。提交配置按每例 12 万、单次运行 120 万 Token 做本地预算管理。预算不足时优先让模型明确收尾，仍不够则保留有效解并报告未完成。

原始 P/v 的 `--mode baseline` 也需要模型。模型首次决策失败且未提交时，该题标记失败，不用求解器接管。反思中断保留已验证的答案并标记 `partial`。B05 的 `initial_score/final_score` 为 F/U，`initial_value/final_value` 为原始 F。

## 打包和接口检查

```bash
python scripts/package_submission.py --team "队伍名称"
bash run.sh --task B05 --test --out-dir /output
```

第一行按运行文件清单生成源码 ZIP，替换队名后即可使用。第二行由平台在镜像内执行，数据由 `DATA_ROOT` 指向只读的 `/input`，网关由平台注入。容器不需要 .env。普通 `--test` 将诊断和图谱存放在临时目录，输出挂载只写两套答案。若需本地复查，可保留独立审计目录。

```bash
bash run.sh --task B05 --test --env-file .env --data-root data/local/official --out-dir outputs/answers --audit-dir outputs/audit
python scripts/verify_adaptive_run.py outputs/audit --data-root data/local/official --answers-root outputs/answers
```

运行开始冻结run_manifest.json中的预定样例；独立核验拒绝空结果、重复和漏测。实验子集以冻结清单为准；没有清单的旧运行可显式传入`--cases case1.json case2.json`，并同时指定原始数据目录。

## 输入输出与边界

输入仅需`P`矩阵和`v`向量。每个资源恰好指派一个目标，目标ID从1开始。输出`norethink/`和`rethink/`中的同名JSON，只含`results`。

同一内核还支持受限表达式修复与场景离线复盘。这两类任务单独评价。本地实验默认使用审计目录中的 `knowledge.sqlite3`，用 `--graph-db 路径` 可复用已有库，用 `--no-graph` 可关闭图谱。新目录默认为空库，公开回放须先导入。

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
