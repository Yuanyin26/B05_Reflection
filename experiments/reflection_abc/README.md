# 反思对照实验

## 交付版本的图谱和工具消融

[完整消融结果](../../docs/reports/ablation-20261214/README.md)使用提交版温度 0。B 只看最近一次反馈，E 关闭主动工具，C 使用无图谱反思，D 开启图谱。E 沿用 C 的控制器，原始记录位于 `no-probes/runs/<题名>/C.json.gz`。无反馈对照取 B 的第一次原始回复，有效候选与起点一起择优。失败时回到起点。它和下文的多次独立采样 A 口径不同。

先冻结全部 37 个输入、起点和上界。以 `design.json` 为本实验配置，`plan.json` 只用于复用旧脚本的准备阶段。每 5 道题为一批，最后一批 2 道。B 和 C 共用批次额度，D 和 E 各有自己的额度。每批每份额度 120 万 Token，每题每组 12 万。该上限按批次生效，不能当作完整对照的总消耗上限。图谱从 4 份公开信标回放开始，同一批内并行只读上一批快照。批末仅按预先固定的顺序发布 D 的已完成轮次，避免不同速度的工作线程改变检索结果。

从仓库根目录执行。下面两条命令需配置真实模型服务，**会产生多批付费请求**。同目录重新启动时保留已有组合，包括部分完成的结果。

```bash
python -B -X utf8 experiments/reflection_abc/ablation.py outputs/new-ablation --run --workers 8
python -B -X utf8 experiments/reflection_abc/no_probes.py outputs/new-ablation --run --workers 2
```

以下命令只读本地记录，分别复算、生成逐题浏览页和运行离线测试。将路径换为目标目录，本次实验在 `outputs/ablation-final`。

```bash
python -B -X utf8 experiments/reflection_abc/ablation_audit.py outputs/new-ablation
python -B -X utf8 experiments/reflection_abc/ablation_report.py outputs/new-ablation
python -B -X utf8 -m unittest discover -s experiments/reflection_abc
```

核验包括逐条评价、重放指派工具、提交和起点一致性、图谱来源、约束、模型参数、Token 及上界。每题的六遍追加固定搜索只作离线对照。生成的 `index.html` 应与 `views/` 放在同一目录。`cases.csv` 是宽表，`trials.csv` 每题每组一行，`calls.csv` 按模型请求，`evaluations.csv` 按去重候选。`interactions.json` 列出被接受的指派改动相对起点单独执行时的得分。

## 早期 A/B/C 对照

[2026-12-14 实验报告](../../docs/reports/abc-20261214/README.md) · [12 道补充题](../../data/synthetic/reflection-abc-v1/README.md)

所有命令从仓库根目录执行，使用项目 Python 环境。没有接入提交入口。三组共用固定模型、起点、工具和调用上限。A 每次从原始起点独立采样，B 看到最近一次回执及当前最优，C 使用项目自适应反思控制器。A、B 由宿主择优，C 要求模型显式提交。实验温度 0.4，选择种子 20261214。完整配对只包含同题三个成功结果，失败保底另行报告。

## 离线重算

已有本轮本地轨迹时，下列代码只读取本地记录并刷新派生输出。首个目录是初次尝试，第二个是保留原成功项的补跑目录。

```bash
python -B -X utf8 -m unittest discover -s experiments/reflection_abc
python -B -X utf8 experiments/reflection_abc/audit.py --snapshot outputs/abc-20261214/source --replay outputs/abc-20261214 outputs/abc-20261214-resume outputs/abc-20261214/window outputs/abc-20261214/compact
python -B -X utf8 experiments/reflection_abc/report.py outputs/abc-20261214 outputs/abc-20261214-resume
```

- `audit.py` 对照冻结版本核验输入、预算、A/B 反馈隔离、C 提交链、评分和上界。加 `--replay` 还会独立核算成功的指派工具请求，包含逐项撤出和加入的边际值。若源文件有变化，使用与计划匹配的源码重新核验。旧压力题采用已有最优证书并重算见证值，新增题重算动态规划与最小改动数。公开题额外的固定搜索只用于离线诊断。
- `report.py` 在首个目录生成逐题 `index.html`、`views/`、`cases.csv`、`attempts.csv`、`calls.csv` 和 `summary.json`。补跑复用的记录按哈希去重。原始请求、输出与工具记录压缩在每个批次的 `runs/<id>/<arm>.json.gz`。连通测试如存在只在总用量中单列。
- 若只有一次完整实验，核验那一个目录，再将它作为唯一参数传入 `report.py`。窗口目录可选，若存在则一并核验。只运行子集时，在同一计划下补齐后才能生成全量报告。

## 新实验

`run.py --prepare` 从公开压缩包和 data 下约定目录读取输入，冻结原题、基线、上界、预算、模型设置与源码。信标使用 `beacon_adapter.py` 将模拟器的历史对局转为已知对手行动的离线任务，`scripts/verify_beacon.py` 独立计分与求可达上界。该转换不代表在线决策。

```bash
python -B -X utf8 experiments/reflection_abc/run.py outputs/new-abc --prepare
```

**以下命令调用真实付费模型。** 通过环境变量或本地 .env 配置服务。每题每组最多 10 次模型调用。新实验与主程序共用单题限制，同一次启动的并发任务共享批次预算，重新启动时重新计数。建议先用 `--cases chain_02_6_5` 限制范围。重复执行 `--run` 会跳过已落盘的组合，包括中断项。

12 月 14 日的旧轨迹来自优化之前的版本。用 `--snapshot` 校验原始源码摘要，离线重算使用本地核验器，不导入输出目录中的 Python 代码。新对照实验禁用跨题图谱和记忆，并在超大题中为三组提供相同窗口。旧版先发完整大矩阵的记录只用于历史比较。

```bash
python -B -X utf8 experiments/reflection_abc/run.py outputs/new-abc --run --workers 3
```

仅检查中断项时执行 `python -B -X utf8 experiments/reflection_abc/resume.py outputs/new-abc`，不带 `--run-into` 不发请求。下列补跑和两种窗口均会产生额外调用，属于独立诊断，按需执行。第一条只替换未完成的非大矩阵项，另两条只对大矩阵改变提示中的视图，全量评分不变。

```bash
python -B -X utf8 experiments/reflection_abc/resume.py outputs/new-abc --scope small --run-into outputs/new-abc-resume --workers 4
python -B -X utf8 experiments/reflection_abc/window.py outputs/new-abc --workers 4
python -B -X utf8 experiments/reflection_abc/compact.py outputs/new-abc --workers 4
```

实验按实际输入与调用记录解释。模型响应随机，复现程序和数据不保证相同分数或用量。
