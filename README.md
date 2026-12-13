# B05 Reflection

当前版本 **v0.9.2**：三份贪心参考与固定强基线、输入独立的数学上界F/U、双向边际分析、显式候选试验/合并/提交、完整跨轮记忆。底层仍是退回与指派，开放9个确定性接口；模型不能运行任意代码，缺失能力只登记。

[实验报告与完整记录](docs/reports/v0.9.1/README.md) · [阶段报告](阶段报告.md)

2026-12-13完成六项评审修复：提前保存有效基线、请求总时限、按验收策略选择候选、区分反思未完成、独立约束核验和样例完整性核验。[逐项方案与验证](docs/review-fixes.md)。

当前六份完成记录相对强基线：小联合陷阱161→176，大联合陷阱1610→1760，另四例保持已达最优的基线。平均F/U为96.4441%→99.2724%，增加2.8283个百分点；离线核验六例最终均达精确最优。F/U是本地质量下界，U不保证可达。

该汇总来自v0.9实验，保留主实验完成的四例，仅原未完成的两例采用最终工程复测；不是一次同版本全量重跑。所有失败和两次工程复测均保留，不按最高分挑选。当前77项测试、保存六例的独立核验及10例公开上界证书复核通过。构造数据上的收益不等于跨任务稳定优势，真实模型最大仅测到48×48。

## 流程

三份贪心与最终强基线、固定上界 → 模型解构任务 → 比较加入增量/撤出减量并提出假设 → 显式工具试验 → 合并候选并重评 → 模型提交已验证最高分 → 对比最初基线与上界 → 必要时进入下一轮，最多3轮。

首次分析即提供完整P/v、三种排序规则/实际顺序/完整方案及最终基线。完整计划、工具结果、候选和任务模型版本跨轮保留，轮次用引用避免重复复制。评分只返回F/U及差距，具体边际数据由模型指定参数查询。冲突、错误数值前提与非法参数整批拒绝，未提交候选不会自动接管。

默认基线取三种固定贪心排序中的最好起点，再运行两遍单移动/交换改善。它不依赖模型，不根据已知最优或隐藏答案调参；90%资格须用匹配上界另行核验。显式`--initial-solution-root`可固定同一基线做对照。

## 运行

```bash
python -B -X utf8 src/main.py --config configs/config.example.toml --dry-run
python -B -X utf8 src/main.py --task scheduling --config configs/submission.toml --env-file .env --data-root data/local/official --out-dir outputs/current
python -B -X utf8 src/main.py --mode baseline --config configs/submission.toml --data-root data/examples --out-dir outputs/baseline
python -B -X utf8 scripts/verify_adaptive_run.py outputs/current --data-root data/local/official
python -B -X utf8 -m unittest discover -s tests -v
```

`.env`中的认证信息不进入报告或镜像。`run.sh --task all --test`为比赛入口。默认最多3轮、10次模型、9次工具、36次环境评价、每例180秒；输出上限8192 Token、单请求90秒；一次反思可包含多次模型调用。

按近期响应耗时预留查询后的明确提交；基线通过约束检查即保存到两个比赛目录，准备阶段或首次模型失败也保留有效答案。单请求采用总时限，截止时终止本地传输进程。反思未完成标为partial，reflection_execution另记执行状态。B05运行记录的initial_score/final_score为F/U，initial_value/final_value为原始F。输出JSON格式仍只含results。

运行开始冻结run_manifest.json中的预定样例；独立核验拒绝空结果、重复和漏测。实验子集以冻结清单为准；没有清单的旧运行可显式传入`--cases case1.json case2.json`，并同时指定原始数据目录。

## 输入输出与边界

输入仅需`P`矩阵和`v`向量。每个资源恰好指派一个目标，目标ID从1开始。输出`norethink/`和`rethink/`中的同名JSON，只含`results`。

同一内核还支持受限表达式修复，证明生命周期可复用；新的任务仍需自行提供候选格式、动作、约束及可靠评价器。知识图谱尚未接入。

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
