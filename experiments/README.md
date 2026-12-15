# 实验

[提交版消融实验](../docs/reports/ablation-20261214/README.md)比较最近一次反馈、关闭主动工具、无图谱反思和图谱反思，另复核固定搜索和首次调用。[运行与核验](reflection_abc/README.md)。

[反思对照实验](reflection_abc/README.md)比较独立采样、最近反馈与完整反思。[2026-12-14 报告](../docs/reports/abc-20261214/README.md)收录逐题成绩、覆盖情况、计算量和 Token 分析。

```bash
python -B -X utf8 experiments/run_actions_stress.py --out-dir outputs/new-run
python -B -X utf8 scripts/analyze_actions_stress.py outputs/new-run
```

第一条调用真实模型；必须通过环境变量或本地.env配置访问。使用新输出目录，每例只运行一次。默认使用当前强基线，最多3轮，案例之间隔离记忆。`--cases scene3_4_5_4.json`可只跑指定例，`--baseline-source frozen`显式使用历史纯贪心作机制诊断。

历史对照可选，干净克隆不需要旧outputs。如需与保留的最佳记录比较，加`--compare-to docs/reports/v0.9.1`；该记录为完成性汇总，来源分列，不是同版本单次全量运行。输入、基线、生成和预算一致性分别报告，反思提升始终对照本次初始解。

模型看到完整P/v、三种贪心规则/完整方案、最终基线及输入独立生成的标量U。评分为F/U，另存原始F；U不保证可达。既有最优见证、证书权重和旧成绩不输入模型。

工具只核算明确请求的数据和方案，不做自动搜索或执行任意代码。分析脚本独立检查上界、F、F/U、边际、合并、历史引用、显式提交及原语重放；公开核验数据位于data/reference，源码随新运行冻结。

[已保留的实验报告与完整记录](../docs/reports/v0.9.1/README.md)。
