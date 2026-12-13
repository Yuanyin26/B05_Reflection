# v0.9.2 评审修复记录

2026-12-13。六项问题均已修复；保留现有基线构造、F/U评分、工具计算职责和最多三轮的流程设置。本次验证使用脚本模型与本地HTTP服务，没有新增付费模型请求。

| 问题 | 解决方案 | 验证结果 |
| --- | --- | --- |
| 基线等到反思结束才保存；准备阶段超时丢失初始解 | 约束检查通过立即原子写入两类比赛输出；控制器先保留初始解，再准备描述/上界和评价 | 准备阶段、首次模型调用分别注入中断，输出均保留；准备超时返回partial及合法初始解，评价未完成时为null；非法初始解不发布 |
| socket超时被持续小流量响应绕过 | 固定HTTP传输放入可终止进程，以请求总时限执行；超时/中断杀掉并回收，凭证走stdin | 持续缓慢返回响应头、正文两种情况均在0.5秒预算触发截止，调用含清理小于1.2秒，进程/管道回收；UTF-8、禁止重定向、脱敏、usage及4MiB上限验证通过 |
| 最高分候选可能被验收策略拒绝，进而挡住合法方案 | 相对当前已提交解调用adapter.assess，仅在通过策略的候选中比较分数；所有试验仍保留，新增assessment_from_current供模型查看 | 9.9分起点下，64分因概率降幅不合格；49分合法修订可明确提交。被拒绝的高分试验不阻止停止，也不能强制提交 |
| 零模型反思调用仍报告成功 | 独立记录reflection_execution；未完成反思或预算中断标partial、CLI非零退出，不计入succeeded | 1.5秒预算下无模型调用，保底输出有效且状态为partial/skipped；纯基线模式正常成功 |
| 独立核验只重算分数，不检查固定指派等约束 | 从原始输入独立验证硬约束；复核每次接受方案的max_probability_drop和提交链 | 原始分数/来源一致但违反固定指派或概率降幅的记录被拒绝；探索池中的未接受试验不会误判为接受策略违规 |
| 空报告、重复或漏报样例可能通过核验 | 运行开始冻结预定样例；核验非空、唯一及集合一致性；子集需冻结清单或显式声明 | 空/重复/漏报均失败；正常单例实验通过；显式子集须与已有清单一致；越界样例路径拒绝 |

修改位置：[runner](../src/b05_reflection/adaptive_runner.py)、[controller](../src/b05_reflection/reflection/adaptive/core.py)、[agent](../src/b05_reflection/reflection/adaptive/agent.py)、[HTTP客户端](../src/b05_reflection/llm.py)、[传输进程](../src/b05_reflection/_http_transport.py)、[独立核验器](../scripts/verify_adaptive_run.py)。

## 核验

- 全量测试77/77通过，14.921秒；新增13项回归测试，包含真实本地HTTP及Bash入口兼容检查。
- 解压原有records.zip至临时目录后，由当前核验器复核历史六例，6/6通过，F分别保持291→291、4656→4656、325.6→325.6、3256→3256、161→176、1610→1760。原始压缩包未修改。
- 10例公开上界证书经105位独立计算复核通过，没有更改数学上界或冻结数据。
- 合法候选选择的修复通过可重现的小问题验证；没有宣称真实模型的收益或稳定性因本次工程修复而提高。

```bash
python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 scripts/verify_optimality_bounds.py
python -B -X utf8 scripts/verify_adaptive_run.py outputs/current --data-root data/local/official
```

正常运行按run_manifest.json核验；固定六例实验按provenance/manifest.json中的planned_cases核验。只有旧运行缺少冻结清单且确为子集时才需显式声明：

```bash
python -B -X utf8 scripts/verify_adaptive_run.py outputs/subset --data-root data/local/official --cases case1.json case2.json
```

核验通过说明结果、约束、来源和记录一致；反思是否完成由运行状态及reflection_execution单独表示。中断时本地进程清理及文件落盘仍有操作系统开销；终止本地请求不能保证网关撤销远端已开始的生成或计费。
