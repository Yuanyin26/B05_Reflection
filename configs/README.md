# 配置

`run.sh` 默认读取 `submission.toml`。每例最多 3 轮、10 次模型、9 次工具、36 次环境调用、180 秒。温度为 0，单次输出上限 8,192 Token，请求时限 90 秒。

反思配置中 `max_case_tokens` 为 120,000，`max_batch_tokens` 为 1,200,000。后者只在本次运行内共享，重启不会续算。调用前按输入序列化字节数和输出上限等保守预留，事后按接口回执结算，缺少回执时保留预留额。这些是本地限额，计费以服务商为准。

`knowledge_graph = true` 开启图谱。默认在输出目录使用 `knowledge.sqlite3`。可用 `--graph-db` 指定已有库，也可用 `--no-graph` 关闭。基线模式和预演不写入图谱。详见[收尾验证](../docs/reports/closing-20261214/README.md)。

v0.9的正式配置允许连续3轮无改善；有未解决的上界差距及剩余预算时继续下一轮。其他示例可配置较早停止。B05运行时score已改为F/U，原始F存于metrics.objective_value与initial_value/final_value；target_score也按归一化质量解释。

`config.example.toml`使用本地P/v示例；`adaptive.example.toml`使用混合任务示例。模型地址、名称、密钥与供应商开关来自环境或显式`--env-file`，不写入TOML。

优先级：CLI > 非空进程环境 > 显式env文件 > TOML > 默认。相对路径以配置文件所在目录为基准。输入与输出不得重叠。

旧诊断配置随源码归档，不作为当前入口。`.env.example`不含真实Key，`.env`不进入镜像和报告。
