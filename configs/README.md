# 配置

`submission.toml`为run.sh默认配置：最多3轮、10次模型/9次工具/36次环境调用，每例180秒；生成温度0、上限8192 Token、请求90秒。

v0.9的正式配置允许连续3轮无改善；有未解决的上界差距及剩余预算时继续下一轮。其他示例可配置较早停止。B05运行时score已改为F/U，原始F存于metrics.objective_value与initial_value/final_value；target_score也按归一化质量解释。

`config.example.toml`使用本地P/v示例；`adaptive.example.toml`使用混合任务示例。模型地址、名称、密钥与供应商开关来自环境或显式`--env-file`，不写入TOML。

优先级：CLI > 非空进程环境 > 显式env文件 > TOML > 默认。相对路径以配置文件所在目录为基准。输入与输出不得重叠。

旧诊断配置随源码归档，不作为当前入口。`.env.example`不含真实Key，`.env`不进入镜像和报告。
