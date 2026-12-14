# GSM8K 数学复查与算术核验

模型先回答数学应用题，再复查自己的算式和答案。程序用有理数重算复查稿里的四则算式，若得到的整数与模型填写的数值不同，就用计算结果替换答案。核验不增加模型调用，无法解析的算式保留原回答。

这个独立实验只涉及 GSM8K，不改变项目主程序、默认配置或依赖。[相关论文与实验设计](research.md)

## 实验结果

两种方法共用每题的同一份复查回答，仅比较是否执行算术核验。两批共 400 道题，核验后净增加 16 道正确答案，准确率提高 4.0 个百分点。

|批次|模型复查|复查后核验|修对|改错|
|---|---:|---:|---:|---:|
|A|182/200|191/200|10|1|
|B|185/200|192/200|7|0|
|合计|367/400（91.75%）|383/400（95.75%）|17|1|

两种方法都答对 366 题，都答错 16 题。双侧精确 McNemar 检验 p = 0.000145。每题仅采样一次，统计结果未涵盖同一模型多次生成的波动。

核验器接受包含十进制数、括号和四则运算的单个算式。400 条记录中，242 条重算一致，139 条跳过，19 条替换了数值。替换后 17 条修对、1 条改错、1 条仍错。核验器不能判断算式是否符合题意。例如 A 批第 150 题原答案 4 正确，按模型的算式重算却得到 −4。这是外部计算带来的系统表现变化，不能据此认定模型自身的反思能力增强。

## 离线复核

用 Python 3.11 或更新版本，在本目录执行以下命令，无需联网、密钥或第三方依赖。

~~~sh
python -B -X utf8 -m unittest discover -s . -p test_arithmetic.py
python -B -X utf8 verify.py
~~~

- arithmetic.py 实现算式解析和数值核验。verify.py 校验文件摘要、抽样顺序及配对结果。
- fixtures.jsonl 每行保存批次、从零开始的题号、参考值、复查数值、可重算的算式及原始回复的 SHA-256。无法重算的算式置空。B 批有一条无法解析的复查回复，两组均按错题计。精简记录可复算分数，不能还原全部原文或独立审查所有跳过原因。
- settings.json 保存题库摘要、生成参数及提示词。模型为 deepseek-flash，温度 0.6，输出上限 256 Token。将题目接在 task 后作首轮输入，再将模型首答和 review 指令追加到同一对话中请求复查。参考答案仅用于离线评分。

[官方 GSM8K 测试集](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl) 共 1,319 题。使用 20261213 到 20261216 四个种子，依次从剩余题号中抽取 30、200、200、200 题。前两批用于探索和开发，排除在上表之外。后两批作为 A、B，题号互不重复。

## 从题库重新采集或从已有记录重建

下载 [GSM8K test.jsonl](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl)，保持原始字节。以下命令在本目录运行，请将示例路径换成自己的路径。

~~~sh
python -B -X utf8 experiment.py /path/to/test.jsonl /path/to/new.jsonl --collect /path/to/calls.jsonl
~~~

采集会请求输入 DeepSeek 密钥并产生费用。默认 400 题各请求首答和复查一次，共 800 次。使用相同调用日志可在中断后继续，每次新实验请另选日志路径。采集只运行本文的两阶段流程，历史上用于比较的其他实验分支不参与评分。随机生成无法保证相同分数。输出文件不得已存在。请勿提交本地密钥、原始调用日志或题库。

已有日志时可完全离线重建，支持一个合并日志或多个分批日志。每条复查记录包含 id、stage（review）、model 和 raw。程序检查题库摘要、模型标识和样本完整性，拒绝重复复查记录。

~~~sh
python -B -X utf8 experiment.py /path/to/test.jsonl /path/to/rebuilt.jsonl --replay /path/to/calls.jsonl
python -B -X utf8 -m unittest discover -s . -v
~~~

本次使用两批原始日志重建，结果与 fixtures.jsonl 逐字节一致。采集与断点续跑通过模拟请求测试。
