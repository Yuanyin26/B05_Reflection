# 大模型自我纠错研究与本实验的关系

本实验考察一个具体问题：模型已经复查过小学数学应用题时，再对算式进行精确计算，能纠正多少错误，又会引入多少错误？以下工作提供了评测和设计思路。这里没有复现这些论文的训练过程，也未将其报告的分数与本实验混合。

|论文|主要发现或方法|与本实验的关系|
|---|---|---|
|[Confidence v.s. Critique](https://aclanthology.org/2025.acl-long.203/) · ACL 2025|区分保留正确答案与修正错误答案的能力。|按题保留四类正误变化。本实验的前后节点是模型复查稿与程序核验结果。|
|[Can LLMs Correct Themselves?](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ec07904adc847a45f53dceb44078f8f0-Abstract-Datasets_and_Benchmarks_Track.html) · NeurIPS 2025|CorrectBench 比较内在纠错、外部反馈和训练方法，也关注效率。|复用同一份回答，控制额外采样的影响。|
|[ReVISE](https://proceedings.mlr.press/v267/lee25ab.html) · ICML 2025|用课程式偏好学习分别训练自我验证和修正。|本实验通过程序验证算术，不训练模型。|
|[Check Your Work](https://aclanthology.org/2026.acl-long.759/) · ACL 2026|把自由文本反馈拆成可定位的检查项。|这里只检查算式与数值是否一致，没有实现清单加权。|
|[Self-Reflective Generation at Test Time](https://aclanthology.org/2026.acl-long.465/) · ACL 2026|利用生成阶段的不确定性定位反思时机。|本实验只读取生成完成后的文本，未访问模型内部状态。|

## 为什么要单独统计改错

原本正确的 367 题中有 366 题保持正确，原本错误的 33 题中有 17 题得到修复。单看最终准确率无法体现两类变化。核验器只在 19 题上更换了数值，19 题并非全部获益。

## 开发阶段的对照

在用于探索的 200 题上，首答、独立重答和复查分别答对 174、177、183 题。复查相对独立重答多答对 6 题，双侧精确 McNemar 检验 p = 0.238。该比较不足以证明复查稳定优于独立重答。后续实验固定模型复查稿，只比较算术核验的增量，详见[方法和结果](README.md)。
