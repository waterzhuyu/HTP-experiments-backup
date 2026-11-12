# 初始化对照：8组单seed快速验证完成

两城各G-only/U-only × 随机冻结底座/预训练底座的pattern投影初始化，均TRAIN1024、128优化步、seed42。G64、U256。相同数据字节、任务分配、参数数、评估目标/索引及关键共享函数AST已逐项验证；每组完整报告保留8个生成指标、物理分布、耗时和分类指标，不以汇总分数替代原始结果。

| 城市 | 任务 | 控制 | NLL（预训练随机新词baseline → control） | G综合错误E相对变化 / U macro-F1差 | 实际运行Git |
| --- | --- | --- | --- | --- | --- |
| chengdu | G | random_base | 1.409943 → 3.275168 | +1.80% | `346575441b77cde5b1278132880db04d38be260d` |
| chengdu | G | projected_patterns | 1.409943 → 1.359638 | +1.90% | `877241872c320d8fc4b59e5ea71b994210473702` |
| chengdu | U | random_base | 0.198445 → 0.215300 | +0.000pp | `510129cd033397a2593bd9bf50491be6160c2421` |
| chengdu | U | projected_patterns | 0.198445 → 0.230302 | +0.000pp | `9e5c2b775b7e093537624dca4bf70f2756245021` |
| porto | G | random_base | 1.177353 → 2.706276 | -8.95% | `5af7efe922c8e3f7d661e33e0cfcf32b2bd4d779` |
| porto | G | projected_patterns | 1.177353 → 1.110915 | +1.84% | `22750330f74d49159d48a6ffca065ef7762cb0ef` |
| porto | U | random_base | 0.527567 → 0.613654 | +6.149pp | `c830bbae0987c233a3019216daccf1cab960a0f6` |
| porto | U | projected_patterns | 0.527567 → 0.535548 | -4.025pp | `c830bbae0987c233a3019216daccf1cab960a0f6` |

## 观测与边界

- G：随机底座Chengdu的E略差、Porto改善，但两城NLL都显著升高；投影初始化两城NLL改善、E均变差。PR距离等单项与E也有方向不同的情况。不能根据单一指标选出普遍赢家。
- U：Chengdu四个版本均为多数类macro-F1=0.428571。Porto随机冻结底座F1比当前预训练基准高6.149pp，投影初始化低4.025pp并退化为多数类；Acc/balanced Acc与F1的方向并不一致。
- 在给定完整route、硬语法、有限标签和128步LoRA适应的这个pilot中，未观察到预训练底座或投影pattern新词的一致优势。不能扩展为“预训练无用”或“随机从头训练优于LLM”。随机底座同样被冻结，仅训练LoRA和新词行；并未充分训练随机Transformer。
- 投影控制只改变480个pattern行，使用冻结RQ codebook的共享Gaussian投影并按每层RMS缩放；幅值分布也随之改变，不是纯语义关系控制。全部为单seed探索，没有统计显著性主张，也没有事后修改质量门槛。
- 下一步执行已预定的条件联合打乱和同位置连续输入配对。保留所有负结果，不追加轮次/seed来追求正结果。

具体方法、强制12项变更表、loss和所有默认参数见每组control报告与docs/llm_control_method.md。原HTP未复现（按用户要求跳过），这些结果不是对原论文的复现或超越声明。
