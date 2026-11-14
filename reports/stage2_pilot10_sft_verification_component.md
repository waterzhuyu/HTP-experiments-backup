# 10% SFT来源与CPU独立终态组件

实现Git `5f603e79c84fbe5991ea64037f156fa01c55eaad`，127项相关测试21.77秒通过、1条既有Transformer优化提示，CLI帮助通过。初轮38项11.18秒通过。无生产10% SFT/CPU终态，无新队列或实验卡。

显式city/variant/task/自己的100epoch10%模型/manifest/encoded/task/任务终态，以及目的地matching/labels。重新认证训练来源/源码Git、canonical两轮ID、实际token分母/LR/完整日志/全部checkpoint SHA与contract，最终adapter=epoch2。重新构造CPU固定1.7B、optimizer实际shape/配置/scheduler与LoraConfig/全部tokenizer语义，精确FP32 adapter加载、全冻结eval合成forward/cache。新require_terminal_verification消费门槛要求同来源passed CPU终态；仅source通过不能推理。

方法/12项差异/命令见 `docs/stage2_pilot10_sft_verification_protocol.md`，详细SHA/环境/测试与局限见同名JSON。tiny-Qwen CPU65行两轮64+1是真实产物消费，上游RQ/task/工程/城市/Git/1.7B构造是夹具；CUDA RNG人工字节不证明GPU恢复。两城真实人口数字的1616/1606步及500/1000/1500 checkpoint排程仅合成日志，无生产训练。前期checkpoint仅SHA/metadata，未独立训练或数值重放；无质量/公平预算/正式结论。10% VAL及其余阶段三/四仍待实施。

2026-11-14T06:28:06.483056+00:00 实查ChE3c pilot10 45/100epoch、1175updates；真实/proc argv/cwd/父进程及sourceSHA通过，队列仍1launch，0/8空闲。epoch45 checkpointSHA `ab32bd7f37adf7c29ada776bc20dde2beb992f4836955b7c6376f2654d6c6ea8`通过，仅SHA未tensor重载/resume。18+28=46唯一Notion ID，has_more=false。
