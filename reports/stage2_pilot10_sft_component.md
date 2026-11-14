# 10% SFT数据与训练入口组件记录

实现Git `9ab8a848d3923747db8ef90b89d313aa15a9801f`。74项测试15.26秒通过、1条既有Transformer优化提示，CLI帮助通过。仅组件验证，无生产10%预检、真实1.7B工程、SFT或终态；不新增运行卡/队列。

方法与12项差异表见 `docs/stage2_pilot10_sft_protocol.md`，命令/源SHA/预算/测试及局限见同名JSON。自己的100epoch10%模型/编码/语料/逐行终态，canonical ID→seed42+epoch，两轮选中TRAIN，micro2/有效64，尾批保留，实际answer+EOS监督token归一化。Ch1616/Po1606只是未来更新预算；工程2逻辑/3物理更新和step1回放通过后，从seed42独立初始化完整10% SFT。

真实tiny-Qwen CPU65行两轮、每轮64+1，实际消费Arrow并核对日志/token/LR/checkpoint；真实CPU RQ+Qwen tokenizer语料/独立终态接新reader仅3条合成trip，生产认证夹具替代。没有真实1.7B/CUDA或质量结论，无自动resume。自己的SFT来源/CPU终态、10% VAL和其余阶段三/四仍待实施。

2026-11-14T06:14:28.579032+00:00 /proc+c​wd+argv+父进程与nvidia-smi复核：ChE3c pilot10 40/100epoch、1060updates；队列仍1launch，0/8空闲，运行源码SHA一致。epoch40 checkpointSHA `049ea48b0271cd6f8372a61adfa74fc7dd5967e0ed8269e4fe2c89459f172597`与manifest一致，仅SHA未tensor重载/resume。历史两次attempt1失败保留，不是新故障。
