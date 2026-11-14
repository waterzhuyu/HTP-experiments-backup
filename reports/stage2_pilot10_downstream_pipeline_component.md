# Pilot10 下游调度组件及等待队列

实现 `3460a0629d830f46462aea5e39c09d26c1ed82fc`；记录时间 2026-11-14T09:51:54.789983+00:00。166项测试36.56秒通过，14条既有Transformer优化提示，CLI帮助通过。详细方法/12项差异/完整命令见 `docs/stage2_pilot10_downstream_pipeline.md`；测试真实CPU边界与替代范围见JSON，非1.7B/CUDA生产结果。

`queue_stage2_pilot10_downstream_20261114_attempt1` 已启动等待：uv1624317/python1624321，实际argv/cwd/父进程/start_ticks核验，89源码/配置SHA一致，66阶段（36GPU/30CPU）、0派发。原tokenizer队列和CPU恢复队列继续拥有原任务；无重复、重试、resume、TEST或全量派发。GPU共享逐卡锁与两次worker空闲复查；CPU共享槽，最多各1worker。只有原CPU队列各任务六个同源成功receipt且实际worker退出才放行工程，随后freshseed42两轮10%SFT→CPU终态→selectedVAL raw→GPS/目的地评价。任何新失败/孤儿/未知残留停止。

2026-11-14T09:50:15.132079+00:00 Porto E3-c 13/100epoch、360updates，最新checkpoint SHA通过（未tensor重载/resume）；Chengdu E3-c已100epoch并passedCPU终态，当前编码 {"train": {"status": "running", "expected": 51653, "samples": 43008, "chunks": 21}}。0/8GPU空闲。新组件/等待队列不新增实验卡；无生产SFT/VAL/LLM/GPS质量结论。

监控修正训练liveness：仅匹配stage2_pilot10_train真实--output；编码消费者的--tokenizer引用不再被记作已完成训练仍存活。未修改运行中的训练/CPU队列/编码或已认证源码。

后续：维持三队列；阶段三四10%来源适配、阶段二选择及实际token公平预算/数值gate仍待实施。
