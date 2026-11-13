# E5 两任务全量语料与独立终态组件

实现提交 `b480d4c69b2cef8010af005725c47934c2d5701a`；原表 **E5 切分**。新增given_route/destination全量任务构建器、E5任务来源读取器及独立终态CLI，71项相关测试全部通过（43.36秒），两个CLI帮助已检查。具体方法和示意命令见 [stage3_e5_task_corpus_protocol.md](../docs/stage3_e5_task_corpus_protocol.md)。

只接受自己的完整100epoch E5模型和对应实际编码；given_route保留原公开条件但不读取旧answer，使用多tuple E5答案；destination先从独立prefix80编码建prompt，再按ID关联独立road label，禁止完整description/终点GPS入prompt，保留全部匹配失败和未见类别。保持阶段二词表/提示词/显式assistant监督边界；真实token计数、完整ID、每1024行+尾片、来源/输出SHA检查，不截断或丢行。

独立终态由调用者显式提供期望模型/规则/协议，从原Qwen base重建tokenizer、逐行重建全部三split的任务文本/token/边界和统计。测试验证真实原尺寸CPU RQ+实际Qwen tokenizer，2任务×2布局的合成三分区流程、标签扰动不改prefix、空匹配保留、2048+3尾片及重算SHA之后的prompt/token/ID/摘要/词表/模型损坏拒绝。合成完整模型来源和label reader由夹具替代，不是实际百轮/全量科学运行；不重算RQ/FMM，也没有LLM/GPS质量结果。本轮无新实验运行卡。

资源快照 2026-11-13T23:44:20.344687+00:00：0/8空闲，7个现有队列真实argv/cwd/源码SHA全部通过，启动数2/0/0/0/6/0/0不变。ChE3c完整TRAIN516534已完成12/100epoch，3190更新，epoch13处理中；本轮实际进程和进度继续前进，没有新SFT/生成产物。epoch12 checkpoint的上轮校验见 reports/stage3_e5_encoding_runtime_snapshot.json，本轮未重复该检查。

Notion E5组/原方案/执行页已同步，完整两视图18组+23运行=41唯一ID，无重复（21完成工程/数据、1工程失败、1训练运行），H2/E5正式结论0。15分钟监控已更新；下一步E5 SFT/生成/GPS评价接入，正式比较仍需阶段二配置和公平预算/数值判据；其余阶段三/四保留完整范围。
