# E5 完整 SFT 独立核验组件记录

实现提交 `708726955e0618164da99e4fad3a3496c15ec5cd`，98项相关测试13.12秒通过，CLI帮助19行成功，uv frozen 96包检查通过。无实际E5完整RQ/SFT产物，未执行生产终态、不新增运行卡，E5实验组保持实现中/未检验。

新增独立E5来源与完整终态：调用者显式指定city/task/RQ/rule/rules config/paired protocol，重新派生所有来源/配置/预算；实际两轮所有轨迹ID/样本索引/监督token分母/LR和尾批，全部checkpoint SHA/contract，最终adapter逐tensor等于epoch2。重新构造CPU模型，核对optimizer实际参数形状/配置和scheduler、LoraConfig/tokenizer语义，保持FP32 adapter精确加载且全冻结；合成forward/cache验证无真实trip输入。详见[12项具体方法](../docs/stage3_e5_sft_verification_protocol.md)。

测试用真实tiny-Qwen合成两轮65样本、每轮64+1尾批，产物经来源读取器和终态函数消费。完整RQ/任务认证、城市数量、1.7B构造由夹具替代，CUDA RNG字节亦合成；只证明组件行为，不能证明真实全量/GPU工程或科学结论。前期checkpoint仅SHA/metadata，最后payload真实检查；不宣称full resume。

08:19+08实查7队列argv/cwd/源码SHA正常，启动数仍encoding2/tasks6/其他0，GPU0本项目、其余外部忙卡，0/8空闲。ChE3c完成13/100epoch、3500更新，epoch14覆盖432128条。epoch13 checkpoint仍是最新，路径/manifestSHA/大小与08:06核验一致，内容SHA沿用前一报告而未重复读取。证据[实时快照](stage3_e5_sft_verification_runtime_snapshot.json)。

Notion E5组/原方案/执行页已同步；看板18组+23运行=41唯一ID，无重复/未分页项，21已完成工程/数据、1工程失败、1全量训练运行，正式H2/E5结论0。15分钟监控ACTIVE，没有重启旧HTP复现或重复完成的准备。

后续接E5生成/目的地/GPS评价，须消费自己的passed SFT终态；实际模型/任务/SFT、科学阶段二配置/公平预算/数值判据以及其余阶段三/四仍需完成。

