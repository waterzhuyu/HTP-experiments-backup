# Porto完整SFT：外部显存占用后OOM的独立重试

2026-11-13 23:26（Asia/Shanghai），原 `htp_porto_full_sft_1gpu_seed42` 确认failed，launcher exit1，原worker167450、全部launcher/torchrun及 `queue_porto_after_rq` 均已退出。日志最后进度218/16056，run.json最后10步记录为210；不是完整训练结果。启动时物理GPU2为1MiB/0util，通过已有锁和复查；外部PID169662于22:29加入。失败时OOM指出该进程占14.86GiB，剩余406.31MiB，本次请求642MiB。逻辑GPU0对应CUDA_VISIBLE_DEVICES=2的物理GPU2，不是Chengdu GPU0。源码6项SHA仍一致；Chengdu不重启。

原训练保存间隔500步，实际检查独立runtime没有checkpoint目录或adapter权重，因此本次不能声称从218步恢复。失败run、steps、launcher、完整日志和TensorBoard保留；4个证据文件SHA在原run目录的artifact_check.json固定。该文件的passed表示失败证据核验成功，不表示实验通过。失败记录单独加入Notion；0.990528GPU小时计入失败成本，不算正式成功预算。

唯一新尝试为 `htp_porto_full_sft_1gpu_seed42_retry1`，新配置 `configs/sft_porto_full_1gpu_seed42_retry1.json`，attempt `resource_retry1`，端口29696。新输出/runtime与原失败完全隔离，从同一Qwen3-1.7B基座重新开始；不传resume。保持原正式100epoch RQ和完整语料、TRAIN513770、2epoch/16056更新、micro2/accum32/global64、seed42、所有模型/损失/optimizer/scheduler/精度及500步保存设置。只改实验身份和运行时间/设备，不缩短为pilot、不改变采样顺序策略、不减batch。

独立队列 `queue_porto_sft_retry1` 启动时复核失败身份/错误类型/终态exit、4个证据SHA、6个SFT源码SHA、实际无checkpoint/adapter及/proc命令行无旧作业，验证完整RQ/checkpoint、完整corpus、上下文与真实1.7B smoke，要求新SFT配置只比原配置改变ID。它不会重复RQ、语料或smoke。队列每30秒等待显存≤100MiB且util≤1%的卡，使用原 `launch_downstream` 逐GPU flock和启动前复查；不杀他人进程、不在忙卡启动。内部锁无法保证其他用户之后不会加入，因此不宣称服务器级独占或本次不会再OOM。再次失败即保留产物并needs_review，禁止无限重试。

新SFT达到完整预算并通过 `validate_full_sft` 后，同一新队列继续独立 `_retry1` 输出的CPU合并→1空闲GPU全59778TEST生成（batch16/limit0/seed42，端口29697）→CPU FP32/batch64解码→CPU评测。生成配置只改实验ID、合并来源和输出；采样设置/覆盖与Table1门槛保持原协议。旧 `porto_after_rq.json` needs_review保留为失败历史，不重新启动该硬编码旧SFT ID的队列。新状态 `artifacts/queues/porto_sft_retry1.json`。三个原/新阶段所有失败/完成仍逐实验ID独立归档。

| 方法组成 | 原Porto完整SFT | retry1 | 差异 |
|---|---|---|---|
| 样本物理单元 | 完整native trip | 相同 | 无 |
| 视图构造与覆盖 | 无多视图/采样缩减 | 相同 | 无 |
| 输入特征与单位 | 官方route/时间/持续秒/cadence与RQ文本 | 相同完整语料 | 无 |
| encoder/downsampling | 冻结100epoch RQ、三次stride2/全局注意力 | 同一checkpoint | 无 |
| token时间/空间支持 | 约8点，全局感受野，长度bits | 相同 | 无 |
| quantizer/codebook | 32/64/128/256×64冻结 | 相同 | 无 |
| decoder与时间锚点 | SFT未解码，后续原GPS decoder | 相同，独立下游输出 | 身份改变 |
| 初始化与冻结模块 | Qwen3基座冻结、LoRA16+新词行 | 同源从头重启，无恢复权重可用 | 重新执行原seed42初始化 |
| reconstruction/VQ loss | SFT仅答案CE权重1 | 相同 | 无 |
| 新增loss与权重 | 无 | 无 | 无 |
| 训练数据与超参数 | 全513770、2epoch、global64、单seed42 | 完全相同 | 运行时间/设备/输出变化 |
| 评估对齐与指标 | 全TEST/八指标及coverage/Table1 | 相同，失败不作质量结论 | 新输出独立归档 |

完整具体SFT与下游方法仍为 `docs/downstream_method.md`，模型和训练源文件不修改。本次修改仅独立调度模块和新配置；正式重试结果须以未来真实run为准。


## 调度验证

最终代码7d55629；30项CPU调度/配置/逐GPU锁检查通过（0.09秒），原失败证据和来源的真实只读preflight通过。最初9f724e4在检查无关系统PID1的cwd时权限拒绝，未启动训练；修复为先匹配相关argv，相关本用户进程不可核实时仍拒绝。记录reports/porto_sft_retry1_validation.json。
