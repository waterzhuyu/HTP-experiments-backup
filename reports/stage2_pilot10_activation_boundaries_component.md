# 首micro模块边界CPU组件：实现与测试记录

## 2026-11-15 09:51+08：首micro模块边界CPU组件已提交（无新生产attempt）

实现 `46a5e69f03cb680bfe1efec9a4b342295de28041`，新模块 `pilot10_sft_activation_boundaries`，方法 `docs/stage2_pilot10_activation_boundaries_protocol.md`。164项相关测试29.52秒、无warnings通过（新增36项；首轮30项10.29秒）。仅新增源码/测试/协议3文件，53源码闭包，原14/70/89、CPU88的94及八训练各30 pin未改。

真实tiny-Qwen CPU FP32/BF16、非重入checkpoint开/关验证：原answer-only首micro的loss、全部trainable gradients、RNG与无插桩exact；自己CPUstep1保存恢复后首micro边界逐元素exact。普通module pre/post hooks与返回None的tensor gradient hooks记录embedding/各decoder layer/finalnorm/answer head、输入输出/反向aggregate gradients/最终参数梯度；逐调用唯一ID与forward/backward阶段分离。checkpoint重算提前停止的无输出调用显式保留；输入/梯度差异、真实异常/NaN/I/O部分失败及篡改拒绝已测。

严格边界：CPU-only函数，没有生产CLI、GPU入口、review/新ID/attempt/queue/card；组件只做1次forward/backward、0clip/optimizer/scheduler update，调用者提供初态和完整update分母。模型全参数/buffer/配置/RNG绑定和PT/事件SHA只是组件自洽性，不是生产来源认证。测试是2层hidden32/vocab40、3条合成token序列，非1.7B/CUDA/生产10%人口；未来生产三物理update诊断worker和原来源/review/资源准入仍待实现。head logits仅监督位置，无完整未监督logits/attention算子内部；hook/复制/SHA/I/O扰动时序、alias梯度重复、事件顺序不等于因果顺序。边界2e-4/2e-6仅描述，不替代原adapter gate。已完成CPU保存边界分析与microtrace不重跑，原rootcause/release/SFT=false。

09:51:17+08完整实查八E5训练running，current+producerGit各30源码/最新checkpointSHA通过（仅SHA，无tensor重载/resume）；road_only Ch54ep1420/Po51ep1345；gap0 Ch46/1200、Po49/1275；gap15 Ch42/1092、Po45/1170；gap30 Ch37/965、Po37/970。8GPU真实预留、0idle，CPU88 waiting0launch0receipt，94pin/全部88空history/真实proc核验；现有88工序不可重复。六E3与CPU66已完成退出，旧SFTqueue停止1/0不恢复。分页100+16运行、18组，134唯一IDhas_more=false：102完成5失败1取消8运行，engineering106/pilot10运行93，无新卡。TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

# 首个 microbatch 模块边界 CPU 取证组件（不是生产诊断入口）

此独立组件服务于已经完成的 microtrace 与保存边界方程分析之后的定位。原 microtrace 在第一个 backward 已记录梯度差异；给定保存的两条 postclip 梯度，CPU AdamW 方程预测的参数差与保存实际差接近。上述事实不定位原始因果算子，不放行 SFT。本组件没有读取这些生产 PT，也没有重跑任何已完成的诊断。

入口为 `htp_reproduction.pilot10_sft_activation_boundaries.trace_first_microbatch_cpu`，没有 CLI、生产 review、调度器、模型构建、语料加载、checkpoint 恢复或 optimizer。CUDA/非 CPU tensor 在创建输出前拒绝。它仅在调用者准备好的 CPU Qwen3 模型和真实 collator batch 上做一次 forward/backward，要求全部梯度为空；不 zero_grad、clip、step 或 scheduler.step。最大 2 条样本，分母由调用者明确提供整个 update 的监督 token 数。不能把此接口称为已完成的生产 activation/backward 诊断，也不能把它直接用于既有 1.7B/CUDA attempt。

## 观测边界与语义

以语义对象取模块：PEFT 包装后的 embedding、全部 Qwen3 decoder layer、final norm、包装后的 answer head；不通过子串猜参数名。记录每次模块调用 pre/post、唯一 site/ordinal、观测阶段 forward/backward/final_gradient，以及所选的第一个 hidden/input-ID tensor。层的 mask、rotary/cache kwargs 未被完整观测。head 的输入为原 answer-only 路径选中的 hidden，输出为该 head 的 logits；因此记录 answer-head logits，但没有完整未监督位置 logits、attention 内部矩阵或算子级 activation。

模块使用普通 pre/post hook（with_kwargs，post 的 always_call=True），不使用会引入 autograd view 的 full_backward_hook。每个边界 tensor 用 register_hook 观测梯度，回调返回 None；原 forward 输出及 backward 梯度不被替换。相同 tensor 被多个边界引用时会出现重复梯度观测，这是 alias，不是独立算子或每条边的 Jacobian。每个 tensor 梯度是该 tensor 上的 aggregate gradient；不能据回调顺序推断严格因果顺序。

所有张量复制到独立 CPU contiguous storage，按事件顺序写唯一 PT；JSON 保存 shape/dtype/字节 SHA、文件 SHA、finite、requires_grad 和精确事件引用。记录 batch 的 input_ids/attention_mask/labels、标量 loss、最终每个 trainable 参数梯度（None 显式保留）。输入模型全参数/buffer 字节 SHA、配置、CPU 线程/torch/determinism、既有模块 hook 数、前向前后及 backward 后 RNG 均记录。不会改变 backend、dropout、dtype、确定性选项或阈值。已有参数 tensor hook 未全面枚举，模型状态 SHA 与配置不等于完整计算语义证明。

非重入 checkpoint 可在 backward 重算时触发模块 pre hook，并在提前停止时令 always_call post 收到 None。这样的调用明确记为 `call_no_output`，不是零 tensor 或成功输出。forward 错误也可能产生同类事件，须结合阶段和最终 failed 状态解释，不能只凭 None 判定 checkpoint 正常。所有尚未闭合的 invocation 单独保留，returned 要求闭合；backward 阶段的再次调用与原 forward 按 invocation 区分。未触发的 tensor gradient callback 不能自行补零或视为数值一致。

## 消费与比较

`read_trace` 只接收 returned CPU 组件产物。逐个检查事件编号/类型/阶段/调用身份/闭合、完整且不重复的 tensor inventory、目录范围、文件 SHA、weights_only CPU 反序列化后的张量元数据/字节 SHA/finite、event 引用与 inventory 一致，读取完成重新 SHA；额外或丢失 tensor 文件拒绝。它验证自洽性，不认证 producer Git、人口、外部 receipt 或独立重算。

`compare_boundary_traces` 要求同样 canonical sample IDs、完整 update 分母、autocast、sites、初始参数/buffer 字节 SHA、配置/CPU 环境和 RNG。先按 invocation+阶段事件序列对齐；重算拓扑/缺失事件差异保留，不强行将后续 tensor 当成同一位置。相同事件逐元素比较，原 rtol=2e-4/atol=2e-6 用于描述模块边界差异；它们不是经过验证的 activation 阈值，也不是原 adapter/loss gate。报告第一个**被记录的事件差异**和后续各项，不声称第一因果算子。两端来源 JSON 与全部 PT 在比较后重新 SHA。比较输出独占创建，失败或已存在输出不覆盖。

即使全部观测一致，也不涵盖未观测模块内部、functional 算子、mask/rotary/cache 输入或整个两次 update；即使某边界不一致，也可能来自更早未观测的计算。snapshot/hash/CPU I/O 和 hook 调用改变调度及执行时序，CPU exact 不证明 CUDA 行为不变。它不证明原失败根因、修复、GPU resume 或科学结果；release/rootcause 永远 false。

## 与原协议的 12 项方法对照

| 项目 | 原生产协议/证据 | 本组件与适用边界 |
|---|---|---|
| 1 样本单位/分母 | 固定 seed42 whole-trip 10% TRAIN，原工程两组各64 | CPU测试3条合成token序列，首次micro取2条，整个update分母8；不加载生产trip |
| 2 视图/对齐 | given_route、最长context64/target64、canonical IDs | 调用者显式2个ID及原collator padding batch；无GPS/视图构建，生产认证待实现 |
| 3 特征/单位 | 原Qwen token、attention mask、labels | 原整型token/mask/labels；只所列hidden/input-ID边界，无GPS单位转换 |
| 4 encoder/downsampling | 原RQ模型来源、Qwen3-1.7B/28层 | 不构建RQ/生产LLM；测试2层hidden32/vocab40/head_dim8 Qwen3 |
| 5 token support | 原新增token与answer+EOS支持 | 测试added IDs32..39、原shifted answer-only loss；不认证生产词表 |
| 6 quantizer/codebooks | 原10% RQ链 | 不适用：本组件无RQ forward、码本或编码生产 |
| 7 decoder/GPS语义 | 原LLM head及后续GPS解码 | 原answer head参与真实tiny forward；无GPS解码/质量指标 |
| 8 初始化/冻结/恢复 | freshseed42、BF16 base/FP32 LoRA+token、dropout.05、自己step1恢复 | 测试使用原attach_adapters与非重入checkpoint；原core做CPUstep1，原save/restore后比较首micro；组件自身不构建/恢复模型 |
| 9 loss/权重 | sum answer+EOS CE / 整update监督token，point/RQ loss独立 | 原answer_loss调用不改；单次forward/backward，无额外loss |
| 10 优化/预算 | 两逻辑三物理工程update、原AdamW/clip/LR | 本组件0optimizer update/clip/LR；测试准备step1来自原core，不是生产两轮SFT |
| 11 评价/阈值 | 原adapter2e-4/2e-6、loss2e-4/2e-4，未通过 | 边界逐元素samecoefficients仅描述；CPU损失/梯度/RNG与无插桩 exact，不替代原gate |
| 12 同时变化/公平/结论 | 实际tokencompute公平尚未成立 | 新hook/同步复制/SHA/PT I/O扰动时序，增加内存与I/O；无公平预算/根因/正式结论 |

## 验证范围与下一步

测试真实 tiny-Qwen FP32 和 BF16 base+FP32 adapter，dropout .05、非重入 checkpoint 开/关，原 answer-only loss/真实 backward；对比无插桩 loss、所有 trainable gradients、RNG、参数不变、模式、hook清理。另用原CPUstep1 checkpoint真实保存恢复后对比首micro所有边界；注入layer输出及tensor gradient差异，真实异常/NaN/快照I/O失败保留部分产物；路径/字节/metadata/inventory/事件/初态合同等篡改拒绝。输入不是生产城市人口，未经过真实上游来源链，不冒充1.7B/CUDA结果。

后续仍须独立生产 GPU worker：绑定已完成 microtrace/保存边界分析 run+receipt+完整源码/产物 SHA、原failed/停止证据、自己的10% RQ/编码/task/词表/base；新明确 review/ID、测试后Git提交；恢复自身seed42step1并沿原两组64/3物理update协议插入首micro边界观测，保持原 backend/dropout/dtype/阈值，记录变更。当前没有这个生产入口、review、ID、attempt或queue。未来真实执行必须 idle GPU、共享GPU锁与CUDA前复查、CPU88无worker的合法共享CPUslot交接；不能修改运行中的94pin、抢占/隐匿argv，也不能重跑任何已完成诊断或恢复失败SFTqueue。

完整测试命令见同名JSON；代码Git 46a5e69f03cb680bfe1efec9a4b342295de28041；仅新增3文件。组件无生产输出或CLI，测试临时合成tensor未镜像。
