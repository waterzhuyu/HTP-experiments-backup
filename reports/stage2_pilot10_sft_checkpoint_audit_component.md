# 失败checkpoint只读CPU定位

## 2026-11-14 21:25+08｜失败SFT checkpoint只读CPU审计

独立实现 `c6f5ff584fdcb0052b70b98b83c6feb65eb7de0f`，18项相关CPU测试7.20秒通过，无warnings，CLI帮助通过。只新增audit模块、测试和方法文档，原14/70/89pin未改；无新队列、GPU派发、自动重试或实验卡。

对原失败Ch E3-c given_route engineering attempt1的step1 state执行真实CPU审计：先Git提交，CPU1/空CUDA/共享CPU槽flock，21:22:05启动，21:24:53完成并真实退出（uv1924555/python1924558），168.031511秒、exit0。实际本地Qwen3-1.7B BF16 base+FP32 adapters构建；393个adapter张量、393组step1 AdamW状态及scheduler全部逐值/dtype一致，Python/NumPy/CPU RNG在独立对象中格式可加载。CUDA RNG仅1个16byte uint8向量格式，未初始化CUDA/恢复GPU状态。0 forward、0 optimizer更新、0真实样本行读取。

原48源码对producer Git/当前SHA、base文件、绑定词表、checkpoint合同与run/state SHA核验；audit SHA `89102f3ec251825a7a4f7a0c4dfc9db695db8009720bbc6f217281805a30b55d`，原run SHA8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8、step1 state SHA90af626d1b4337377a6c73d3bdfa025cb00f1bf0d30f0f3c3b5b7518cdd0c2dc不变。详细路径、完整实际命令、sourceSHA及proc证据在同名JSON；方法12项表见docs/stage2_pilot10_sft_checkpoint_audit_protocol.md。

新增tiny-Qwen测试只用2层/40词表/3合成序列，FP32和BF16 base/FP32 adapters、dropout.05/nonreentrant checkpoint、1616warmup预算，CPU step1保存/step2与restore后step2精确相同；篡改dtype/NaN/slot shape/step/CUDA字节格式拒绝。这不是生产1.7B forward、GPU重放或质量结果。

结论仅为本次CPU精确加载检查通过。原GPU失败没有保存失配tensor或最大误差，根因仍未定，不可归因随机噪声/阈值；也未证明原始frozen resized base或CUDA kernel/RNG数值一致。原downstream依旧stopped_requires_review、1launch/0receipt且退出；禁止原attempt重试或两轮SFT/VAL放行。下一步应新增独立、可审阅的GPU诊断，持久化加载前后与回放参数/optimizer/scheduler/RNG及具体误差，须空闲卡和明确新ID；不能冒充已验证resume。

21:25:02+08 snapshot：PoE3c90epoch2365步；Cha18epoch485、Chb15epoch400、Poa16epoch416、Pob15epoch405。五项真实worker存在，最新checkpoint SHA均通过（仅SHA，未tensor重载）。原tokenizer controller6launch正常退出，CPU recovery11launch/11receipt仍活着，原downstream已停；14/70/89pin一致、0/8idle。仍无生产两轮SFT、VAL raw/LLM/GPS质量，TEST封存。

# 失败pilot10 SFT checkpoint：只读CPU定位

诊断对象是Chengdu E3-c given_route engineering attempt1，run SHA `8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8`，step1 state SHA `90af626d1b4337377a6c73d3bdfa025cb00f1bf0d30f0f3c3b5b7518cdd0c2dc`。原两更新和第三次GPU回放已经发生；错误位于回放后的adapter/token参数比较，未保存失配明细。原attempt及downstream队列保持停止，不能以本审计放行。

独立模块 `audit_pilot10_sft_replay` 不修改既有pin源码。运行前Git clean且先提交；CLI要求空CUDA、CPU1线程、共享CPUslot非阻塞flock、独立exclusive JSON输出，拒绝活着的源producer和向失败目录写入。run/state外部指定SHA、checkpoint合同/step1 progress、48个producer源码与producer Git、固定base文件SHA和绑定task词表SHA必须一致。输出保存本审计Git/命令/源码SHA/输入SHA，不复制权重或token数组。

在CPU构建实际本地Qwen3-1.7B BF16 base与FP32 LoRA/新增token行，核其形状/数量/dtype与失败run一致。用原PEFT setter的副本字典加载step1，逐tensor精确相等；用原AdamW/scheduler构造后加载并递归逐值/dtype比对，核全部step1槽形状及finite。Python/NumPy/CPU RNG仅在独立对象验证格式可加载；CUDA RNG仅一个uint8字节向量格式，不初始化CUDA、不恢复GPU状态。无forward、optimizer更新或原数据行读取。不改源文件，不重跑原工程，不输出最终adapter。

| 方法项 | 本次审计适用性 |
| --- | --- |
| 样本物理单元 | 已失败工程的一个step1 checkpoint；不新增数据实验 |
| 视图与对齐 | 不适用：不读GPS/任务行；沿用原失败记录身份 |
| 输入特征/单位 | adapter/optimizer/scheduler/RNG张量和元数据 |
| Encoder/downsampling | 不适用；无RQ或LLM forward |
| Token支持 | 原任务绑定的词表用于模型形状，未新编码token数组 |
| Quantizer | 不适用；不加载/训练RQ |
| Decoder/GPS | 不适用；无生成/解码 |
| 初始化/冻结 | fresh构造1.7B仅CPU读入state对比，无反向或optimizer step |
| 重构/VQ loss | 不适用 |
| 新loss | 无 |
| 超参数/数据 | 单CPU线程、空CUDA、共享CPUslot；读取原10%工程checkpoint，不改变seed42/人口 |
| 评价与接受标准 | tensor逐值相等/布局/有限性；非工程通过、训练恢复或质量门槛 |

新增测试使用2层tiny-Qwen、40词表，FP32与BF16 base、FP32 adapter、dropout .05/nonreentrant checkpoint、1616步warmup预算，在CPU执行step1/保存/step2/恢复/step2，逐值精确比较。数据仅3条合成token序列，未涉及生产人口或1.7B forward。篡改dtype/NaN/slot shape/step/CUDA字节格式拒绝。实际GPU失败未因这些CPU测试被解释或修复。

若CPU精确加载均通过，只能排除本次CPU路径中所检查的序列化/布局问题；无法证明原GPU瞬间frozen resized base、CUDA kernel数值或RNG回放一致。具体GPU失配须有独立、预先提交和可审阅的诊断方案、空闲GPU与新明确ID，不能自动重试旧attempt或放宽容差。
