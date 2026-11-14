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
