# SFT 终态核验组件部署记录

更新时间：2026-11-13T20:25:48.014339+00:00。Git `4c2ed56a84604239707085253dfc36590073c836`。26项测试通过（6.74秒）；新增代码后未修改任何已固定训练/队列源文件，7条活动作业/队列的源码SHA全部一致。

CPU队列 `queue_stage2_sft_verification_20261114_attempt1` 已部署，uv 640254/worker 640257，真实argv已核验；状态waiting、launches为空，等待两城完整新SFT。未执行真实SFT终态核验，不新增实验卡。看板仍18组+15运行=33唯一ID，11完成/1失败/3运行，完成项均为工程或数据准备。

GPU 0/8空闲；新Chengdu E3-c已完成5epoch、1430updates快照，仍须完成100epoch；两城prefix匹配仍运行。既有SFT GPU队列继续等待，未启动LLM训练。

# 新任务 SFT 终态与推理加载核验

本组件接续 `docs/stage2_sft_protocol.md`，不改变已固定的新 SFT 训练方法，不恢复旧复现。当前没有完成的新完整 SFT，因此尚未执行真实终态核验、生成或目的地评价。以下是已实现和测试的工程流程，不是 H2 结果。

## 来源、覆盖与参数

`SftSource` 只接受 `stage2_full_task_sft`、完整 TRAIN 两轮、seed42、对应真实工程检查已通过的 completed 产物；拒绝两步工程、部分 epoch 和旧复现 checkpoint。复核冻结分区、原 RQ/语料、完整任务文本及其 passed 终态报告、base 模型文件、训练源代码与 final adapter 的 SHA256。语料三 split 仅用于来源核验；训练进度核验只读 TRAIN 的 target_tokens，不做 VAL/TEST 调参。

独立重放 CPU `torch.randperm(seed=42+epoch)` 的两轮完整索引；逐 update 检查索引哈希、样本数、保留的尾 batch、micro2 次数、真实答案加 EOS token 分母、有限 loss/梯度/耗时和 linear LR。复算两轮 token 加权 loss 与唯一覆盖，拒绝缺行、多行、遗漏和重复。Chengdu 每轮516534/8071 updates，尾54；Porto513770/8028，尾42。

核验每500 updates及epoch结束的独立 checkpoint：合同、位置和 state SHA；final safetensors 必须逐 tensor 等于 epoch2 state 的 adapter；仅有限 FP32 LoRA/TrainableTokens 参数，optimizer 对应全部训练参数、步数完整、有限 FP32 moments、第二矩非负，scheduler 结束位置及 LR=0；Python/NumPy/CPU/CUDA RNG 状态齐全。仅 SHA 认证的自有本地 checkpoint 使用 pickle 加载。该检查不证明完整 SFT resume CLI；后者仍未实现。

## 精度保持的加载与 CPU 探针

使用原固定 Qwen3-1.7B 本地 base、seed42、共享词表与原 resize/LoRA/TrainableTokens 构造；比较可训练参数布局，再加载 FP32 adapter，每项 `torch.equal`。PEFT 会改写 TrainableTokens 字典键，因此传入浅拷贝，保留已认证的原始映射用于逐 tensor 校验。基础参数维持 BF16，adapter 保持 FP32；不做 BF16 权重合并，不对整个模型 `.to(dtype=...)`。

加载后冻结全部参数、eval、关闭 gradient checkpointing、启用 KV cache。CPU BF16 autocast 下仅对公开合成短序列 `Trajectory:` + road0/a0/b0/c0/d0/seg/dur0/match_failed 做一次完整1.7B前向，要求全部 logits 有限、词表维度正确、缓存长度等于输入。没有真实轨迹、答案、GPS 或 TEST 输入，无梯度更新、GPU消耗或质量结论。

## 前缀推理接口（尚无正式推理 runner）

`prefix_batch` 根据已认证任务语料中的显式 `prefix_tokens` 只取前缀；不通过字符串搜索答案边界。检查唯一 trip ID、合法 token、完整边界和预留输出后的 context 容量，超限直接报错，不截断。decoder-only batch 左 padding，并返回 attention mask 与有效位置从0开始的 position_ids；直接 next-token 分类须传 position_ids，HF generate 由 mask 自行计算位置。测试替换未来答案（包括长度）不改变实际推理输入。

`destination_ranking` 是全静态道路类别的下一 token 排序函数，不读取标签，不排除 TRAIN 未见道路；road ID 升序固定并列结果，返回 top5/道路内条件 log-prob，同时保留整个词表的道路概率质量与未约束 top1 是否道路。该函数本身不构成目的地实验，也未决定正式分类/生成协议。

## 调度与命令

`queue_stage2_sft_verification` 每30秒等待两城 `stage2_<city>_e3a_given_route_full_sft_seed42_attempt1` 完成。最多一个单线程 CPU verifier，`CUDA_VISIBLE_DEVICES=''`；真实 `/proc` module/cwd/argv 与自有子进程检查并存，已有输出或 launch 目录永久排除，失败不自动重试。固定来源 SHA 变更则停止调度。等待队列不是实验运行，不新增实验卡；实际终态结果附于对应完整 SFT ID，失败保留独立报告/日志。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage2_sft_verification --output artifacts/queues/queue_stage2_sft_verification_20261114_attempt1/runtime
```

每城实际核验命令（city 替换为 chengdu 或 porto）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage2_sft --sft-run artifacts/stage2_sft/stage2_<city>_e3a_given_route_full_sft_seed42_attempt1 --output artifacts/checks/stage2_<city>_e3a_given_route_full_sft_seed42_attempt1_terminal_verification_attempt1.json
```

## 方法差异

| 方法组成 | 已固定的新完整 SFT | 本组件 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 每条完整任务轨迹 | 只核验完整索引及 target 计数；合成加载探针 | 无训练变化；探针不作研究样本 |
| 视图与覆盖 | given_route 完整数据 | 同来源与完整覆盖 | 无 |
| 特征与单位 | 已保存 task token IDs | 相同来源；合成探针无物理单位 | 无 |
| encoder/downsampling | 原 E3-a RQ 与 Qwen3 | 相同来源与 Qwen3 | 无 |
| token 支持 | 原 stride8 与共享词表 | 完整核验相同 token IDs | 无 |
| quantizer/codebook | 原100epoch RQ | 只认证来源，不训练/量化 | 无 |
| decoder/GPS 锚点 | 后续独立评估 | 未执行 GPS 解码 | 不适用 |
| 初始化/冻结 | BF16 base，FP32 adapter 可训练 | 同构造+最终 adapter，全部冻结/eval | 仅推理模式 |
| reconstruction/VQ loss | 不适用于 SFT | 未计算 | 不适用 |
| 新 loss 与权重 | 答案+EOS token 平均 CE | 仅重算日志权重，无新增损失 | 无 |
| 训练数据/超参 | 完整 TRAIN 两轮/seed42 | 核验相同合同，无优化步骤 | 无 |
| 评价与指标 | 正式生成/目的地指标待做 | SHA、覆盖、精确 adapter、有限合成 logits/cache | 仅工程检查 |

正式 H2 仍需完整真实生成、GPS/目的地评价和原方案允许的公平实际预算协议。当前 a/b/c 实际 token 预算不同，不能把上述核验、相同 max_new_tokens 或训练 epoch 作为同预算或效果改善证明。


Notion同步完成：2026-11-13T20:27:43.001635+00:00；E3-a组卡、执行页、原方案摘要已更新。新看板33唯一ID，无新增运行卡。15分钟自动监控已加入CPU核验队列。
