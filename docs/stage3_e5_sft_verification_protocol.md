# E5 完整 SFT 独立终态与 CPU 模型加载

组件：`stage3_e5_sft_source.E5SftSource` 与 CLI `verify_stage3_e5_sft`。只认证独立 E5 完整 SFT，不将其改名为 E3，不改任何已固定源码的队列。当前没有实际完成的 E5 RQ/任务语料/SFT，故没有生产终态报告或新增运行卡。`E5 切分` 仍为实现中、未检验。

## 来源与完整性

调用者明确给出 city、task、自己的完整 E5 tokenizer run、rule、rules config、paired protocol。它们不能从待验证 run 中直接取作期望值。只能读取远端本工作区 artifacts 的自有 SFT 与工程产物；输出终态文件使用排他创建，失败/已完成文件均不覆盖。

首先要求根记录 `stage3_e5_full_sft` 完成、完整 TRAIN 两轮、单seed42、全部固定配置、完整步数、自己的工程通过。Chengdu TRAIN516534，两轮16142更新，尾54；Porto TRAIN513770，两轮16056更新，尾42。完整冻结 VAL/TEST 来源仍验证，均不参与 loss、选参或本次 probe。

独立重新调用 E5 认证链：自己的完整100epoch RQ/显式规则/协议、任务三split逐行终态、canonical traj_id/长度索引、给定路线全TRAIN同规则成本审计、完全匹配的真实1.7B工程及adapter。重新派生所有训练 contract、数据顺序、预算、base、源文件/代码 SHA，要求与 SFT 保存记录完全相等。来源/规则改变、工程产物或未完成模型不能冒充完整结果。

## 实际训练日志与 checkpoint

逐条读取真实 `steps.jsonl`，重建 seed42+epoch 的完整 canonical ID 排列。每步核对实际轨迹 ID 顺序 SHA、样本索引 SHA、样本数、microbatch 数、答案+EOS监督 token 总数、有限 loss/梯度/耗时和固定线性LR；每轮核对全部唯一行程覆盖、token总数、token加权loss和完整轨迹顺序。尾批必须保留，少步、多步、分母变化或仅保持索引而换轨迹均失败。

全部每500步和两轮末 checkpoint 目录必须恰好符合调度；检查 E5 完整 contract、progress、每个实际 state 文件SHA及epoch/最近periodic指针。使用共享 `stage2_sft_training_checkpoint` 存储格式，但 contract 和根 run 始终为 E5；格式复用不表示可用旧E3来源读取器。

只有最后 `epoch_002/state.pt` 在自有路径且SHA通过后反序列化。最终 safetensors 中每个 FP32 LoRA/TrainableTokens tensor 必须有限且与 epoch2 完全相同。核验 optimizer 全参数覆盖、每个Adam step、FP32有限一二阶矩及非负二阶矩、结束LR、scheduler位置、Python/NumPy/Torch RNG可加载性；CUDA RNG仅检查字节张量格式，不证明GPU恢复。

前面 checkpoint 只检查manifest/真实文件SHA，不声称逐一恢复训练。此组件也没有实现完整训练的自动续跑。

## 精度保持的真实模型加载

保存的adapter目录必须有且仅有记录的文件，拒绝外部路径/符号链接和遗漏。最终词表等于已核验任务词表；全部共享符号、ID、special map、backend tokenizer、chat template、padding/truncation side及context能力一致。

CPU重新构造固定 Qwen3-1.7B BF16 base、mean resize、FP32 LoRA与added-token行。实际参数名/shape/dtype/numel应等于训练记录；保存LoraConfig与固定构造配置一致。按新构造模型的真实optimizer顺序逐一核对最终moment形状和全部参数组超参数，并精确核对完整scheduler state。

手动加载adapter，逐tensor确认值完全不变；不做BF16权重合并。关闭gradient checkpointing、冻结所有参数、eval/use_cache。随后只用合成 `Trajectory:` 加road/code/seg/duration/failure特殊符号做一次CPU BF16 autocast forward，检查完整logits形状与有限性和KV cache长度。此probe不含任何真实行程/真值，不是生成、目的地准确率或GPS质量结果。最后重新复核全部来源和实现SHA。

## 可复现调用

以下占位符须替换为已完成且独立核验的真实远端路径，当前尚未执行生产命令。大模型、adapter、optimizer及真实数据均只留远端。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.verify_stage3_e5_sft \
  --city chengdu --task given_route --sft-run <own-completed-two-epoch-E5-SFT> \
  --tokenizer <own-completed-E5-RQ-run> --rule rule_gap30s \
  --rules-config configs/stage3_e5_rules.json --paired-protocol <explicit-paired-protocol.json> \
  --output <new-remote-artifacts-terminal-attempt.json>
```

生产命令使用源码已提交的干净Git及uv frozen；CPU1线程，CUDA显式空。成功报告保存全部实际步骤/来源/模型核验结果、probe证据、Git/命令/输入输出SHA、完整method局限。失败保留原报告/traceback，不能覆盖或自动重试。

## 记录标准的适用范围

| 字段 | 本次终态组件与被核验模型 |
| --- | --- |
| 样本单位 | 全部真实TRAIN更新、两轮完整轨迹ID、全部保存checkpoint；唯一forward为合成token probe |
| 视图与对齐 | 独立E5 native/prefix80任务来源；canonical冻结ID后seed42+epoch排列，逐步与逐轮SHA核对；不构造新GPS视图 |
| 特征与单位 | 共享离散road/duration/code原子token；时长秒与原MBR/percent/dxy来源保持；本组件不读取GPS作probe |
| encoder/downsampling | CPU固定Qwen3-1.7B；不截断或降采样；E5 RQ仅来源认证，不重训练 |
| token support | E5同路段多duration+四码tuple及失败标记由任务语料终态保证，实际长度用于监督分母 |
| quantizer/codebooks | 自己完整100epoch E5的4层32/64/128/256、dim64 RQ；全冻结，不更新 |
| decoder/目标/GPS | SFT答案+EOS与prefix掩码；本组件无GPS解码/真实目标forward/下游评价 |
| 初始化与冻结 | 重新seed42构造相同BF16 base，精确载入FP32 LoRA/added行后全部冻结；不merge、不warmstart训练 |
| loss及权重 | 核对原整update答案+EOS CE分母和加权统计；无新loss、无新增优化步骤 |
| 训练超参数 | 沿用全TRAIN两轮/micro2/有效64、LoRA r16 alpha32 drop.05、AdamW5e-4 wd1e-4/clip1/warm5%线性，逐项认证；本次验证CPU1线程 |
| 同时架构/目标变化 | 无；新增独立来源/日志/精度核验。显式rule/model变化会被拒绝 |
| 评价对齐与判据 | 完整步骤/ID/token/LR/checkpoint/optimizer/模型值相等，合成logits有限；不支持质量提升、公平推理预算或E5假设结论 |

## 测试与尚未完成

测试包括腐坏日志/身份/分母/LR拒绝、工程/部分训练拒绝、输出路径保护、optimizer形状/配置/scheduler及adapter config、重写SHA后替换adapter/tokenizer/contract拒绝。真实tiny-Qwen合成训练两轮（65样本，完整64+1尾批）输出被来源读取器和CPU终态函数实际消费，精确加载adapter并执行cache probe。此集成夹具显式替换完整RQ/任务认证、城市计数和1.7B构造，并使用合成CUDA RNG字节字段；不是实际全量或GPU实验。真实完整来源链由其他组件各自测试。

实际E5 tokenizer/语料/SFT均尚无完成产物，不能提前给出生产终态通过。生成、目的地/GPS评估仍需适配 E5 产物，并单独要求本核验passed；科学阶段二配置、配对公平预算和数值门槛仍待固定。其余阶段三/四实验不因此视为完成。
