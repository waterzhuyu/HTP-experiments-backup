# Chengdu E3-c 与 E3-a 给定路线 SFT 启动记录

同一 RTX 3090 GPU 2 的诊断中，默认 SDPA 的 41 个参数张量越界，math 组的 393 个参数张量、完整状态及 694 个激活边界事件逐值一致。math 组总时长 1033.92 秒，0.276768 GPU 小时，run SHA 94c0ab360f350fceb11f271266043818935c9e5611e0945a64f6ab96ebc9e5d7。两组都使用同样的输入、训练核心与阈值。此次证据确认切换 SDPA 策略在该对照消除了差异，具体算子未隔离。

4090s GPU 全部占用。3090s GPU 3 的 E3-c 独立生产工程回放已完成，393 个张量最大绝对差为 0，对照 loss 20.6593199968338，三次物理更新。随后的完整训练重新从 seed42 Qwen3 开始，并已返回第 1 个更新，loss 22.09587749838829，64 条轨迹、10,526 个监督 tokens。原始工程与正式使用同一 Git d4cb6570c19bca3e8d727cb998c6e8d7255e526b。GPU 2 已为同城 E3-a 基线启动自己的工程回放。

## 可复现入口

```sh
ssh 3090s
cd /workspace/guozuyu/HTP-full-reproduction-20261113
uv sync --frozen
bash scripts/run_portable_stage2_sft_3090s.sh chengdu E3-c given_route 3 math 1
bash scripts/run_portable_stage2_sft_3090s.sh chengdu E3-a given_route 2 math 1
```

串行阶段分别是工程、固定 10% 全 TRAIN 两轮、独立 CPU 终态验收。E3-c 使用 GPU 3，launcher PID 3381317。E3-a 使用 GPU 2，PID 3388406。两个 launcher 各自持有原 GPU 锁，并在实际 CUDA 前复查。原 3090s 数据未改，迁移清单 SHA 为 `f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf`。两个模型的原始训练分片、模型文件、输入计划及受监督数据共同核验。E3-a 与 E3-c 的两轮实际目标 token 分别为 6,716,040 和 16,443,920，两者同样本同更新数，token 预算不等。

| 方法组成 | 本轮细节 | 与原阶段二入口相比 |
| --- | --- | --- |
| 样本物理单元 | Chengdu 整条轨迹。正式两轮各 51,653 条固定 TRAIN，VAL 2,605 保留给后续评价。工程两组各64，最长context和最长target，重叠49。 | 人群和工程选择规则相同。 |
| 视图与对齐 | given_route 原生完整轨迹编码。按 canonical trip ID 对齐，整轨迹不裁点，原用户隔离及 TRAIN/VAL 文件 SHA。 | 相同。 |
| 输入特征与单位 | 原源 tokenizer 从 MBR 归一化 GPS 得到完整 RQ 与路段/时长；本入口消费整数 token IDs，从确认的边界复制 answer/EOS labels，忽略 prefix 和 pad。 | 输入字节相同。 |
| Encoder/downsampling | 冻结 E3-c 三次 stride 2、块间因果，已离线完成编码。正式 SFT 训练 Qwen LoRA/新增行。 | 相同。 |
| Token 时间空间支持 | 每非空 road occurrence 一完整 RQ tuple，16 个秒级时长桶。 | 相同。 |
| Quantizer/codebook | 冻结原四级 RQ，32/64/128/256，维度64。 | 相同。 |
| Decoder 与时间锚点 | Qwen 预测完整交错答案和 EOS，后续 GPS 反推独立进行。此处无输出 GPS 点或时间插值。 | 仅将 SDPA 限定为 math。 |
| 初始化与冻结 | seed42，固定 Qwen3-1.7B BF16 及相同 9 文件 SHA；只训练 FP32 LoRA r16/alpha32/dropout.05 和新增 token 行。正式新起模型。 | 相同。 |
| Reconstruction/VQ loss | 源 tokenizer 权重冻结，重建和 VQ loss 不适用于 SFT。 | 相同。 |
| 新增 loss 与权重 | sum CE(answer+EOS) / 本次更新监督 token 数，教导答案，原来相同的 loss。 | 无新增。 |
| 训练/超参 | microbatch2、accumulation32、有效64；AdamW lr5e−4/wd1e−4/betas .9/.999/eps1e−8，clip1，5% warmup 线性调度，非重入 checkpoint。原采样每个 epoch torch randperm(seed42+epoch)，两轮 1,616 更新，尾批5条，总 16,443,920 监督 tokens。RTX 3090 GPU3。 | 训练核心不变。读取迁移后已核验的 token 产物。 |
| 评价对齐与指标 | 工程：dense 与 answer-only CE 核对；连续两步及恢复后第二步对照，参数 rtol2e−4/atol2e−6，loss rtol/atol2e−4。正式：逐批索引/轨迹 SHA、总访问与监督 token、检查点、冻结 adapter CPU logits/cache 验收。 | 原工程条件保留。学术指标对照在 SFT 完成后的 VAL。 |

## 验证与剩余工作

E3-c 预检与原入口的两轮样本计划、数据顺序哈希、监督/上下文 token 数、102 个 shard 边界完全相同。E3-a 的 102 边界与两轮预算也已在真实语料通过。107 项已有核心 CPU 测试通过。新增终态入口编译及 CLI 已核对，需真实训练完成后验证状态。VAL 入口读取精确 checkpoint 终态，固定用 VAL，六份 TRAIN 实际最大长度 204/717/712/204/703/698 经逐 shard 核对得到 768-token 共同 cap。首次烟测的预期值误填为 1024，按原规则修正验证为 768，程序计算未改。正式 GPU VAL 推理、GPS 解码及其余实验仍待执行。

[math 对照](https://app.notion.com/p/41fc24a261be816ebe10ee734a5a28c1) · [E3-c 训练](https://app.notion.com/p/41fc24a261be81d895fad4bb973d2ec6?pvs=204) · [E3-a 基线](https://app.notion.com/p/41fc24a261be81f8ac7ce33386189e09?pvs=204)
