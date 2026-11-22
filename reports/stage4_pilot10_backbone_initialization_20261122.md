# 阶段四随机初始化与预训练骨干

固定 E3-c、同城 H4 TRAIN 包、同样本和两项生成加五项理解的 VAL。两个训练臂使用同一个 Qwen3-1.7B 架构、BF16、Math SDPA、LoRA 与新增词参数范围。随机臂以原 Qwen config 和 CPU seed42 构造，预训练臂加载认证基座。两个臂都重置 seed42 后附加 LoRA，用独立 CPU seed43 的同一 FP32 正态初始化新增行，标准差 0.02，输入和输出词权重共享。随机及预训练的原骨干均冻结。比较衡量匹配 LoRA 策略下的预训练增量。

| 城市 | 总参数 | 可训练参数 | 工程探针 logits | 预检 run.json SHA256 |
| --- | ---: | ---: | --- | --- |
| Chengdu | 1,901,399,040 | 99,401,728 | 1×7×191693 | `35fafd9d99d9b572507bfcfce2ebe780c197ed85af6089b39b55207bfc062da7` |
| Porto | 1,782,754,304 | 40,079,360 | 1×7×162727 | `fac17eb199bc2102b8ed217b43d64180f920651bc0f148f33ff27f997e9b3e0d` |

每城两臂的 393 个初始 adapter 张量逐字节一致，冻结参数和探针 logits 的指纹按预期不同。随机骨干重新构造后全部参数和探针 logits 均精确复现。Porto 还以两线程重复了同一 CPU 骨干构造，指纹与单线程一致。两城均使用实际完整模型与真实词表，模型前向只使用 7 个合成输入 token。没有 optimizer 更新、真实 VAL 或 TEST 读取。训练和评分回归共 6 项通过。

- 训练、终态、推理恢复 Git `43f3aa672ab25bb0af5d2a1f10427a534620819f`。
- 工程执行 Git `9878ab9c46ed2527d7c57c98e3a2ea6d34f668e9`。
- 匹配预算和逐任务比较 Git `21b83259617eec8940393eda0092902616780f01`。
- 4090s 工作目录为 `/workspace/guozuyu/HTP-full-reproduction-20261113`。

```sh
packet="artifacts/stage4_train_packets/stage4_${city}_e3c_pilot10_train_packet_seed42_20261122_attempt1"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 uv run --frozen python -m htp_reproduction.stage4_pilot10_backbone_preflight --packet "$packet" --packet-sha256 "$(sha256sum "$packet/run.json" | cut -d' ' -f1)" --output "artifacts/checks/stage4_${city}_e3c_pilot10_backbone_initialization_preflight_seed42_20261122_attempt1"
```

两臂使用同一 `--arm`、TRAIN 包、预检和配对种子，分别在 H4 engineering 和 full 命令加 `--backbone-init random` 或 `--backbone-init pretrained`。基座指纹进入训练模型收据，由独立验收和推理恢复重建核对。每臂完成七任务 VAL 并有独立 G/U 计分收据后运行比较。

```sh
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_backbone_init_compare \
  --random "$random_g" "$random_g_sha" "$random_u" "$random_u_sha" \
  --pretrained "$pretrained_g" "$pretrained_g_sha" "$pretrained_u" "$pretrained_u_sha" \
  --output "$paired_report"
```

[Notion 双城工程验收](https://app.notion.com/p/41fc24a261be810bb0b2d06082ead49e)

## E3-a 两城市完整骨干预检

## 研究问题与可复现方法

为阶段四随机初始化与预训练骨干对照补全 E3-a 布局。两城各使用冻结的 10% 整行程训练包，成都 TRAIN 51,653 / VAL 2,605，Porto TRAIN 51,377 / VAL 2,422，seed42，TEST 封存。E3-a 的原生固定八点降采样及独立截取的 prefix80 都继续用原冻结语料。预检前向只输入 7 个合成 token。

| 方法组成 | 骨干随机 / 预训练配对 |
| --- | --- |
| 样本与视图 | 同城同一训练包；预检无轨迹级前向，不读取 VAL 样本或标签。 |
| 输入特征、位置与单位 | 合成“Trajectory:”和 road/RQ/duration 示例，使用正常 token ID、全一 attention mask，启用 cache。 |
| encoder/downsampling、token 支持、量化 | 复用 E3-a 词表，保留原 RQ4(32/64/128/256) 及 64 维 token 支持。预检不重新编码或量化。 |
| decoder 与 GPS | 只验证 logits 张量和 KV cache，无生成、GPS 解码、时间锚点或点数调整。 |
| 初始化和冻结 | 同一 Qwen3-1.7B cfg，随机骨干由 CPU seed42 构造，预训练骨干加载本地认证权重。两臂附加 LoRA 前重置 seed42，新增绑定词权重用独立 CPU seed43、标准差 .02 的同一 FP32 正态初始化。原骨干在正式 LoRA 两臂都会冻结。 |
| 损失与训练超参 | 本轮纯 CPU，BF16 前向，零训练步，无新增损失、优化器、量化目标或超参调优。 |
| 评估 | 同城两个完整架构对齐，监测适配参数 SHA、冻结基座指纹、logits 形状与有限值及 cache。重复构造随机臂必须连权重和探针输出都逐值一致。 |

| 城市 | 完整参数 | 预定适配参数 | 适配张量 | logits |
| --- | --- | --- | --- | --- |
| chengdu | 1901399040 | 99401728 | 393 | 1×7×191693 |
| porto | 1782754304 | 40079360 | 393 | 1×7×162727 |

两城随机与预训练臂的 393 份初始适配张量分别逐值一致，冻结骨干与探针输出指纹不同。随机骨干重建与同一探针逐值一致。完成两城 E3-a 与已验收 E3-c 的生产来源检查。正式配对训练以及七任务 VAL 等 GPU。

## 运行与证据

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 11 ionice -c 3 uv run --frozen python -m htp_reproduction.stage4_pilot10_backbone_preflight \
  --packet artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1 \
  --packet-sha256 d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5 \
  --output artifacts/checks/stage4_chengdu_e3a_pilot10_backbone_initialization_preflight_seed42_20261122_attempt1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 11 ionice -c 3 uv run --frozen python -m htp_reproduction.stage4_pilot10_backbone_preflight \
  --packet artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1 \
  --packet-sha256 a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb \
  --output artifacts/checks/stage4_porto_e3a_pilot10_backbone_initialization_preflight_seed42_20261122_attempt1
```

- chengdu 预检 `run.json` SHA256 `f0701edce9d36dce09fb46a92db8e85da7539b9e01a96e9db143fb804546a8ca`，Git `625cdd4459945c111bf96049c3b9a24ac669408a`。
- porto 预检 `run.json` SHA256 `630900d31ddcb4609c23ec10d5ad9010e573dfecc662c9791744a7a86511f40c`，Git `625cdd4459945c111bf96049c3b9a24ac669408a`。
- 生产入口 `scripts/run_stage4_pilot10_arm_4090s.sh` 支持 `random_backbone` / `pretrained_backbone`，并支持连续输入和新增词对照。条件打乱使用独立运行入口。入口 Git `86eda491950510a63b4ecd80b7ebb067930e473c`，阶段四 34 项测试通过。
