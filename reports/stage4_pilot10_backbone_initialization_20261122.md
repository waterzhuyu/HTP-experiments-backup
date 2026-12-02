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

## 2026-12-01｜Porto E3-a 同预算正式 VAL

检验相同模型容量、Tokenizer、Joint 1:1 训练任务和 LoRA 参数范围下，预训练骨干对生成和理解的影响。两臂采用 seed 42 的 Porto 原生整趟 10% 冻结抽样，TRAIN 51,377、VAL 2,422。继承原 TRAIN/VAL 车辆隔离，依 [10% 协议](../docs/stage234_pilot10_protocol.md) 先选完整 trip 再构造各任务视图。共 16,954 条请求，每项 2,422 条。TEST 封存。

| 方法组成 | 预训练骨干对照 | 随机骨干 |
| --- | --- | --- |
| 样本物理单元 | Porto 原生整趟 | Porto 原生整趟 |
| 视图构造与覆盖范围 | 给定路线及公开起终点生成。下一道路/目的地从原序列取前 floor(0.8N) 点独立匹配和编码，三个分类读取完整整趟 | 使用相同冻结任务包、原索引与时间边界 |
| 输入特征与单位 | Porto MBR 归一化经纬度。归一化沿程增量与经纬度偏移使用 TRAIN 统计，原偏移单位为度。LLM 读道路、RQ 或任务文本标记，VAL 每批 16 条左填充，按有效位生成注意力掩码 | 同一冻结输入与掩码规则 |
| 编码器与降采样 | 原 E3-a 全趟 RQVAE，三层 stride 2、潜空间 64 维 | 同一冻结编码器 |
| Token 时间与空间支持 | 一趟 N 点生成 ceil(N/8) 个潜码位置，携带三层长度位和完整 RQ tuple | 同一支持及边界规则 |
| 量化器与码本 | 以平方欧氏距离逐层量化残差，32/64/128/256 四阶码本，每层 64 维 | 同一冻结码本 |
| 解码器与输出锚点 | 四层码向量求和，长度位逆变换恢复生成点数。冻结解码器预测沿程增量与经纬度偏移，沿输入或生成路线插值后叠加偏移。相对 0 秒起算，Porto 每 15 秒一点 | 同一解码器。给定路线取公开路线，起终点取实际生成路线 |
| 初始化与冻结 | 认证 Qwen3-1.7B 预训练权重，冻结 BF16 骨干 | 相同架构的冻结 BF16 骨干由 CPU seed 42 随机初始化 |
| 重建/VQ 损失 | Tokenizer 冻结，SFT 阶段不适用 | 不适用 |
| 附加损失及权重 | 仅答案及 EOS 位置的交叉熵之和除以单步监督 token 数，权重 1 | 相同 CE，无附加损失 |
| 训练数据与超参数 | Joint 1:1、2 轮、1,606 步、102,756 次样本曝光、3,905,766 个监督 token。LoRA seed 42，新增共享 FP32 词行 seed 43 和正态标准差 0.02。AdamW 5e-4，weight decay 1e-4，β 0.9/0.999，ε 1e-8，裁剪 1，warmup 5% 后线性衰减。LoRA r16/α32/dropout 0.05 用于 q/k/v/o/gate/up/down。microbatch 2、累积 32、有效批 64，math SDPA 和非重入梯度检查点 | 相同预算、课表、可训练参数和初始适配张量 |
| 评估对齐与指标 | 固定 trip ID 和任务掩码。给定路线与起终点各 768 输出上限。理解报告目的地及下一道路 Acc@1/5、目的地误差、分类准确率和 macro-F1。生成报告有效覆盖、HTP8 及条件端点/合法性指标 | 同一评估入口，覆盖和条件命中以全部请求为分母，空间指标随可用几何及覆盖率一起报告 |

固定输出预留按给定路线、起终点、目的地、下一道路、出行类型、拥堵、异常停车依次为 768、768、1、1、8、8、8。两个道路排序任务取最后有效提示位置的 logits，三个分类任务用单序列贪心解码。HTP8 聚合 E 是 T_Dist、S_Dist、Radius、PR_Dist 和 1−G_Den、1−G_Pat、1−R_Den、1−R_Pat 的算术平均。

两臂在 3090s 的 RTX 3090 完成训练与盲推。预训练臂训练/盲推耗时 5.776759 / 2.683221 GPU 小时，随机臂 5.834635 / 0.960205 GPU 小时。两臂训练 Git 为 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。考察实际运行成本时，各臂实际生成长度随结果变化。
| 指标 | 随机骨干 | 预训练骨干 |
| --- | ---: | ---: |
| 给定路线 HTP8 E | 0.07567 | 0.06352 |
| 给定路线可解码覆盖 | 100.00% | 100.00% |
| 给定起终点 HTP8 E | 0.13607 | 0.10487 |
| 给定起终点可解码覆盖 | 99.13% | 61.73% |
| 给定起终点双端均命中 | 7.84% | 61.15% |
| 给定起终点双端均命中且道路合法 | 7.84% | 56.40% |
| 目的地 Acc@1 | 13.21% | 17.38% |
| 目的地 Acc@5 | 32.04% | 37.41% |
| 目的地平均距离误差（m） | 885.90 | 746.66 |
| 下一道路 Acc@1 | 19.25% | 70.30% |
| 下一道路 Acc@5 | 36.00% | 83.54% |
| 出行类型 macro-F1 | 0.4412 | 0.2766 |
| 拥堵 macro-F1 | 0.5270 | 0.4914 |
| 异常停车 macro-F1 | 0.4949 | 0.4833 |

预训练臂提高下一道路、目的地和起终点双端命中率。给定起终点的可解码覆盖下降 37.41 个百分点，三个分类任务的 macro-F1 也下降。两项 HTP8 的 E 值下降，其中起终点任务的质量与覆盖变化需要一起解释。结果为单 seed、同城 10% 冻结 VAL。成都随机骨干仍待 GPU，本组继续进行。

- Porto 随机臂训练清单 `artifacts/runs/porto/stage4_porto_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt1_sft/run.json`，SHA-256 `3ef274d65fda9f20ee00326d83df45a6365d37ed6056531b197f29403f43ecb4`，独立终验 SHA-256 `0e84cf275666a6e98b1e5a6e57a880c32b8bbf95cc3eb9a6678c90f5bf399b7e`。
- Porto 预训练臂训练清单 `artifacts/runs/porto/stage4_porto_e3a_pilot10_joint_1_1_pretrained_backbone_20261122_3090s_workflow_attempt1_sft/run.json`，SHA-256 `976c26c21156657c45b8a356ca3fe4b86e43e8079b1e737b2842a8b373b7ead6`，独立终验 SHA-256 `4d24e721d545092fafcc7ad1f8fa10beb7153b199735fd622023174f206ce44d`。
- 两份训练清单包含完整训练命令和解析配置。两臂 VAL 使用相同提示包 SHA-256 `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`。
- 4090s CPU 评分 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。配对比较和完整指标 `artifacts/diagnostics/stage4_porto_e3a_pilot10_backbone_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `165f12ae39f15c1dd02dde81c05c6939af565af815716d7f08fa5786ca1ff81b`。四份源评分及指纹见下方正式比较命令。
- [Notion 骨干对照记录](https://app.notion.com/p/417c24a261be81a09c68e76e3790a10b)

```sh
uv run --frozen python -m htp_reproduction.stage4_pilot10_backbone_init_compare --random artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt1_val_g_score/run.json 1c0bb8fd12011b0c39ce81c57d40c840aeb8a66eefcbc6108d2b7122c4960e90 artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt1_val_u_score.json 8f94edf106340fb86edbea2258d4fdb0a44332eff72f263c009b51008d13be8d --pretrained artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_pretrained_backbone_20261122_3090s_workflow_attempt1_val_g_score/run.json fd8926f412fc11999d78e0333be62dc6b0ade0640a38ee193d71f77b5b3fc33e artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_pretrained_backbone_20261122_3090s_workflow_attempt1_val_u_score.json c3cfde90ea2ae1a9ee6302e4fc84e4378ecd9958eedc1ae0d08f680111877a15 --output artifacts/diagnostics/stage4_porto_e3a_pilot10_backbone_comparison_seed42_20261122_workflow_attempt1.json
```

## 2026-12-02｜成都随机骨干双机排队

成都随机骨干的 TRAIN、采样预检、冻结种子及初始化、七任务 VAL 输入均已通过双机预检。3090s 私有目录 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y`，候选 `20261122_3090s_workflow_attempt201`。固定 cohort TRAIN 51,653 / VAL 2,605，seed 42。02:33 CST 暂无空卡，仍在排队。

队列优先用 4090s，也可在 3090s 空卡上用独立 NVMe 写训练与检查点。官方启动脚本、`uv run --frozen` 和独立 CPU 终验照常执行，终验通过后把带哈希的适配器、训练日志和终验凭据发布到规范路径，再接七任务 VAL 及评分。TEST 封存。3090s 科研代码 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，调度 Git `771d1b5dabc199b67211a239b27ee73488dbe778`，存储启动脚本 SHA-256 `68f470ce57c0cf4dfde4a09e97daf121e9630b939774beb5845a80b79e3144c0`。

3090s 读回的 TRAIN 包 SHA-256 `d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5`，初始化回执 `f0701edce9d36dce09fb46a92db8e85da7539b9e01a96e9db143fb804546a8ca`，VAL prompt 包 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`。

## 2026-12-02｜成都随机骨干开始工程回放

成都 Joint 2:1 验证释放的 3090s GPU 2 已接续随机骨干对照。02:54:25 CST 工程启动，GPU 空卡复查为 1 MiB、0% 利用率。正式候选 `20261122_3090s_workflow_attempt203`，科研 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，seed 42，E3-a 七任务、Joint 1:1，骨干方案 `random`。进程 3964746，独立 NVMe 档案 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y`。工程回放仍在进行，待其通过后提交 1,616 步正式训练。TEST 封存。

```sh
scratch=/home/guozuyu/htp-private-h4-20261202.KpvPlv2y
bash "$scratch/run_h4_private_storage.sh" sft-only "$scratch" chengdu random_backbone 2 20261122_3090s_workflow_attempt203
```

## 2026-12-02｜成都随机骨干正式训练 attempt203

## 固定协议与研究问题

使用成都 seed 42 固定 10% 原生整趟，TRAIN 51,653 / VAL 2,605。先从车辆隔离的原 TRAIN/VAL 内各自选整趟，再派生同一旅程的不同任务 prompt，避免分割后跨集合或共享未来轨迹字段。七项任务标签和锚点跟随原始 trip ID，TEST 封存。比较冻结预训练骨干在匹配容量、Joint 1:1 和 LoRA 条件下的增量。判定依据为同预算同分母的原始指标差、生成覆盖及实际 GPU 小时。结果组保留负结果。

| 方法组成 | 成都预训练骨干对照 | 本次随机骨干 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 成都单条原生完整行程，原 TRAIN/VAL 整趟 10% | 同一冻结原生 trip ID 集 | 否 |
| 视图构造与覆盖范围 | 给定路线和起终点生成按原索引提供公开条件，目的地和下一道路独立取前 floor(0.8N) 个原点并匹配编码。三类理解分类用完整整趟 | 同一任务包、原索引和原时间边界。无重采样或另建多视图 | 否 |
| 输入特征与单位 | 成都 MBR 归一化经纬度及 TRAIN 统计归一化的沿程增量与经纬偏移。原偏移单位为度。LLM 读道路、RQ、时长及任务文本 token，按有效位置作 attention mask | 同一词表、输入和掩码。VAL 每批 16 条左填充 | 否 |
| encoder/downsampling | 冻结 E3-a 原生全趟 RQVAE，三个 stride 2 层，潜空间每位置 64 维 | 同一权重 | 否 |
| token 时间/空间支持 | N 个原生点对应 ceil(N/8) 个潜码位置，末端长度由三层长度位恢复；每位置四层 RQ tuple，物理时长依原生采样 | 同一边界和点支持 | 否 |
| quantizer/codebook | 逐阶以最小平方欧氏距离对残差量化，四阶 32/64/128/256，每级 64 维 | 同一冻结四级码本，SFT 直接使用已编码 tuple | 否 |
| decoder 与输出时间锚点 | SFT 未执行 GPS 解码。VAL 以四层码向量之和和长度位还原原点数，沿公开或生成道路插值相对沿程并叠经纬偏移；相对 0 秒起按成都 10 秒点间隔 | 同一冻结解码器，原 trip ID 对齐参考，非法生成进入全请求覆盖分母 | 否 |
| 初始化与冻结模块 | Qwen3-1.7B 本地认证预训练权重，冻结 BF16；重置 seed 42 附 LoRA，新增共享词行以独立 CPU seed 43 的 FP32 N(0,0.02²) 初始化 | 相同形状的冻结 BF16 骨干由 CPU seed 42 随机构造。LoRA 与新增词行仍采用同种子及同初始化，各臂预检 393 张量一致 | 仅冻结骨干权重来源变化 |
| reconstruction/VQ loss | 不适用，冻结 Encoder、四级码本和 Decoder | 不适用 | 否 |
| 新增 loss 与权重 | L = Σ CE(logits, 答案 token 含 EOS) / 单次更新的实际监督 token 数，权重 1，prompt 与 padding 忽略 | 同一 CE。无一致性、对比或蒸馏损失 | 否 |
| 训练数据与超参数 | 固定 Joint 1:1 任务日程，2 轮、1,616 步、103,308 次曝光、4,210,911 个监督 token。AdamW，lr 5e-4，weight decay 1e-4，β 0.9/0.999，ε 1e-8，裁剪 1，5% warmup 后线性衰减 | 相同数值，microbatch 2、累积 32、有效批 64；LoRA r16/α32/dropout .05，q/k/v/o/gate/up/down；BF16 骨干、FP32 LoRA/新词行；math SDPA，非重入梯度检查点 | 否 |
| 评估对齐与指标 | 7×2,605 VAL 按冻结 ID 和任务掩码匹配。给定路线/起终点/目的地/下一道路/出行类型/拥堵/异常停车上限依次 768/768/1/1/8/8/8 | 相同。生成 HTP8 E、有效 GPS、起终点道路合法性；目的地与下一道路 Acc@1/5、目的地距离误差（m）；三分类 accuracy/Macro-F1。同一单 seed | 否 |

## 启动与结果

3090s GPU 2，科研 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，调度 Git `771d1b5dabc199b67211a239b27ee73488dbe778`。使用 TRAIN 包 SHA-256 `d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5`、采样预检 SHA-256 `6027c7fc993d80ed96eb205533175d18f65216c1b4e7f03870791cf816272c92`，VAL 包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`。

```sh
bash /home/guozuyu/htp-private-h4-20261202.KpvPlv2y/run_h4_private_storage.sh sft-only /home/guozuyu/htp-private-h4-20261202.KpvPlv2y chengdu random_backbone 2 20261122_3090s_workflow_attempt203
```

工程回放 SHA-256 `9a4d9f523a177f9ce7208793b02e0eb218dfb578598bbddd04bc574f2a84f6a9`，393 个张量逐值一致，最大绝对差 0，回放前后 loss 同为 12.4579085121。正式首步 64 个样本、2,828 个监督 token、loss 12.4826046173，日程哈希 `3f3d5b45524df82caf5e26f9672c24e60917351300a62a8a0ad098fae134ba32`。验收前置为 GPU 空卡检查及同臂回放。早先 GPU 锁抵触的尝试以 75 退出，未启动训练。

正式清单 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/chengdu-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft/run.json`，同目录 `steps.jsonl` 记录逐步日志。官方程序在命名空间中使用 `artifacts/runs/chengdu/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft`；检查点保留在 NVMe。正式训练与独立终验仍待完成，之后运行七任务 VAL 并与成都预训练臂的已认证分数配对。

[Notion 正式训练记录](https://app.notion.com/p/429c24a261be8170b932e5e249f5e5b8)

## 2026-12-02｜正式前 100 步账目核验

3090s GPU 2，前 100 / 1,616 步逐步匹配冻结日程。每步 64 条，共 6,400 次任务样本曝光与 262,435 个监督 token，按实际监督 token 加权的训练损失为 5.285767。给定路线、起终点、目的地、下一道路、出行类型、拥堵、异常停车曝光分别为 1,590、1,660、597、618、646、645、644。每步损失与梯度范数有限。训练仍在进行，VAL 待独立终验。TEST 封存。

冻结日程 `artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1/joint_1_1_steps.jsonl` 的 SHA-256 为 `5a3307542b72fa6c18bb9338204659378042c3f7e972383110a806796ecb8af8`。正式日志 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/chengdu-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft/steps.jsonl` 前 100 行 SHA-256 为 `17870dcaed862a96c258b926fd1265bbeaa4720f5145ae2438febe398e42e2ff`。Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，seed 42。

## 2026-12-02｜H4 随机骨干适配器跨机接续核验

使用已完成的 Porto 随机骨干正式 run 作为参照，通过 3090s 到 4090s 传输并核验 13 个文件。4090s 的正式验证入口在 CPU 上按原初始化契约重建冻结骨干并恢复精确适配器，核对 118 个文件及 seed 42 的 2,422 条验证轨迹、7 项任务、16,954 个请求。验证模型调用和 GPU 小时均为 0。

- 参照训练清单 SHA-256 `3ef274d65fda9f20ee00326d83df45a6365d37ed6056531b197f29403f43ecb4`，终验 SHA-256 `0e84cf275666a6e98b1e5a6e57a880c32b8bbf95cc3eb9a6678c90f5bf399b7e`，参照收据 `artifacts/checks/stage4_porto_h4_random_backbone_4090s_transport_reference_seed42_20261202_attempt1.json`。
- 跨机脚本 Git `2c291af1ac4e3ac753d4466a22e8a404591687d9`，复现命令 `python3 -B -u stage_h4_primary.py --porto-reference porto random_backbone 20261122_3090s_workflow_attempt1`。成都真实 fit 待原 3090s 启动器 3964015/1273995372 独立终验成功。PID 74734 持续观察该启动器，等待后在 4090s 执行正式入口的 CPU 装配检验。成都 2,605 条七任务 VAL 待适配器终验和空闲 GPU，TEST 封存。

## 2026-12-02｜成都随机骨干第 500 步检查点核验

3090s GPU 2 的前 500 / 1,616 步逐批匹配冻结 1:1 七任务课表、样本数和 token 边界。累计 32,000 次任务样本曝光和 1,305,741 个监督 token，按 token 加权的训练损失 2.320864。随机骨干和 LoRA seed 42、共享新增行 seed 43。检查点状态字节与运行清单一致，冻结骨干由已绑定初始化契约重建。正式对照仍训练，终验后使用成都 2,605 条冻结 VAL，TEST 封存。

- 状态文件 1,193,302,493 字节，SHA-256 `699b72af3d39fddc013e681384dbe1a421c156cc21d415ad98ad9d73837a61d5`。步日志前 500 行 SHA-256 `5a098b48706848895438d567bb773a0e6ca0ebd23b6c317a0c79ccaa52f54b9b`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 核验收据 `artifacts/checks/stage4_chengdu_random_backbone_checkpoint500_seed42_20261202_attempt1.json`，复现脚本 `scripts/audit_chengdu_random_backbone_checkpoint500.py`。从科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"` 执行，`$fit` 为训练目录。

### 成都首 500 步随机骨干与预训练骨干同序训练比较

在 3090s CPU 上逐步配对原生 seed 42 成都 E3-a Joint 1:1 TRAIN。训练 Git 同为 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，训练合同字段与超参数一致，骨干初始化方案为唯一差异。两臂前 500 个 AdamW 优化步按同一冻结采样、任务和答案边界校验，均覆盖 32,000 次行程曝光、1,305,741 个监督 token、6,115,224 个上下文 token。按真实监督 token 加权的训练交叉熵，随机骨干 2.320864，预训练骨干 2.229843，随机减预训练为 +0.091021。随机骨干继续训练，七任务 VAL 待终验。TEST 封存。

- 预训练终验 SHA-256 `1c8e1168f030d613e81684d6bebe3a515f8ae3cfd990711d3a3d2053c8469d94`。随机前 500 步日志 SHA-256 `5a098b48706848895438d567bb773a0e6ca0ebd23b6c317a0c79ccaa52f54b9b`，与原检查点核验证据一致。预训练前 500 步日志 SHA-256 `8abd1df7ccff1f3f15df83ec220465479f08ca14854c2e71164a1da454b70a0d`，完整日志由已通过的终验 SHA-256 绑定。
- 复现脚本 `scripts/audit_chengdu_h4_backbone_matched_training.py`，从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$pretrained_fit" 500 < "$script"`。CPU 审计 GPU 小时和验证模型调用均为 0。
- 核验收据 `artifacts/checks/stage4_chengdu_h4_backbone_matched_training500_seed42_20261202_attempt1.json`，SHA-256 `c73adb28aea6c7c1d333957e74a358a0f0853a9cc9861038923adad58dcf7168`。

### 成都随机骨干首轮及两臂同序训练比较

3090s GPU 2 完成 808 / 1,616 步。核验冻结七任务日程的每个采样及监督边界，首轮 51,654 次任务行程曝光，2,103,859 个监督 token、9,868,736 个上下文 token，轮末批 6 项。随机骨干的首轮检查点状态为 1,193,302,493 字节，清单与实际文件 SHA-256 一致。两臂在各自 3090s 运行，同一课表、优化器、模型布局与 seed，骨干初始化方案是训练合同唯一变化。按真实监督 token 加权的首轮 TRAIN 交叉熵，随机骨干 1.895412，预训练骨干 1.785449，差 0.109963。随机臂已进入第二轮，冻结 VAL 2,605 条的七任务结果待终验。TEST 封存。

- 状态文件 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/chengdu-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft/checkpoints/epoch_001/state.pt`，SHA-256 `d325f2f1a2c2adfd36d65462b35e9594b83e5595e92e7457cd7a0c951f09decc`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 复现命令从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" < "$epoch_script"`，脚本为 `scripts/audit_chengdu_random_backbone_epoch1.py`。同序两臂执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$pretrained_fit" 808 < "$pair_script"`，脚本为 `scripts/audit_chengdu_h4_backbone_matched_training.py`。
- 随机和预训练前 808 步日志 SHA-256 分别为 `33ea46e4832dd30b9c59d95467da0c614784e7a9107eb788b038e2684d61ec0f` 和 `d643e43ee37820edb807fd591a064c9475b808dcdc3d5c636c303f401acb236d`。预训练完整日志由已通过的训练和终验清单绑定。
- 核验收据 `artifacts/checks/stage4_chengdu_h4_backbone_epoch1_seed42_20261202_attempt1.json`，SHA-256 `c939b5ed4c3aa2ebc63cdfcc7000d49cf0018cf6b9774c1f80bd7b04ff430877`。

### 成都随机骨干第 1,000 步及第二轮训练配对

3090s GPU 2 随机骨干第 1,000 / 1,616 步正式检查点通过验证。两臂在同一冻结七任务课表上逐步核对累计 63,942 次任务行程曝光、2,604,385 个监督 token，前 1,000 步按真实监督 token 加权的训练交叉熵分别为随机 1.744064、预训练 1.628763。第二轮前 192 步恰好为 12,288 次曝光及 500,526 个监督 token，对应随机 1.107906、预训练 0.970163。检查点与训练清单和状态文件 SHA-256 一致。随机臂继续运行，冻结 VAL 2,605 条和 TEST 安排沿用预注册范围，七任务 VAL 待终验。

- 状态 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/chengdu-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft/checkpoints/update_001000/state.pt`，SHA-256 `ea60210d45a58e706b4a51857da899926068c84c4e86623be03db2936ff6188b`。训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。运行档案和两臂原始日志摘要见收据。
- 在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$pretrained_fit" 1000 < "$script"`，脚本 `scripts/audit_chengdu_h4_backbone_matched_training.py`。
- 核验收据 `artifacts/checks/stage4_chengdu_h4_backbone_matched_training1000_seed42_20261202_attempt1.json`，SHA-256 `bbbf6aa35f0063d6931b6b325dc0c9d16f662d7c474992e4f48223b00b088679`。

### 成都随机骨干第 1,500 步和同序对照

3090s GPU 2 的随机骨干第 1,500 / 1,616 步检查点通过核验。两臂逐步重建冻结七任务课表和监督边界，比较相同 95,942 次任务行程曝光和 3,906,121 个监督 token 的训练交叉熵，随机 1.500319、预训练 1.382051。第二轮前 692 步的交叉熵为随机 1.039109、预训练 0.911147，同为 1,802,262 个真实监督 token。随机臂继续训练，余 116 步后进行独立终验和 2,605 条冻结 VAL。TEST 封存。

- 检查点 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/chengdu-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft/checkpoints/update_001500/state.pt`，实际文件 SHA-256 `b260f81df071a4e0126d1a1eb71155cf1f12557a281018e8ffe40ba9df5cfd25`。从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$pretrained_fit" 1500 < "$script"`，脚本 `scripts/audit_chengdu_h4_backbone_matched_training.py`。
- 核验收据 `artifacts/checks/stage4_chengdu_h4_backbone_matched_training1500_seed42_20261202_attempt1.json`，SHA-256 `487a1be4cc3bb0aacdbd99fde6207f9b4862b4d58b5be541e3e85c65b6528a12`。

### 成都随机骨干训练终验与完整训练配对

3090s GPU 2 在北京时间 09:18:55 完成随机骨干正式训练，1,616 步、两轮，合计 103,308 次任务行程曝光、4,210,911 个监督 token、19,733,857 个上下文 token。独立 CPU 终验通过，核验 159 个来源文件、五个检查点、393 个适配器张量，优化器布局一致，最终适配器逐元素等于第二轮终态。CPU 终验不占 GPU，TEST 封存。

| 同序 TRAIN 指标 | 随机骨干 | 预训练骨干 |
| --- | --- | --- |
| 两轮按监督 token 加权交叉熵 | 1.460062 | 1.341740 |
| 第二轮按监督 token 加权交叉熵 | 1.025372 | 0.898704 |
| 实际训练 GPU 小时 | 6.311073 | 6.051537 |

两臂均在 RTX 3090 训练，使用相同固定七任务课表、优化器、训练布局和 seed。结论限 TRAIN，随机臂的 2,605 条、七任务正式冻结 VAL 待双机队列派发，之后与已评分预训练臂配对。TEST 封存。

- 随机正式训练清单 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/chengdu-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft/run.json`，SHA-256 `d1d2f930a619451b091dec05cd4db0be589da223e5432563b7b51458029e5eb7`。独立终验 `/home/guozuyu/htp-private-h4-20261202.KpvPlv2y/checks-upper/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft_terminal.json`，SHA-256 `1d1153f7bd1cae1aa7e06da513bc6e686a6501f90ae068c22d2bb462afde5c98`。
- 随机最终状态 SHA-256 `301a3414c58ff797e08073dcad563883016b1b61f19e422ffc598eaa8739ce5a`，预训练独立终验 SHA-256 `1c8e1168f030d613e81684d6bebe3a515f8ae3cfd990711d3a3d2053c8469d94`，两臂训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$pretrained_fit" 1616 < "$script"`，脚本 `scripts/audit_chengdu_h4_backbone_matched_training.py`。
- 核验收据 `artifacts/checks/stage4_chengdu_h4_backbone_matched_training1616_seed42_20261202_attempt1.json`，SHA-256 `96898ec318a54b7f31ceee8cdd347898a978c6772417953f741a6f0d0a10eaab`。

### 成都随机骨干通过 4090s 验证准备

以已完成的 3090s 第 203 次正式运行作为来源，向 4090s 复制并核验 13 个文件。训练清单和独立终验文件在两台机器上的 SHA-256 一致，分别为 `d1d2f930a619451b091dec05cd4db0be589da223e5432563b7b51458029e5eb7` 和 `1d1153f7bd1cae1aa7e06da513bc6e686a6501f90ae068c22d2bb462afde5c98`。在 4090s CPU 上以 seed 42 重建冻结随机骨干并加载正式适配器，核验 118 个来源文件及冻结验证请求。成都 2,605 条 VAL、七项任务合计 18,235 个请求。GPU 小时和验证模型调用均为 0。两台机器均具备运行条件，正式推理仍进入空卡队列。TEST 封存。

- 4090s 收据 `artifacts/checks/stage4_chengdu_random_backbone_4090s_val_ready_seed42_20261202_attempt1.json`，SHA-256 `a997e50de3f65e003e2fd81b2d2d162535b30b97e5708c345c337b5be9c078ea`。冻结验证预检 SHA-256 `ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4`。
- 来源训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，4090s 科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，跨机核验脚本 Git `2c291af1ac4e3ac753d4466a22e8a404591687d9`。复现命令为 `python3 -B -u stage_h4_primary.py chengdu random_backbone 20261122_3090s_workflow_attempt203`。

### 成都随机骨干启动七任务正式 VAL

3090s GPU 2 接续已终验的随机骨干，开始时间北京时间 15:14:33，launcher `1168880/1278436697`。seed 42，2,605 条原生冻结 VAL，每条七任务，共 18,235 个请求。15:42 的给定路线批日志记录 1,904 条。待完整推理和 CPU 独立评分后，用同一验证 ID 与成都预训练骨干配对。TEST 封存。

```bash
uv run --frozen python -m htp_reproduction.stage4_pilot10_val_inference --gpu 2 --train-packet artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1 --val-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56 --val-preflight artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json --val-preflight-sha256 ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4 --terminal artifacts/checks/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt203_sft_terminal.json --terminal-sha256 1d1153f7bd1cae1aa7e06da513bc6e686a6501f90ae068c22d2bb462afde5c98 --output artifacts/inference/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt1_val
```

3090s 科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，调度 Git `650c8236dd54af60c634a2ae724ef2ff0f04fd65`。VAL 任务预算沿用正式预检，终验 SHA-256 与两机核验收据一致。

### 两种骨干停止规则与已生成轨迹的复核

随机骨干从模型配置继承 EOS `[151645]`，预训练骨干继承 `[151645,151643]`。两城沿用同一冻结验证包与任务预算。已完成任务的记录配置逐项比较，生成参数唯一差异为 `eos_token_id`。使用 3090s 的 Transformers 4.57.6 重建本批次对应的实际处理器。给定路线和起终点均为同样的 temperature、top-k、top-p 处理器，三项分类均为贪心。两臂原生长度上限和其他停机条件一致。目的地及下一道路对一个位置做道路排序。

逐条比对输出行程 ID、停止标记、分片及批日志 SHA-256。Porto 随机臂五项生成任务共 12,110 条，额外 EOS token `151643` 出现次数为 0。采用统一双 EOS 时，这些已记录序列的停止位置一致。Porto 预训练臂原本就在双 EOS 下运行，其中起终点任务 106 行以该 token 停止。成都随机臂目前只完成 2,605 条给定路线，额外 token 计数也为 0。成都其余任务完结后会按原验证全量自动复核。此次 CPU 核对使用已记录输出，正式模型调用和 GPU 小时均为 0。TEST 封存。

- 4090s 部分验证范围收据 `artifacts/checks/stage4_h4_backbone_shared_eos_audit_seed42_20261202_porto_complete_chengdu_given_route.json`，SHA-256 `feb0613de4ba6509ae1b35b96911a2ee545268141ff132f6036f77c63f6dcd7e`。已完成任务的分片和批日志逐一绑定，成都运行清单 SHA-256 对应核验时的快照。
- 在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - < audit_h4_backbone_eos_coverage.py`。科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，核验脚本 Git `5b62d2c26b9e81e604ab9bc4fa6c76926a6edaf9`，Transformers 实际生成源码 SHA-256 `55fd5c50aa785e226afa03e4507b8d27c0328714c0bd048bc60af9e8813a1173`。末轮接续 `python3 -B -u watch_h4_backbone_eos_audit.py`，Git `fe382aa144bc7ed01eef2f875274145c48b3bd8e`。

### 成都随机骨干给定路线子任务独立评分

3090s GPU 2 原任务的完整 163 批、2,605 条冻结预测已保存。4090s 复核所有输出分片、批时间账本和同一冻结提示身份，使用 E3-a 正式 CPU 解码器及原 HTP8／物理指标代码。2,605 条均可解码，无达到生成上限样本。对比成都同一冻结给定路线人群的预训练骨干，随机与预训练的 HTP8 综合误差分别为 **0.074424** 和 **0.076339**。平均生成 token 分别为 68.8752 和 66.2495，PR Wasserstein 为 4.4931 m 和 4.2544 m，最长停车 JSD 为 0.130757 和 0.173085。只有给定路线适用本次评分，其余六任务及正式七任务汇总仍在运行。TEST 封存。

- 原任务运行快照 `artifacts/checks/stage4_chengdu_e3a_pilot10_joint_1_1_random_backbone_20261122_3090s_workflow_attempt1_val_given_route_snapshot_seed42_20261202_attempt1.json`，SHA-256 `e9f4291cee437554dc55a3701d1dda95617a25d145717b3b2967984a8d76e401`。四个给定路线文件与快照逐一核对。主运行清单由原七任务推理继续写入。
- 4090s CPU 子任务评分为 `artifacts/diagnostics/stage4_chengdu_e3a_random_backbone_complete_given_route_task_score_seed42_20261202_attempt1.json`，SHA-256 `321dec307d2ab4dfabf92d8f7dc54f2b2df768b076a8d1e499d5bc7c6b869eb2`，验证 336 个来源，GPU 小时和正式模型调用为 0。同城预训练正式 G 评分 SHA-256 `9ce5e20fcb7060dc136920b7e603a95ca0a9b6d58cc93d68aa54a5b323a0abac`。正式七任务评分完成后复核给定路线的逐指标一致性。
- 子任务核验脚本 Git `024c7a84cbe7d0fedbf8bb63d88c40045e72222f`。从 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - chengdu --snapshot "$snapshot" --snapshot-sha256 e9f4291cee437554dc55a3701d1dda95617a25d145717b3b2967984a8d76e401 < score_h4_completed_given_route_task.py`，`$snapshot` 为上列快照。4090s 科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

## 2026-12-02｜两城七任务冻结 VAL 配对完成

两城使用相同的冻结 E3-a Tokenizer 和 Qwen3-1.7B 布局，分别将原 Qwen 权重与同规模随机权重作为冻结骨干。原生整趟 10% TRAIN／VAL，seed 42，Joint 1:1，两轮。成都每臂 1,616 步、4,210,911 个监督 token，验证 2,605 条整趟、18,235 个请求。Porto 每臂 1,606 步、3,905,766 个监督 token，验证 2,422 条整趟、16,954 个请求。两臂训练和推理均使用 RTX 3090。TEST 封存。

| 指标 | 成都随机 | 成都预训练 | Porto 随机 | Porto 预训练 |
| --- | --- | --- | --- | --- |
| 给定路线 HTP8 E | 0 | 0.1 | 0 | 0.1 |
| 给定路线 GPS 可解码覆盖 | 100.00% | 100.00% | 100.00% | 100.00% |
| 给定路线 PR Wasserstein（m） | 4.4931 | 4.2544 | 4.1197 | 4.0297 |
| 给定起终点 HTP8 E | 0 | 0.2 | 0 | 0.1 |
| 起终点 GPS 可解码覆盖 | 98.08% | 27.60% | 99.13% | 61.73% |
| 起终点双道路命中 | 0.61% | 27.14% | 7.84% | 61.15% |
| 合法且双道路命中 | 0.61% | 21.42% | 7.84% | 56.40% |
| 目的地 Acc@1 | 4.03% | 8.91% | 13.21% | 17.38% |
| 目的地 Acc@5 | 7.10% | 14.78% | 32.04% | 37.41% |
| 目的地平均距离（m） | 4283.69 | 2756.02 | 885.90 | 746.66 |
| 下一道路 Acc@1 | 2.06% | 54.96% | 19.25% | 70.30% |
| 下一道路 Acc@5 | 6.09% | 73.35% | 36.00% | 83.54% |
| 出行类型 macro-F1 | 0.6098 | 0.5025 | 0.4412 | 0.2766 |
| 拥堵 macro-F1 | 0.4900 | 0.4900 | 0.5270 | 0.4914 |
| 异常停车 macro-F1 | 0.4830 | 0.4830 | 0.4949 | 0.4833 |

下一道路的 Acc@1/5 只纳入有后续道路标签的旅程，成都 2,480、Porto 2,364。双道路命中与 GPS 解码覆盖按全部冻结请求计，HTP8 空间分数使用存在可用生成几何的轨迹。目的地指标包含全部固定 trip，距离为预测道路半弧长中点到原始最后 GPS 的大圆距离。三类理解任务使用各自有标签的冻结样本计算 macro-F1。

预训练在两城均提高下一道路 Acc@1，成都增加 52.90 个百分点，Porto 增加 51.06 个百分点。目的地 Acc@1 和起终点双道路命中也均提高。预训练的起终点 GPS 可解码覆盖分别下降 70.48 和 37.41 个百分点，同时两城出行类型 macro-F1 下降。成都给定路线及起终点 HTP8 E 均上升，Porto 两项均下降。两城每个条件均为单 seed 的冻结 VAL。 两城冻结主干初始化对照已完成。第 16 项的结论按任务记录。

| 成本 | 成都随机 | 成都预训练 | Porto 随机 | Porto 预训练 |
| --- | --- | --- | --- | --- |
| 训练 GPU 小时 | 6.311073 | 6.051537 | 5.834635 | 5.776759 |
| 验证推理 GPU 小时 | 1.748656 | 4.042448 | 0.960205 | 2.683221 |

### 停止规则和输出核验

随机骨干继承 EOS [151645]，预训练臂使用 [151645, 151643]。独立 CPU 核对 25,135 条随机骨干生成记录，成都 13,025 条、Porto 12,110 条，额外 token 151643 的出现次数均为 0。其余生成配置与 logits 处理器一致，统一采用双 EOS 会保留这些随机骨干输出的实际停机位置。两项道路排序无生成停机规则。预训练臂以额外 token 结束的起终点请求为成都 130、Porto 106。

- 两城完整停止规则核验收据 `artifacts/checks/stage4_h4_backbone_shared_eos_audit_seed42_20261202_two_city_final.json`，SHA-256 `970e17c368723a9d2bcac8d869dd308011811679582148b92a729b922daa961c`。在 3090s 科学工作区运行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - < audit_h4_backbone_eos_coverage.py`。脚本 Git `5b62d2c26b9e81e604ab9bc4fa6c76926a6edaf9`。
- 成都随机臂于北京时间 17:01:55 结束正式推理，独立验证七项各 2,605 条。4090s 正式给定路线评分与先行子任务的 15 个字段逐项完全一致（解码耗时另记）。4090s 的 CPU 评分、比较和停止规则核验均使用 0 GPU 小时。

| 城市和骨干 | 推理清单 SHA-256 | G 评分 SHA-256 | U 评分 SHA-256 |
| --- | --- | --- | --- |
| chengdu random | `b3a8576815516b97e7355182934502856fca229a9ba90eab5a8a8dafafe11c28` | `a0ffde20b7a85e8fc2458ae4e0f8aef91f0eaff50629b0caedddf5f20cdcc6a9` | `a3aa108a592565f56ff3b806503bd2b67edae293273e120ef3ba7e18bd611a4f` |
| chengdu pretrained | `6ff7acf796fce442f83916cb011ee139b6a36c6a5dedf5d539be4a0b58bd2c4f` | `9ce5e20fcb7060dc136920b7e603a95ca0a9b6d58cc93d68aa54a5b323a0abac` | `c2cda8978d3b84fbbdf12dd0f36a419bf353fc23739545baa6917b89e33ca4ba` |
| porto random | `e3fd239b068a128a607529e7273ff4b46daa84422025f0a3045ebc445f8f3181` | `1c0bb8fd12011b0c39ce81c57d40c840aeb8a66eefcbc6108d2b7122c4960e90` | `8f94edf106340fb86edbea2258d4fdb0a44332eff72f263c009b51008d13be8d` |
| porto pretrained | `b27a079daeb2da61e3bb0d1ef16a651538da6c93c7e01edb2e444e82f4821f9c` | `fd8926f412fc11999d78e0333be62dc6b0ade0640a38ee193d71f77b5b3fc33e` | `c3cfde90ea2ae1a9ee6302e4fc84e4378ecd9958eedc1ae0d08f680111877a15` |

- 成都对照 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_backbone_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `5d64f3322b92b40b3765e41c289580750d8108fce9239c10cb11a41c6a67a4ef`。
- Porto 对照 `artifacts/diagnostics/stage4_porto_e3a_pilot10_backbone_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `165f12ae39f15c1dd02dde81c05c6939af565af815716d7f08fa5786ca1ff81b`。
- 3090s 训练与推理科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。4090s 评分科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。经 `transfer_stage2_portable_val.py --protocol h4 --inference-run "$inference"` 逐文件校验原输出后，运行 `bash scripts/score_stage4_pilot10_val_cpu.sh "$inference"`。完整对照命令均绑定在比较文件的 `command` 字段。
