# 阶段四新 RQ token 初始化对照

在同一冻结 Qwen3-1.7B、LoRA 接口、H4 TRAIN 样本与更新顺序上，比较 480 个新 RQ 行的初始化。两臂的 32/64/128/256 个原子符号按码本 ID 准确映射到已认证词表。其余路段、时长、特殊 token 行与所有 LoRA 初值一致。每次只比较同城同 E3 变体、同 H4 任务配比及同一冻结 VAL。TEST 封存。

码本来自固定 10% TRAIN 上已认证的 100 轮 tokenizer 终态，原四层 64 维向量不重新训练。投影用 NumPy SeedSequence(42).spawn(2) 第一子流构造 2048×64 高斯矩阵，薄 QR 后固定列符号。把所有码本向量映射到 Qwen 词向量空间，再共同缩放到 RMS L2 = 0.02×√2048。随机对照由第二子流的独立高斯方向配上每个投影行的 L2 范数。该设计测量方向及整体几何的贡献，两个对照共享逐行范数信息。六组 QᵀQ 最大绝对误差 8.88e−16，写盘 FP32 后两臂行范数最大绝对差 2.38e−7。

| 城市和变体 | 输出 attempt | run.json SHA256 |
| --- | ---: | --- |
| Chengdu E3-a | 1 | `94c2ca0e7a72b4982f2245c3d3be69afd2a65795dbf105c1203a23c4a6a1b915` |
| Chengdu E3-b | 1 | `65380d855beec32cc0fb253fc88d0473d854d0e1ccdbc64a1b0b01b3e9f5522a` |
| Chengdu E3-c | 2 | `1a6eddf9a4480cce982f3635cfd090cc14e40d39e11a1752005cc37a47feb516` |
| Porto E3-a | 1 | `24f18c0487ce69bc08ac75b6c6bde50115cd0487cb01aa0ef9d1e09db0f852ab` |
| Porto E3-b | 1 | `0231b1fb564c1d4c4e7cc9e8588f589b60b8e8afa6caa654e6c0b7d4002bab16` |
| Porto E3-c | 2 | `7b720c27bbc9869cfb15c3dc7bec6d5b0fc8a9a30148259607ac41ba26b30571` |

两城 E3-c 的 attempt1 在覆盖类型检查处失败。独立证书保存的是总条数，依照真实 TRAIN+VAL 数修复后重跑。六份真实矩阵两种初始化均通过验收和绑定。工程 CPU 正反向用缩小 Qwen 验证只更改精确的共享行，可梯度更新；适配器读回的参数及匹配配置下的 logits 与原运行一致。正式 GPU 训练与验证尚未执行。

## 执行入口

在 4090s 权威工作区执行。矩阵生产 Git `b88277542e41a35eab6694bd87077662293c816a`，训练和终态核验 `49cf5b386b8793d08e4334116fa9eb24e17edd2a`，比较 `2fe3a1cc230471266b782a528a28bd4ab1d7182b`。

```sh
packet="artifacts/stage4_train_packets/stage4_${city}_${variant}_pilot10_train_packet_seed42_20261122_attempt1"
init="artifacts/checks/stage4_${city}_${variant}_pilot10_token_initialization_seed42_20261122_attempt${attempt}"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage4_pilot10_token_initialization --packet "$packet" --packet-sha256 "$(sha256sum "$packet/run.json" | cut -d' ' -f1)" --output "$init"
```

在既有 H4 engineering 和 full 命令上都加上 `--token-init "$init" --token-init-sha256 "$init_sha" --token-init-scheme "$scheme"`。两种 scheme 取 `random`、`projected`，各自使用独立目录和适配器。终态通过后走原七任务 VAL。待两份正式 G/U 评分都有结果，使用同一比较入口。

```sh
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_token_init_compare \
  --random "$random_g_run_json" "$random_g_sha" "$random_u_run_json" "$random_u_sha" \
  --projected "$projected_g_run_json" "$projected_g_sha" "$projected_u_run_json" "$projected_u_sha" \
  --output "$paired_report"
```

[Notion 逐项验收](https://app.notion.com/p/41fc24a261be81be9e0ad3b3646b4eea)

## 2026-12-02｜Porto 两项新增词初始化双机排队

Porto 随机与投影两臂分别通过 TRAIN、采样预检、初始化表及同一七任务 VAL 输入核验。3090s 随机方案位于 `/home/guozuyu/htp-private-h4-20261202.CTE33ZaG`，候选 `20261122_3090s_workflow_attempt202`。投影方案位于 `/home/guozuyu/htp-private-h4-20261202.13pNHV6O`，候选 `20261122_3090s_workflow_attempt203`。固定 cohort TRAIN 51,377 / VAL 2,422，seed 42。02:33 CST 暂无空卡，两项仍在排队。

队列优先用 4090s，也可在 3090s 空卡上用独立 NVMe 写训练与检查点。官方启动脚本、`uv run --frozen` 和独立 CPU 终验照常执行，终验通过后把带哈希的适配器、训练日志和终验凭据发布到规范路径，再接七任务 VAL 及评分。TEST 封存。3090s 科研代码 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，调度 Git `771d1b5dabc199b67211a239b27ee73488dbe778`，存储启动脚本 SHA-256 `68f470ce57c0cf4dfde4a09e97daf121e9630b939774beb5845a80b79e3144c0`。

3090s 读回的 TRAIN 包 SHA-256 `a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb`，两臂同源初始化清单 `24f18c0487ce69bc08ac75b6c6bde50115cd0487cb01aa0ef9d1e09db0f852ab`，VAL prompt 包 `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`。

## 2026-12-02｜Porto 投影词行正式训练 attempt220

3090s GPU 1 接续成都 Joint 验证释放的资源。工程回放检查 393 个张量，差异为 0，原始与恢复损失均为 19.2550596653，耗时 0.032675 GPU 小时。正式训练第 1 步含 64 个任务样本、2,204 个监督 token，训练损失 19.003713。已观察到第 14 / 1,606 步继续运行，随机方向对照仍排队。此轮在 3090s 的独立 NVMe 保存检查点；此前 4090s 的工程尝试在 GPU 占用复查退出且无正式更新。正式 VAL 和配对待训练终验。

| 方法组成 | 随机方向对照 | Porto QR 投影臂 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | Porto 原生整趟轨迹为抽样及分区单位。每个 SFT 样本为一趟轨迹的一项问答。固定 H4 生成与理解 1:1。 | 同一文档化样本流。TRAIN 51,377 个唯一 trip，VAL 2,422，TEST 封存。 | 无 |
| 视图构造与覆盖范围 | 给定路线、起终点及三项分类使用完整原生轨迹。目的地和下一道路取原 N 点的前 floor(4N/5) 个点，前缀单独匹配与编码。请求按可支持状态保留。 | 同一索引、时间边界、匹配及前缀规则，沿用原生 15 秒，无插值。 | 无 |
| 输入特征与单位 | GPS 经纬度以度计，按 Porto MBR 逐轴归一，FP32 B×T×2，保留有效长度。Qwen 输入道路 ID、完整 RQ4、长度标志和任务文本，VAL 左填充和注意力掩码。 | 同一词表和提示。给定路线提供道路序列，起终点提供公开首尾道路、当地出发时刻、日类、城市及 15 秒间隔。 | 无 |
| Encoder／downsampling | 冻结 E3-a U-Net，基础通道 64、倍率 1/2/2/4、每层 2 个残差块、三次 stride 2，投影至 64 维。在有效点内编码。 | 同一 tokenizer 第 100 轮终态，SHA-256 d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334。 | 无 |
| Token 时间／空间支持 | 每个运动 tuple 的下采样步幅为 8 个原生点，尾部向上取整并保留三层奇偶位。道路 ID 单独编码。 | 同一支持和编码语法。 | 无 |
| Quantizer／codebook | 四层残差平方欧氏最近邻，32/64/128/256 个 64 维码本向量，保留完整 tuple。原量化使用直通估计，当前码本冻结。 | 仅把既有 480 个码向量用于初始化对应 Qwen 词行。 | 无 |
| Decoder 与输出时间锚点 | 给定道路取公开几何，起终点用模型生成的道路。冻结解码器输入道路几何、RQ4 和奇偶位，预测归一化路段比例及二维偏移，按 TRAIN 统计反归一恢复经纬度。点数逐级 n←2n−bit，时间 0、15、30…相对秒。 | 同一解码语义。当前处于训练阶段，未执行解码。理解任务解码 GPS 不适用。 | 无 |
| 初始化与冻结模块 | 同一冻结 BF16 Qwen3-1.7B。NumPy SeedSequence(42) 第二子流独立高斯方向，逐行缩放至对应投影行 L2 范数。 | 第一子流生成 2048×64 高斯矩阵，薄 QR 后按 R 对角固定列符号，码向量乘 Q 的转置，整体缩放至 RMS L2＝0.02×√2048。逐行范数最大差 2.38e−7。非 RQ 新增行与 LoRA 初值共享。两臂训练 FP32 新词行和 LoRA，r16、α32、dropout 0.05，作用于 q/k/v/o 与 gate/up/down。 | 480 个 RQ 词行方向 |
| Reconstruction／VQ loss | 不适用。轨迹 tokenizer、量化器及解码器冻结。 | 不适用。 | 无 |
| 新增 loss 与权重 | L＝本步答案与 EOS 的交叉熵总和／实际监督 token 数，共同权重 1，输入与填充掩码。 | 同一损失公式。 | 无 |
| 训练数据与超参数 | seed 42 固定 10% 原生整趟，生成:理解 1:1 的冻结任务配额。同一有效批 64（微批 2、累积 32，轮末 50），两轮 1,606 步，102,756 次曝光，3,905,766 监督 token。AdamW LR 5e−4、weight decay 1e−4、β 0.9/0.999、ε 1e−8、裁剪 1、5% warmup 后线性衰减，math SDPA。 | 始终复用同一 TRAIN 包、课表、模型、预算及裁剪。本臂 3090s GPU 1。 | 初始化方向为比较变量 |
| 评估对齐与指标 | 同一 Porto VAL 2,422 条，每臂七项 16,954 请求，batch 16，生成上限 768，目的地／下一道路 1，分类 8。生成 HTP8、PR-W、JSD 和有效覆盖，理解 Acc@1/5、距离误差和 Macro-F1，另核对训练收敛与四级词行位移。 | 同一 VAL ID、提示、预算与评分。两臂全部通过正式终验并完成配对后给实验组结论。 | 无 |

- 正式 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。TRAIN 包 SHA-256 `a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb`，SFT 预检 `a535ddd3b3c3def1533ef3f4e594f4260170593cc4292a8a8bd239a556932534`，初始化表 `24f18c0487ce69bc08ac75b6c6bde50115cd0487cb01aa0ef9d1e09db0f852ab`，矩阵 `e248267133b026558f0efa52642a435f4fdb1f911023e37e99861dd3b4ce2a48`，VAL `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`。
- CPU 独立终验待运行。工程清单 `/home/guozuyu/htp-private-h4-20261202.13pNHV6O/checks-upper/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_engineering/run.json`，SHA-256 `7f676e06644d856db5c08391237f45423c5bbfc0897dc503cf5e7acb18577c15`。正式运行及 `steps.jsonl` 位于 `/home/guozuyu/htp-private-h4-20261202.13pNHV6O/porto-upper/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft`。外层日志 `artifacts/logs/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft_nvme.launcher.1RPohe22.log`，PID 31528/1274582592，调度 Git `771d1b5dabc199b67211a239b27ee73488dbe778`。

```bash
bash /home/guozuyu/htp-private-h4-20261202.13pNHV6O/run_h4_private_storage.sh sft-only /home/guozuyu/htp-private-h4-20261202.13pNHV6O porto projected_tokens 1 20261122_3090s_workflow_attempt220
```

### 第 100 步采样与初始化核验

3090s GPU 1 的 Porto QR 投影 token 正式训练前 100 / 1,606 步与冻结七任务课表逐批一致，64 条任务样本每步，累计 6,400 次曝光和 243,425 个监督 token，按监督 token 加权训练损失 6.666946。生成两任务各 1,601 和 1,616 次，理解五任务逐项计数保存在收据。输入题目和目标边界逐批核验，所有损失与梯度范数均有限。运行合同绑定投影表和 480 个 RQ 新词行，TEST 封存。

- 步日志前 100 行 SHA-256 `b725f983e013fe0a7e97156a27cf1d115ccb46538fda3edf00bc27d968ed5074`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。复现脚本 `scripts/audit_porto_projected_tokens_first100.py`，在科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"` 执行。
- 核验收据 `artifacts/checks/stage4_porto_projected_tokens_first100_seed42_20261202_attempt1.json`。正式终验与 2,422 条 VAL 的七任务推理待训练完成。

### Porto QR 投影终验后的 4090s 备用加载

本地观察器 2865 已接上实际 3090s 私有 NVMe 训练 launcher `31528/1274582592`。训练编号 `20261122_3090s_workflow_attempt220` 保持，训练 GPU 1。接续不占 GPU。观察器只接受 launcher 成功退出，并复核正式 1,606 步与独立终验；自动把 11 个带 SHA-256 的适配器和词表文件、训练和终验清单同步到 4090s。通过正式入口的 CPU 检查须加载同一模型，严格覆盖固定 seed 42 Porto VAL 2,422 条行程、七任务 16,954 个请求。此时产生备用就绪凭据，尚无正式模型预测。

- 观察命令 `python3 -B -u watch_porto_projected_primary.py`，本地日志 `porto_projected_primary_follow.log`，Git `94ada4d1d17d76c7a6fee784708a967befb23f4e`。复用传输与 CPU 加载核心 Git `2c291af`，其同一流程已用 Porto 随机骨干正式适配器实测。预计就绪收据 `porto_projected_tokens_4090s_ready.json`。现有 H4 训练和 GPU 队列继续运行，Porto 随机方向待空卡。TEST 封存。

### H4 接续原有训练和双机验证

调度进程 7464 接续正在 3090s GPU 1 训练的 Porto QR 投影分支和 GPU 2 训练的成都随机骨干分支。交接前后两个 launcher PID 与起始 tick 分别为 `31528/1274582592`、`3964015/1273995372`，对应 CUDA 进程 `38431`、`3984726`，训练继续。经过独立终验后，这两个分支优先使用 4090s 已通过 CPU 加载检查的同一适配器，也可在 3090s 发布同一适配器后使用空卡。两机均沿用固定七任务 VAL。Porto 随机 token 对照仍在训练队列，优先 4090s。

- 接续 Git `650c8236dd54af60c634a2ae724ef2ff0f04fd65`，命令 `python3 -B -u resume_private_h4_validation.py --dispatch`，本地日志 `dispatch_dual_h4.log`。调度模拟覆盖两个已有 fit、缺失随机对照从队列派发、双机单次验证及两组评分回调。实际两机尚无空卡。TEST 封存。

### Porto QR 投影第 500 步检查点核验

3090s GPU 1 的正式第 500 / 1,606 步已保存。用冻结 TRAIN 课表逐批核对前 500 个优化步的七任务、输入和答案边界。合计 32,000 次任务行程曝光、1,212,218 个监督 token、6,596,611 个上下文 token，按真实监督 token 加权的训练交叉熵 2.121765。逐字节核对 481,434,077 字节状态文件、检查点与训练清单，均一致。初始化凭据与 QR 投影词行矩阵继续按固定哈希校验。正式训练已超过 500 步，随机方向对照仍待 GPU。TEST 封存。

- 状态文件 `/home/guozuyu/htp-private-h4-20261202.13pNHV6O/porto-upper/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft/checkpoints/update_000500/state.pt`，SHA-256 `9bb194555839645e39129c651c7bbd99de2569c0ed762f5d6be55f61ce62516b`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 前 500 步日志 SHA-256 `f19adfde8da28a1fac486b2c94396420b4d7ac1a9a66836f04c26f0b523d7100`。复现脚本 `scripts/audit_porto_projected_tokens_checkpoint500.py`，从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage4_porto_projected_tokens_checkpoint500_seed42_20261202_attempt1.json`，SHA-256 `5c8ac4195e9d7d9937937e616ad68e452b8e9ef7fbb3cca622f7ff26c7ab61cd`。

### Porto QR 投影首轮 803 步核验

3090s GPU 1 完成首轮 803 / 1,606 步。逐批匹配冻结七任务课表和真实监督边界，51,378 次任务行程曝光、1,950,740 个监督 token、10,600,775 个上下文 token，轮末批 50 项。按监督 token 加权首轮训练交叉熵 1.593390。QR 初始化收据及词行矩阵固定哈希核对通过。首轮状态 481,434,077 字节，实际 SHA-256 与训练及检查点清单一致。已进入第二轮，Porto 随机方向对照等待空卡，TEST 封存。

- 状态 `/home/guozuyu/htp-private-h4-20261202.13pNHV6O/porto-upper/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft/checkpoints/epoch_001/state.pt`，SHA-256 `d300656ff8bff9195e91c015e96ebf57f7bbe57bb33c2f85ec11257107ddbe8c`，步日志前 803 行 SHA-256 `0433af9fd6ffbba50f46da0bc434028a63534e87b1bff795755b84c175675377`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。复现脚本 `scripts/audit_porto_projected_tokens_epoch1.py`。

- 在对应科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage4_porto_projected_tokens_epoch1_seed42_20261202_attempt1.json`，SHA-256 `9581ce0eb88a45435849660a1a62410358e46d18b0f80092f2dbebaa137415cf`。

### Porto QR 投影新词行的训练及终验

3090s GPU 1 的正式第 220 次运行完成了两轮 1,606 步，训练 5.820437 GPU 小时。独立 CPU 终验通过，并与两个轮末检查点绑定。训练固定 Porto 51,377 条原生 TRAIN 和同一 Joint 1:1 课表，seed 42，验证固定 2,422 条七任务 VAL，TEST 封存。

- 科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。3090s 正式运行清单 `/home/guozuyu/htp-private-h4-20261202.13pNHV6O/porto-upper/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft/run.json`，SHA-256 `593ca95ad386e3e419b0dc64062cbeb3c40498b64f53572262957186554c6a50`。第二轮检查点 SHA-256 `4ee91e6c4d1a006d2d8f25e7cde70dfdeaa68e2b384809effec7a402d5cda22c`。
- 终验入口 `CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.verify_stage4_pilot10_joint_sft`，按训练包、流式预检和正式 fit 的路径及 SHA-256 加载。3090s 终验结果 `artifacts/checks/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft_terminal.json`，SHA-256 `62ac469c46e4dab69043e7058934cecf677382ec49e30445b830a4b32c08b072`。随机方向对照已经进入同样的工程与训练流程，投影臂七任务验证继续等待空卡。

### Porto 投影词行启动七任务正式 VAL

4090s CPU 复原准确适配器，核验 13 个跨机文件与 118 个评估来源文件，认证 2,422 条原生 VAL、七任务 16,954 请求。收据 `artifacts/checks/stage4_porto_projected_tokens_4090s_val_ready_seed42_20261202_attempt1.json`，SHA-256 `51b7848f166aaabf3e2393046f42fd84ad30df0bf068d86838c6f7b450bd60cc`，CPU 无正式模型调用或 GPU 小时。

3090s GPU 3 开始实际 VAL，时间 15:19:49 CST，launcher `1184505/1278468220`，seed 42，batch 16。给定路线已写出全 2,422 条，起终点已写出前 80 条，其他任务由同一正式程序顺序处理。TEST 封存。3090s 科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，4090s CPU 就绪检查 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

```bash
uv run --frozen python -m htp_reproduction.stage4_pilot10_val_inference --gpu 3 --train-packet artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1 --val-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7 --val-preflight artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json --val-preflight-sha256 ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4 --terminal artifacts/checks/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft_terminal.json --terminal-sha256 62ac469c46e4dab69043e7058934cecf677382ec49e30445b830a4b32c08b072 --output artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val
```

### Porto 随机方向新词行训练启动

与 [Porto QR 投影对照](https://app.notion.com/p/429c24a261be81778b68cedc7673edf5) 使用同一 E3-a Tokenizer 和七任务课表。

| 方法组成 | 随机方向正式臂 | 配对条件 |
| --- | --- | --- |
| 样本物理单元 | Porto 按原生整趟固定抽样。SFT 样本为一趟的一项问答 | TRAIN 51,377，VAL 2,422，TEST 封存 |
| 视图构造与索引对齐 | 给定路线、起终点和三项分类使用完整轨迹。目的地与下一道路用前 floor(4N/5) 点，单独匹配与编码 | 同样的原生 15 秒采样和每任务冻结索引 |
| 输入特征与单位 | 原 GPS 度数按固定 Porto MBR 归一，有效长度随样本保留。Qwen 接收任务提示、道路 ID、RQ4 和长度标志 | 给定路线使用公开道路序列。起终点使用公开首尾道路及当地出发时刻、日类、城市、采样间隔 |
| Encoder／downsampling | 已冻结 E3-a U-Net，基础通道 64，倍率 1/2/2/4，每层 2 个残差块，三次 stride 2，输出 64 维 | 同一第 100 轮终态 SHA-256 `d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334` |
| Token 时空支持 | 一个 RQ tuple 对应步幅 8 个原生点。边界向上取整并保留三层奇偶位。道路 ID 独立编码 | 同一支持与语法 |
| Quantizer／codebook | 冻结四级平方欧氏残差量化，码本大小 32/64/128/256，64 维，保留完整 tuple | 两臂使用同一码本 |
| Decoder 与时间锚点 | 给定路线使用公开道路，起终点用生成的道路。由道路几何、RQ4 和奇偶位恢复道路比例及二维偏移，按 TRAIN 统计反归一化至 GPS。长度逐级 n←2n−bit，时间 0、15、30…相对秒 | 理解任务 GPS 解码不适用 |
| 初始化与冻结模块 | 冻结 Qwen3-1.7B BF16。NumPy SeedSequence(42) 第二子流为 480 个 RQ 新词行生成独立高斯方向，并逐行匹配投影行 L2 范数 | QR 臂用第一子流的 2048×64 高斯矩阵、薄 QR 和对角符号固定，原码投影至 2048 维，整体 RMS 范数为 0.02×√2048。其余词行及 LoRA 初值共享。训练 FP32 LoRA 与新词行 |
| reconstruction／VQ loss | 不适用。Tokenizer 与解码器冻结 | 同一 |
| 新增 loss 与权重 | 答案和 EOS 的 CE 之和除以每次更新真实监督 token 数，权重 1。掩蔽提示和填充 | 同一 |
| 训练数据与超参数 | seed 42，Joint 1:1，2 轮、1,606 步、102,756 次曝光、3,905,766 个监督 token。有效批 64，微批 2，累积 32，尾 50。AdamW 5e−4，weight decay 1e−4，β 0.9/0.999，ε 1e−8，裁剪 1，5% warmup 后线性衰减 | math SDPA，LoRA r16/α32/dropout .05，q/k/v/o、gate/up/down，两臂同预算 |
| 评估对齐与指标 | 七项 16,954 请求。batch 16，生成 768、目的地和下一道路 1、分类 8。生成 HTP8、PR-W、物理 JSD 和有效覆盖，理解 Acc@1/5、距离误差、Macro-F1，同次记录逐码本词行位移 | 配对同一冻结 ID，终验后给结果 |

## 已执行与证据

```bash
bash /home/guozuyu/htp-private-h4-20261202.CTE33ZaG/run_h4_private_storage.sh sft-only /home/guozuyu/htp-private-h4-20261202.CTE33ZaG porto random_tokens 1 20261122_3090s_workflow_attempt220
```

正式 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，调度 Git `650c8236dd54af60c634a2ae724ef2ff0f04fd65`。TRAIN 包 SHA-256 `a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb`，SFT 预检 `a535ddd3b3c3def1533ef3f4e594f4260170593cc4292a8a8bd239a556932534`，初始化预检 `24f18c0487ce69bc08ac75b6c6bde50115cd0487cb01aa0ef9d1e09db0f852ab`，VAL 包 `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`。

- 工程 `/home/guozuyu/htp-private-h4-20261202.CTE33ZaG/checks-upper/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt220_engineering/run.json`，SHA-256 `814c10f4fb84880c4692f0b36746779adca07975baf78bb08d2e5cab99e3552d`。393 张量完全重放，前后 loss 均为 19.428332，0.032872 GPU 小时。
- 正式启动器 `1168423/1278436540`。正式首步 64 样本、2,204 监督 token、CE 18.936318，首行 SHA-256 `41907077cb7598c1504f6d79101946abeb991658b065d16da8d3f23661ee8f3d`。已观察 95 / 1,606 步。独立训练终验与正式 VAL 待运行，TEST 封存。

### Porto 投影臂全训练损失及词行位移

使用 3090s 科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2` 的正式训练动态入口读取第 220 次投影臂。正式终验约束日志、共享词表、新词行初值和适配器。两轮核对 1,606 步与 3,905,766 个实际监督 token。两轮逐监督 token 加权交叉熵分别为 **1.593390** 和 **0.614285**，全训练 **1.103301**，前 100 步 6.666946。训练 5.820437 GPU 小时，本次 CPU 动态核验的 GPU 小时和正式验证模型调用均为 0。TEST 封存。

| RQ 级 | 新词行更新数 | 初值到终值的 RMS L2 位移 |
| --- | ---: | ---: |
| 1 | 32/32 | 0.530119 |
| 2 | 64/64 | 0.492227 |
| 3 | 128/128 | 0.457511 |
| 4 | 256/256 | 0.402240 |

在两臂实际 TRAIN 清单中比较完整预算和合同。每臂固定 102,756 次任务曝光、3,905,766 个监督 token、21,196,267 个非填充上下文 token。合同唯一变化为 `token_initialization.scheme`，同一份初始化凭据分别绑定两臂的不同初值，两臂任务流一致。投影臂实际两轮日志的日程 SHA-256 为 `99e09aac484f3ff35b6b0288a05185cb4289a9a178f00817deb16d571e333307`。随机臂继续训练，投影臂继续七任务 VAL。随机臂独立终验后执行同一正式动态入口，再配对全训练、各轮及 100 步区间的 CE 和码本位移。

- 投影动态 `3090s:artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_training_dynamics.json`，SHA-256 `83780c3b2558a35b574d55e35156c170ccb4ebb3d0877b718abf0cfbe08d134b`。本次观察的本地接续入口为 `python3 -B -u watch_porto_token_init_dynamics.py`，工具 Git `421d3780b9d7d1d2310d5d82a50fdc821cb0d792`。

```bash
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_token_init_dynamics arm --scheme projected --sft artifacts/runs/porto/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft --sft-sha256 593ca95ad386e3e419b0dc64062cbeb3c40498b64f53572262957186554c6a50 --terminal artifacts/checks/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_sft_terminal.json --terminal-sha256 62ac469c46e4dab69043e7058934cecf677382ec49e30445b830a4b32c08b072 --output artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_training_dynamics.json
```

### Porto 两臂前 100 步同序核验与双机接续

用正式 TRAIN 包重建两臂的前 100 个优化步，逐批核对课表、真实样本和监督边界。两臂各覆盖相同的 6,400 次任务曝光、243,425 个监督 token、1,321,595 个上下文 token。两个正式训练合同的唯一差异为新词行初始化方案。同预算前 100 步按监督 token 加权 TRAIN CE 为随机 **6.517424**、投影 **6.666946**，投影减随机 **0.149523**。随机臂继续训练，配对的 VAL、全轮次收敛及最终新词行位移仍待完成。TEST 封存。

- 随机和投影前 100 行日志 SHA-256 分别为 `85f09405158853b4e4a3048d1e6ce7fd739d76ade3d330a40959215b8545b4e4` 与 `b725f983e013fe0a7e97156a27cf1d115ccb46538fda3edf00bc27d968ed5074`。4090s 核验收据 `artifacts/checks/stage4_porto_token_init_matched_first100_seed42_20261202_attempt1.json`，SHA-256 `a2f5139a8563ade657543f5d9a31121dbd91e108613a1dca444b56f456c79ed1`。脚本 Git `40db1fb84377dd557a9697f30cd175102bc272d7`。在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$projected_fit" < audit_porto_h4_token_init_matched_first100.py`。两参数使用收据中的对应训练路径。
- 共享盘空间复核后，继续从 NVMe 保存训练检查点。已认证的 Porto 投影训练用私有挂载验证程序的检查模式回读，得到和独立终验一致的两份 SHA-256。随机臂终验后，4090s 接收逐文件认证的适配器、训练与终验清单和原日志，随后用正式程序核验 VAL 输入与训练动态。3090s 模型加载可直接使用私有 NVMe，共享目录仅发布验证需要的两个小型清单与预测。命令 `python3 -B -u watch_porto_token_init_dynamics.py`，工具 Git `5bb5dc7728201393804b4878d7cdadff0487f094`。实际双机派发命令 `python3 -B -u dispatch_h4_private_val.py --dispatch`，Git `6570ba1e8de207bffd041217223cdbdeba54478a`，接管两个原验证 launcher 与 Porto 随机词行原训练。

### Porto QR 投影给定路线子任务独立评分

3090s GPU 3 生成的 152 批、2,422 条冻结给定路线预测汇入 4090s。逐条核对同一 ID、原始提示边界、停止标记及文本，使用正式 E3-a CPU 解码器与 HTP/物理指标程序。可解码 **2,422/2,422**，生成上限命中 0，平均生成 49.5326 token。HTP8 综合误差 **0.066097**，PR Wasserstein 4.0817 m，速度 JSD 0.055313，最长停留 JSD 0.406032。其余六任务继续验证，随机词行臂继续训练，本次仅归档投影臂已完成子任务。TEST 封存。

- 快照 `artifacts/checks/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val_given_route_snapshot_seed42_20261202_attempt1.json`，SHA-256 `7641d0ba0adcfc5c2ef7e610f60cccc617ca97b93875d5b89e5f3e12e81028dc`。
- 收据 `artifacts/diagnostics/stage4_porto_e3a_projected_tokens_complete_given_route_task_score_seed42_20261202_attempt1.json`，SHA-256 `b36ecef8e85e4370bfe5b95bdef5445daaaffa7db138c02a7ebf052ac6990744`。独立核验 336 个来源与四个绑定的预测任务文件，CPU GPU 小时和正式模型调用均为 0。正式七任务评分完成后复核给定路线的逐指标一致性。
- 脚本 Git `024c7a84cbe7d0fedbf8bb63d88c40045e72222f`。在 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - porto --snapshot "$snapshot" --snapshot-sha256 7641d0ba0adcfc5c2ef7e610f60cccc617ca97b93875d5b89e5f3e12e81028dc < score_h4_completed_given_route_task.py`，`$snapshot` 为上列快照。4090s 科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

### Porto 两种新词初始化的前 500 步训练比较

两臂按同一冻结 E3-a Joint 1:1 TRAIN 课表逐步核对前 500 / 1,606 次更新。同为 seed 42、32,000 次任务样本曝光、1,212,218 个监督 token、6,596,611 个有效上下文 token。训练合同唯一变化为 480 个 RQ 新词行的范数匹配随机方向或 QR 码本投影。随机臂继续训练，投影臂已完成训练，正式验证在进行。TEST 封存。

| TRAIN 区间 | 两臂各自监督 token 数 | 随机初始化 token 加权 CE | QR 投影 token 加权 CE |
| --- | --- | --- | --- |
| 1–100 步 | 243,425 | 6.517424 | 6.666946 |
| 101–500 步 | 968,793 | 0.982317 | 0.979714 |
| 1–500 步 | 1,212,218 | 2.093820 | 2.121765 |

投影臂前 100 步的累计 CE 高 0.149523，到第 500 步累计差缩至 0.027945。第 101–500 步按监督 token 加权，投影臂低 0.002603。区间结果由相同日志的两个前缀的 CE 总和与 token 数作差得到。两臂均为单种子，保持原冻结七项 VAL 作为最终评估。

- 第 500 步配对审计 `4090s:artifacts/checks/stage4_porto_token_init_matched500_seed42_20261202_attempt1.json`，SHA-256 `9596e6b23b6d09d64c3a6e49aac44c0f53b1bc3be07951cb381658912a5d1796`。随机与投影原日志前缀 SHA-256 分别为 `faf1f722bee46fe94ba0e324a0c46712a1e2f5c81af36fc4bb7685ec6d8c966e`、`f19adfde8da28a1fac486b2c94396420b4d7ac1a9a66836f04c26f0b523d7100`。
- 在 3090s 科学工作区运行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$projected_fit" 500 < audit_porto_h4_token_init_matched_training.py`，路径见收据。核验工具 Git `674bc1055cdda19a2ff741ecdbf6c7c428cd78e2`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。同入口重跑 100 步，除收据类型字段外与已归档的原 100 步证据完全相同。CPU 检验 GPU 小时与正式模型调用均为 0。

### 2026-12-02｜Porto QR 投影臂七任务完成独立评分

3090s GPU 3 在 17:57:44 CST 完成 2,422 条、七任务合计 16,954 个预测。该臂的训练、推理分别耗用 5.820437 和 2.619873 GPU 小时。使用独立终验的第 220 次原适配器及固定 Porto 原生整趟 10% VAL，seed 42。4090s 的正式 CPU G/U 评分均完成，给定路线与先前评分的 15 个指标和样本统计字段逐项一致，解码耗时单列。TEST 封存。

| 任务 | 主要指标 | 冻结分母 |
| --- | --- | --- |
| 给定路线 | HTP8 E 0.066097，解码覆盖 100.00% | 2,422 个请求 |
| 给定起终点 | HTP8 E 0.096633，解码覆盖 74.07%，双道路命中 73.37% | 2,422 个请求，1,794 条可解码 |
| 目的地 | Acc@1 17.59%、Acc@5 38.85%，平均末点误差 595.43 m | 2,422 条 |
| 下一道路 | Acc@1 72.59%、Acc@5 89.38% | 2,364 条有后续道路标签 |
| 出行类型 | macro-F1 0.550886 | 2,422 条有标签 |
| 拥堵 | macro-F1 0.503542 | 2,422 条有标签 |
| 异常停车 | macro-F1 0.483252 | 2,422 条有标签 |

起终点 HTP8 E 使用可解码轨迹，双道路命中和可解码覆盖用全请求分母。给定路线平均生成 49.5326 token，PR Wasserstein 4.0817 m。以上为投影臂，Porto 随机方向臂仍在训练，同城配对沿用冻结协议。

- 3090s 原预测 `artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val/run.json`，SHA-256 `74fb0378cad1890e29f9423f3d692c308e1dfac59ab24616256459f13685ca64`，训练终验 SHA-256 `62ac469c46e4dab69043e7058934cecf677382ec49e30445b830a4b32c08b072`，训练和推理 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。正式推理命令与参数见原清单 `command`。
- 4090s G 评分 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val_g_score/run.json`，SHA-256 `b55fcded47b779bf6b881bfbe9ed90789df14030e27cbedda86c19b0384b236b`。U 评分 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val_u_score.json`，SHA-256 `38bd78e40ff585f34005dc84f39db2b634e20c0578a664ffbaa83a2f15d415e1`。评分 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 用 `transfer_stage2_portable_val.py --protocol h4 --inference-run "$inference"` 逐文件验证传输，再执行 `bash scripts/score_stage4_pilot10_val_cpu.sh "$inference"`。CPU 验证和评分用时不计 GPU 小时。

### Porto 随机词行首轮结束与两臂同序训练核验

3090s GPU 1 的随机臂首轮 803 / 1,606 步终点已核验。冻结 10% 原生整趟 Joint 1:1 日程经过逐批核对，两臂首轮同为 51,378 次任务样本曝光、1,950,740 个监督 token、10,600,775 个有效上下文 token。首轮按实际监督 token 加权的交叉熵，随机 1.576739、QR 投影 1.593390，投影减随机为 +0.016651。随机臂已继续第二轮。正式比较仍以两臂同样的七项冻结 VAL 为准，TEST 封存。

- 随机首轮检查点位于私有 NVMe 训练目录（收据 `arms.random.path`）的 `checkpoints/epoch_001/state.pt`，481,434,077 字节，SHA-256 `a84163fe78882e4071673954245c801b25278ecadcdd27f38f77ae65bc57429f`。实际文件与训练清单及检查点元数据一致。元数据 SHA-256 `c96dc642d9300486357d6afc0c143183edafda98a77559172459384e6484b25e`，记录首轮 51,378 条、全局第 803 步。
- 配对收据 `4090s:artifacts/checks/stage4_porto_token_init_matched_epoch1_seed42_20261202_attempt1.json`，SHA-256 `2c1917657e66b1e3a23055ce2b8891673b19fb5c5011524b9072ecba0336c6ae`。两臂日志前缀、投影训练终验与公式见收据。
- 从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$projected_fit" 803 < audit_porto_h4_token_init_matched_training.py`。代码 Git `674bc1055cdda19a2ff741ecdbf6c7c428cd78e2`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。CPU 审计使用 0 GPU 小时及 0 次验证模型调用。

### 2026-12-02｜Porto 随机词行第 1,000 步与两臂训练配对

3090s GPU 1 的随机臂通过 1,000 / 1,606 步检查点核验。逐步重建固定 Porto E3-a Joint 1:1 的 seed 42 TRAIN 课表，两个初始化臂前 1,000 步同为 63,986 次任务样本曝光、2,429,971 个监督 token、13,194,145 个有效上下文 token。按答案及 EOS 的监督 token 加权，前 1,000 步 TRAIN CE 为随机 **1.396376**、QR 投影 **1.409035**，投影减随机 0.012659。

第二轮第 804–1,000 步匹配 12,608 次任务样本曝光及 479,231 个监督 token。该区间 CE 为随机 0.662197、QR 投影 0.658606，由两次已核验前缀的 CE 总和与分母作差。随机方向臂继续训练，冻结七任务 VAL 的完整同城对照待终验。TEST 封存。

- 随机臂检查点 `checkpoints/update_001000/state.pt`，481,434,077 字节，SHA-256 `a5986399d33e4ea2d7278611757cb6591e6137b72213648c8fc9bbd99edd52e1`，元数据 SHA-256 `255b2593e5bb7fedc433dd41b0fd03b90ca164814c7204d30cead3f7af28dccf`。实物与当前运行清单、检查点合同及第二轮样本偏移 12,608 一致。
- 配对收据 `4090s:artifacts/checks/stage4_porto_token_init_matched1000_seed42_20261202_attempt1.json`，SHA-256 `a5bd914a82189dc0822d29ec3d659f3f69504455c52c687b1abc074eaf9caef8`。收据绑定两臂日志前缀和投影原训练独立终验。
- 从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$projected_fit" 1000 < audit_porto_h4_token_init_matched_training.py`。核验 Git `674bc1055cdda19a2ff741ecdbf6c7c428cd78e2`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。CPU 核验 0 GPU 小时、0 次正式验证模型调用。

### 2026-12-02｜Porto 随机词行第 1,500 步与两臂训练核验

3090s GPU 1 的随机臂通过 1,500 / 1,606 步检查点核验。Porto E3-a Joint 1:1、seed 42，冻结两臂相同课表和监督边界，前 1,500 步各有 95,986 次任务曝光、3,640,642 个监督 token 和 19,796,465 个有效上下文 token。累计监督 token 加权 TRAIN CE 为随机 1.136472、QR 投影 1.142266，投影减随机 0.005794。第二轮前 697 步每臂 44,608 次曝光、1,689,902 个监督 token，该区间 CE 为随机 0.628250、QR 投影 0.621511。区间值来自两份已核验前缀的 CE 总和及实际监督数作差。随机臂继续余下 106 步，之后进行独立训练终验和七任务冻结 VAL。TEST 封存。

- 第 1,500 步状态 481,434,077 字节，SHA-256 `5a7e7c5d0443bd46353f21f3bd31e08eb738dfc90f1ce62d23d3f541c1f05a12`；元数据 SHA-256 `93886ba8b2531144b65ee1d80b75b42f9d127744d68ff793d8e40d91211b46cd`。实物、元数据、当前运行清单及第二轮偏移 44,608 一致。
- 4090s 收据 `artifacts/checks/stage4_porto_token_init_matched1500_seed42_20261202_attempt1.json`，SHA-256 `752763e485931b21c9aff37bb919f85316add574214dd070bc02b2bb87dbb4a9`，含两个原日志前缀和投影原训练终验。
- 从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$random_fit" "$projected_fit" 1500 < audit_porto_h4_token_init_matched_training.py`。核验 Git `674bc1055cdda19a2ff741ecdbf6c7c428cd78e2`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。CPU 核验 0 GPU 小时、0 次正式验证模型调用。

### 2026-12-02｜Porto 随机词行训练终验及七任务 VAL 启动

3090s GPU 1 原第 220 次随机方向词行臂于 21:00:53 CST 完成两轮、1,606 次更新。固定 Porto 原生整趟 10% TRAIN 为 51,377 条，Joint 1:1 的实际任务曝光 102,756 次，3,905,766 个监督 token 和 21,196,267 个有效上下文 token。实际训练 5.731679 GPU 小时。原私有 NVMe 流程独立终验通过并核验 161 个来源。训练与终验科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。正式终验绑定原随机初始化方案和相同课表，TEST 封存。

- 原 fit `3090s:/home/guozuyu/htp-private-h4-20261202.CTE33ZaG/porto-upper/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt220_sft/run.json`，SHA-256 `4057e5cf4a9acbb4d3e718f78e94d89da0f4209cdef99b4e154ce0812e52ad2c`，步日志 SHA-256 `309a0f510fb3b24af034711b4febf7f9d78403117252798dbee4b1d3b5d82f14`。
- 原终验 `3090s:/home/guozuyu/htp-private-h4-20261202.CTE33ZaG/checks-upper/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt220_sft_terminal.json`，SHA-256 `2169f0a06b05aca5a6efa3e28de8a01d658a0a160c3dd8db8ffa530dff1aaf4d`。原 launcher `1168423/1278436540` 退出码 0，与原主运行指纹一致。
- 3090s GPU 1 于 21:04:02 CST 启动正式七任务 VAL，实际模型进程 1882613 已持卡并写出首批给定路线预测。固定 Porto 原生 10% VAL 2,422 条，每条七任务，计划 16,954 个请求，seed 42。推理使用同一原适配器和验证包 SHA-256 `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`。
- `bash /home/guozuyu/htp-private-h4-20261202.CTE33ZaG/run_porto_h4_private_val.sh infer /home/guozuyu/htp-private-h4-20261202.CTE33ZaG random 1 artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val`。完整推理子命令在输出 `3090s:artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val/run.json` 的 `command` 字段；启动器 `1882578/1280533705`。投影臂已独立评分，待随机臂完成后同城配对。

### 2026-12-02｜Porto 随机与 QR 投影全训练及词行位移配对

两个原正式 SFT 均使用 RTX 3090、seed 42、固定 Porto 原生整趟 10% E3-a Joint 1:1 训练包。两次各 1,606 步和 3,905,766 个答案及 EOS 监督 token。正式动态核对匹配任务行程、顺序和实际监督分母，冻结课表 SHA-256 `99e09aac484f3ff35b6b0288a05185cb4289a9a178f00817deb16d571e333307`。原随机与投影科学训练 Git 同为 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。两臂的 RQ 初值按行范数匹配，方向采用独立高斯或 QR 投影。各臂训练实际消耗为随机 5.731679、投影 5.820437 GPU 小时。

| TRAIN 区间 | 监督 token | 随机方向 CE | QR 投影 CE |
| --- | --- | --- | --- |
| 1–803 步 | 1,950,740 | 1.576739 | 1.593390 |
| 804–1606 步 | 1,955,026 | 0.621481 | 0.614285 |
| 1–1606 步 | 3,905,766 | 1.098586 | 1.103301 |

QR 投影的第二轮 CE 低 0.007196，两轮累计 CE 高 0.004715。逐行比较保存的新增输入／输出共享词行与初值，两臂四级合计均有 480 行更新。

| RQ 层 | 随机方向已更新行 | 随机 RMS L2 | QR 投影已更新行 | 投影 RMS L2 |
| --- | --- | --- | --- | --- |
| 1 | 32/32 | 0.569730 | 32/32 | 0.530119 |
| 2 | 64/64 | 0.521292 | 64/64 | 0.492227 |
| 3 | 128/128 | 0.470233 | 128/128 | 0.457511 |
| 4 | 256/256 | 0.428465 | 256/256 | 0.402240 |

正式动态分析为 CPU，使用 0 GPU 小时、0 次验证模型调用。随机臂在冻结七任务 VAL 中已写出给定路线全部 2,422 条，正在生成起终点轨迹。同城完整验证配对待其余任务和独立评分。TEST 封存。

- 随机完整动态 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt220_training_dynamics.json`，SHA-256 `7f3ff8929b30062d5b1c319f96cc96f163b1216bb3be22586179ef5b0b39802b`。投影完整动态 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt220_training_dynamics.json`，SHA-256 `83780c3b2558a35b574d55e35156c170ccb4ebb3d0877b718abf0cfbe08d134b`。
- 4090s 两臂动态比较 `artifacts/diagnostics/stage4_porto_e3a_pilot10_token_init_training_dynamics_seed42_20261122_workflow_attempt1.json`，SHA-256 `cd53442ecf477424d1529dfcef81371fedee69229c57bcc10bc395a1a35800b1`，比较科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`；使用 `CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_token_init_dynamics pair`。必要的实参与完整数据来源 SHA-256 见正式证明。

### 2026-12-02｜Porto 随机方向完成七任务冻结验证推理

3090s GPU 1 于 23:41:39 CST 写完七任务预测，各覆盖 2,422 条冻结 VAL，全程 16,954 个请求，原启动器退出 0。逐字节复核 28 个预测文件及 1064 个批次，所有任务保留相同的冻结行程序列分母。推理使用 2.615761 GPU 小时。任务包括给定路线、起终点、目的地、下一道路、出行类型、拥堵、异常停车。固定整趟 10%、seed 42，TEST 封存。

- 原推理 `3090s:artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val/run.json`，SHA-256 `9296f8772fb210453e8c73f7ad08665f57949f327b00e0b327a9b7bb643bbdec`，生产 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。完整执行命令和输入、输出预算绑定在原清单。
- 原启动器 `1882578/1280533705`，日志 `artifacts/logs/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_infer.launcher.cl4bLSRw.log`。双机流程将此结果传至 4090s 进行独立 G/U 评分并与同城投影臂配对。

## 2026-12-02｜新 token 初始化双城七任务对照完成

两城分别比较同范数的随机方向与冻结 QR 投影，使用同一 Qwen3-1.7B 预训练骨干、E3-a、Joint 1:1 配比、seed 42 与冻结输入。成都 TRAIN 51,653、VAL 2,605，Porto TRAIN 51,377、VAL 2,422，均为原生整趟 10%，TEST 封存。两臂训练日程、目标 token 和推理请求预算在城内一致。给定路线与起终点的空间 HTP8 E 按各自可解码轨迹计算，覆盖按全部请求计算。起终点双道路命中以全部请求为分母。

### 成都

| 验证指标 | 随机方向 | QR 投影 | 投影减随机 |
| --- | --- | --- | --- |
| 给定路线 HTP8 E | 0.072679 | 0.078806 | +0.006128 |
| 给定路线可解码 | 100.00% | 100.00% | 0.000 个百分点 |
| 起终点 HTP8 E | 0.197236 | 0.193274 | −0.003962 |
| 起终点可解码 | 43.03% | 40.00% | −3.033 个百分点 |
| 起终点双道路命中 | 42.34% | 39.12% | −3.225 个百分点 |
| 下一道路 Acc@1 | 64.15% | 64.84% | +0.685 个百分点 |
| 目的地 Acc@1 | 10.17% | 10.21% | +0.038 个百分点 |
| 出行类型 macro-F1 | 0.436650 | 0.464203 | +0.027553 |
| 拥堵 macro-F1 | 0.490016 | 0.490016 | 0.000000 |
| 异常停车 macro-F1 | 0.483012 | 0.483012 | 0.000000 |

### Porto

| 验证指标 | 随机方向 | QR 投影 | 投影减随机 |
| --- | --- | --- | --- |
| 给定路线 HTP8 E | 0.065903 | 0.066097 | +0.000194 |
| 给定路线可解码 | 100.00% | 100.00% | 0.000 个百分点 |
| 起终点 HTP8 E | 0.093606 | 0.096633 | +0.003027 |
| 起终点可解码 | 77.37% | 74.07% | −3.303 个百分点 |
| 起终点双道路命中 | 76.18% | 73.37% | −2.808 个百分点 |
| 下一道路 Acc@1 | 72.59% | 72.59% | 0.000 个百分点 |
| 目的地 Acc@1 | 17.01% | 17.59% | +0.578 个百分点 |
| 出行类型 macro-F1 | 0.665482 | 0.550886 | −0.114595 |
| 拥堵 macro-F1 | 0.491390 | 0.503542 | +0.012151 |
| 异常停车 macro-F1 | 0.483252 | 0.483252 | 0.000000 |

QR 投影使两城给定路线 E 分别增加 8.43% 和 0.29%，可解码覆盖均为 100%。起终点可解码覆盖分别下降 3.033 和 3.303 个百分点，双道路命中分别下降 3.225 和 2.808 个百分点。成都起终点 E 相对降低 2.01%，Porto 相对增加 3.23%。成都下一道路与出行类型改善。Porto 目的地和拥堵改善，出行类型 macro-F1 从 0.665482 降到 0.550886。对照结果按任务报告。

| 训练观察 | 成都随机 | 成都投影 | Porto 随机 | Porto 投影 |
| --- | ---: | ---: | ---: | ---: |
| 正式更新数 | 1,616 | 1,616 | 1,606 | 1,606 |
| 监督 token | 4,210,911 | 4,210,911 | 3,905,766 | 3,905,766 |
| 第一轮加权 CE | 1.853006 | 1.870390 | 1.576739 | 1.593390 |
| 第二轮加权 CE | 0.851443 | 0.838898 | 0.621481 | 0.614285 |
| 两轮加权 CE | 1.351845 | 1.354253 | 1.098586 | 1.103301 |
| 训练 GPU 小时 | 6.069534 | 6.191489 | 5.731679 | 5.820437 |
| 验证 GPU 小时 | 3.373034 | 3.511980 | 2.615761 | 2.619873 |

两城 QR 投影均降低第二轮训练 CE，两轮累计 CE 均略高。两城两臂各 480 个 RQ 新词行均更新，各级 L2 位移及完整分母见动态文件。所有训练用 RTX 3090。Porto 的两个验证也均用 RTX 3090，成都随机方向验证用 RTX 4090，投影验证用 RTX 3090，两臂验证耗时分别记录。

- 成都配对 `4090s:artifacts/diagnostics/stage4_chengdu_e3a_pilot10_tokens_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `acf085931065ffcda02226da1a5c7026ffd242a8a55923392bd54a807d86a21b`。动态 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_token_init_training_dynamics_seed42_20261122_workflow_attempt1.json`，SHA-256 `c17f397d66200a5dd25e35881f31e40cbd5966ca5cd51974905e1a01d9e436cf`。
- Porto 配对 `4090s:artifacts/diagnostics/stage4_porto_e3a_pilot10_tokens_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `a84abe2b290734524b9278d5dd3fe06d76766b18ee5abfb0916f736c738862f9`。动态 `artifacts/diagnostics/stage4_porto_e3a_pilot10_token_init_training_dynamics_seed42_20261122_workflow_attempt1.json`，SHA-256 `cd53442ecf477424d1529dfcef81371fedee69229c57bcc10bc395a1a35800b1`。
- Porto 随机方向独立生成评分 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val_g_score/run.json`，SHA-256 `9172d10437da13f687d27dd6b760a99427b0f726617af0ad85f51aa93ad94368`，理解评分 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val_u_score.json`，SHA-256 `946970ed107ffb71f2c2fb3284905cc3c5af8202f893c4ef731122aa1043603d`。两项评分均绑定 `9296f8772fb210453e8c73f7ad08665f57949f327b00e0b327a9b7bb643bbdec` 对应的原 3090s 推理。
- 科学对照 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，独立验收 Git `5b9c79cd88fadd56864cb95afa152758fff5e48a`。两城均核对四份独立评分、全七任务分母、两条训练动态和各指标变化值。

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_token_init_compare --random artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val_g_score/run.json 9172d10437da13f687d27dd6b760a99427b0f726617af0ad85f51aa93ad94368 artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_random_tokens_20261122_3090s_workflow_attempt1_val_u_score.json 946970ed107ffb71f2c2fb3284905cc3c5af8202f893c4ef731122aa1043603d --projected artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val_g_score/run.json b55fcded47b779bf6b881bfbe9ed90789df14030e27cbedda86c19b0384b236b artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_projected_tokens_20261122_3090s_workflow_attempt1_val_u_score.json 38bd78e40ff585f34005dc84f39db2b634e20c0578a664ffbaa83a2f15d415e1 --output artifacts/diagnostics/stage4_porto_e3a_pilot10_tokens_comparison_seed42_20261122_workflow_attempt1.json
```
