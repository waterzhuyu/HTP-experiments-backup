# 3090s 上的 Chengdu E3-c SFT 回放诊断

3090s 复现了此前 4090s 上的 checkpoint 回放差异。恢复后的 4,930 项数值状态与保存前逐值相同，随后重做第 2 次更新时，loss 仍一致，393 个 adapter 和新增 token 参数张量中 46 个超过原容差，涉及 19,806 个元素。最大绝对差为 1.00233592e-5。RTX 3090 与 RTX 4090 的运行结果都指向恢复后的计算过程。首个可见的梯度差异不确定具体引发差异的算子。

| 路径 | 样本 | 监督 token | 平均监督 CE | 裁剪前梯度范数 |
| --- | ---: | ---: | ---: | ---: |
| continuous_step1 | 64 | 36873 | 20.71523427963257 | 57.5346565246582 |
| continuous_step2 | 64 | 37337 | 20.661659121513367 | 57.4824333190918 |
| restored_step2 | 64 | 37337 | 20.661659121513367 | 57.48040008544922 |

绝对容差 2e−6、相对容差 2e−4，沿用原 adapter 检查。首个微批的 694 个边界事件完成逐张量验证。第 136 号观测事件是 layer_026 的输出梯度，形状 [2,1171,2048]、BF16，最大绝对差 2.3283e−10。首个事件处仍在描述性容差内。前向与反向结束时的 RNG 指纹在两条路径间一致。第三次更新与连续第 2 步的 loss 精确相等，最终参数不等。

## 方法和对照

| 方法 | 原失败诊断 | 本次 CPU 导出与对照 |
| --- | --- | --- |
| 样本单位 | Chengdu 完整轨迹 | 固定 TRAIN 51,653 条中按总 context 长度与 target 长度分别取最长 64，canonical index 打破并列。两组重叠 49 条，共 79 条唯一轨迹。 |
| 视图与对齐 | given_route 原生全轨迹路线与 token | 保留两组原顺序，核对原 index 与 trip ID 哈希。VAL 2,605 条只用于既有来源核对，TEST 不参与。 |
| 输入与单位 | MBR 归一化经纬度经 E3-c 编码；SFT 输入为整数 token IDs，前缀 labels 为 −100 | 导出 RQ 语料已验收的 input_ids/labels 与 pad ID。传输不含原 GPS。 |
| Encoder 与下采样 | 冻结 E3-c 块因果，三次 stride 2 | 导出阶段复用已有编码。3090s GPU 重放只运行 Qwen3。 |
| Token 支持 | 一个非空 road occurrence 对应一组韵律码与秒级时长桶 | 支持、语法与 target token 顺序沿用原语料。 |
| Quantizer | 4 级残差量化，码本 32/64/128/256、维度 64，保留完整 tuple | 本轮仅消费冻结 token，无量化更新。 |
| Decoder 与时间锚点 | given_route 监督交错 target 和 EOS | 重放检查监督 CE 与梯度。GPS 解码、坐标反变换与时间锚点在此诊断不适用。 |
| 初始化与冻结 | seed42、Qwen3-1.7B BF16、LoRA 及新增 token 参数 FP32 | CPU 导出无模型训练。GPU 重放按原初始化，校验 9 个模型文件 SHA 和精确训练参数布局。 |
| 重建与 VQ 损失 | 固定 E3-c tokenizer 已完成训练 | 本轮是 SFT 梯度诊断，RQ/GPS 损失不参与。 |
| 新增 loss 与权重 | sum CE(answer+EOS) / 整个 update 的监督 token 数 | 原公式与分母保持。两组原分母 36,873 与 37,337，无新增损失。 |
| 训练数据与超参 | microbatch 2、有效 batch 64，AdamW lr 5e−4/betas .9,.999/eps 1e−8/wd 1e−4，clip 1，线性 warmup 5%，原 1616 更新调度。LoRA r16、alpha32、dropout.05，Q/K/V/O 与门控及上下投影，nonreentrant checkpointing，SDPA。 | CPU 导出无优化器。GPU 重放连续两步，另建模型还原第 1 步后重做第 2 步，最多 3 个物理更新。 |
| 评价对齐与指标 | continuous vs restored | 即时恢复逐值比较，配对第二步 loss/adapter 与首次前后向差异。原 adapter rtol 2e−4/atol 2e−6，loss 各 2e−4。更换 GPU 架构可能改变数值路径，单机对照不直接定位原 4090 上的因果算子。 |

## 运行与核验

源端 4090s 用原版本和既有终态复验历史 checkpoint、完成凭证与语料。服务器间直连传输超时，随后通过现有 SSH 会话流式传输 7,565,376 字节的诊断输入。输入 SHA 8d389dbf4bb74f282c79f5a3ac3ca15baeedc81c83d97532c0f130a815469c27 已匹配。原 GPS 与旧 checkpoint 保留在源端。3090s 重新校验 9 个 Qwen 文件与 56 个源码文件，复用原 checkpoint 保存、恢复和激活观测入口。

代码 Git a527ca6836cb2377d73766b3a7442dda99687c41。CPU 导出 338.43 秒。3090s GPU 0 开始 2026-11-21T11:17:20.845804+00:00，完成 2026-11-21T11:28:10.471567+00:00，耗时 649.63 秒、0.178897 GPU 小时。PyTorch 2.7.1+cu126、CUDA 12.6、cuDNN 90501、RTX 3090 SM 8.6。原激活回放测试套件 88 项通过。

```sh
ssh 4090s
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.portable_pilot10_sft_activation export --review configs/stage2_pilot10_sft_activation_review_20261115.json --output artifacts/diagnostics/stage2_chengdu_e3c_activation_inputs_3090s_seed42_attempt1

ssh 3090s
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.portable_pilot10_sft_activation replay --inputs artifacts/diagnostics/stage2_chengdu_e3c_activation_inputs_3090s_seed42_attempt1/inputs.json --inputs-sha256 8d389dbf4bb74f282c79f5a3ac3ca15baeedc81c83d97532c0f130a815469c27 --gpu 0 --output artifacts/diagnostics/stage2_chengdu_e3c_sft_activation_3090s_seed42_attempt1
```

聚合指标和产物 SHA 见配套 JSON。正式 SFT 的回放准入仍未通过，TEST 封存。

[Notion 回放记录](https://app.notion.com/p/41fc24a261be81cd9bc8e4eb29b2b33b?pvs=204) · [Notion CPU 导出记录](https://app.notion.com/p/41fc24a261be81388643e68d75ad78ec?pvs=204)
