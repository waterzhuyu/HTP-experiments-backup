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
