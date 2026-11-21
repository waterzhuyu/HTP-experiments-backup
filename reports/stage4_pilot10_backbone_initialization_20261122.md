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
