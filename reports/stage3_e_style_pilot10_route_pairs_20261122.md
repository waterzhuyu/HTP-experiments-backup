# E-style 同路线配对语料与训练预检

使用 E3-c pilot10 给定路线的全原生答案和固定 seed42 分区。两城的同路线中性码与 32 码语料已独立逐条核验，四个 SFT CPU 预检通过。终点泄漏探针的否定结果仍适用。该记录覆盖 CPU 语料和预检，GPU 训练、生成多样性和 GPS 质量待测。

| 方法组成 | 当前实现 |
| --- | --- |
| 样本物理单元 | TRAIN 整 trip。一对样例共用同一 E3-c 实际答复。VAL 每条给定路线产生 4 个配对请求。 |
| 视图与覆盖 | 保留道路出现次序，答案为 full_native。提示不包含源描述中的实际时长、行驶距离、出发时刻和路名。 |
| 输入与单位 | 道路 ID、固定 10 秒（成都）或 15 秒（Porto）标称采样间隔、一个风格提示 atom。 |
| 编码与下采样 | 轨迹目标使用既有 E3-c 编码，前缀使用带相同 33 个新增原子的共享 Qwen tokenizer。 |
| Token 支持 | 两臂整体长度相同，仅替换同一位置的一个 prompt token。风格臂的 ID 取值为 0–31，中性臂用固定占位。 |
| 量化与码本 | TRAIN 码来自已冻结 E-style 五维 K-means。VAL 使用每城 TRAIN 码频率，无放回取四码。SHA-256 域隔离的 seed42 为每个城市和 trip 分别派生风格选择 RNG 和四个两臂复用的生成 RNG。 |
| 解码与输出锚点 | 本次无生成或 GPS 解码，后续复用 E3-c 真输出路径。VAL 产物包含道路、共同前缀、风格 atom 位置、四个代码与四个种子，未读取 VAL 风格码，未读取 VAL 答案列。 |
| 初始化与冻结 | 两臂预检固定 Qwen3 基座的同一文件清单和哈希，正式训练采用 BF16 冻结基座、FP32 LoRA 与新增词嵌入行。E3-c 轨迹 tokenizer 和 decoder 保持冻结。 |
| 重建与量化目标 | 无新增重建目标。训练入口的共同目标为真 answer+EOS 的 token 交叉熵，按单次更新的真实监督 token 数归一，并掩码全部前缀。 |
| 新增损失 | 无。预检没有参数更新。 |
| 数据与超参 | 10% 固定整 trip、TRAIN/VAL 用户隔离、TEST 封存。训练预检为两轮、有效 batch64、microbatch2、累积32、LR 5e-4、5% warmup、线性、LoRA r16 α32 dropout 0.05、数学 SDPA。 |
| 评估 | 独立核验两臂的相同 token 目标、布局和样本访问顺序。后续同路线对照以实际输出计算重复样本的速度、停留、时长和加速度差异，同时报告有效覆盖与空间/物理质量。 |

命令在 `/workspace/guozuyu/HTP-full-reproduction-20261113` 运行。CPU 环境为 `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1`，以下命令由 `nice -n 10` 启动。输出均使用独立 attempt。

## chengdu

每臂 TRAIN 51,653 条、每轮 8,221,960 个监督 token、12,791,406 个去 padding 的上下文 token。VAL 2,605 路线，每臂 10,420 个请求。

| 运行 | Git | SHA-256 | 产物 |
| --- | --- | --- | --- |
| 语料 | `3aea8baea5a9bc42b15b7274f35314bb8f966a51` | `4ac7aecb5becbc74cbf03c6790c8922b4adad08036adca7a48c0c5de3fe34734` | `artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1/run.json` |
| 独立核验 | `d2ffbbc036dffa6e3c4bbac9ba432bdf94207aa5` | `cd6996a2b7cb57a68055446f7a1ba2508b3ec3a84926801440bd63dae246d8a3` | `artifacts/checks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json` |
| neutral 预检 | `c0a3562b6b33031a15c302ea693a22af1f0c5dbd` | `99d87418534c7a0a696da3c8464c0ed47aef95d12dd3c60034c2cf0199cd6ba2` | `artifacts/checks/stage3_chengdu_e_style_pilot10_neutral_preflight_seed42_20261122_attempt1/run.json` |
| style 预检 | `c0a3562b6b33031a15c302ea693a22af1f0c5dbd` | `3a7024876624e33d1af2278553a76aa5ed2b16b28a1c0a1e73b0698da1834cd0` | `artifacts/checks/stage3_chengdu_e_style_pilot10_style_preflight_seed42_20261122_attempt1/run.json` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_pairs --city chengdu --variant E3-c --source artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1 --verification artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --verification-sha256 b35fc3a55e822777f0076bc51786b6d552494249255ada746937dd11c91e310c --probe artifacts/diagnostics/stage3_chengdu_e_style_pilot10_endpoint_probe_seed42_20261122_attempt1 --probe-sha256 065ef5498336c67e8afb9ce4908566832a83d2d362ee2a04e0cc3cae9cf928d8 --output artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.verify_stage3_e_style_pilot10_pairs --pair artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --pair-sha256 4ac7aecb5becbc74cbf03c6790c8922b4adad08036adca7a48c0c5de3fe34734 --output artifacts/checks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_sft --city chengdu --variant E3-c --arm neutral --mode preflight --corpus artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 4ac7aecb5becbc74cbf03c6790c8922b4adad08036adca7a48c0c5de3fe34734 --verification artifacts/checks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 cd6996a2b7cb57a68055446f7a1ba2508b3ec3a84926801440bd63dae246d8a3 --output artifacts/checks/stage3_chengdu_e_style_pilot10_neutral_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_sft --city chengdu --variant E3-c --arm style --mode preflight --corpus artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 4ac7aecb5becbc74cbf03c6790c8922b4adad08036adca7a48c0c5de3fe34734 --verification artifacts/checks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 cd6996a2b7cb57a68055446f7a1ba2508b3ec3a84926801440bd63dae246d8a3 --output artifacts/checks/stage3_chengdu_e_style_pilot10_style_preflight_seed42_20261122_attempt1
```

## porto

每臂 TRAIN 51,377 条、每轮 12,108,002 个监督 token、17,610,894 个去 padding 的上下文 token。VAL 2,422 路线，每臂 9,688 个请求。

| 运行 | Git | SHA-256 | 产物 |
| --- | --- | --- | --- |
| 语料 | `3aea8baea5a9bc42b15b7274f35314bb8f966a51` | `e63859a5b8c1e0fe62857ef85c8cbf75b78140a3854ced8a6793e72915f48146` | `artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1/run.json` |
| 独立核验 | `d2ffbbc036dffa6e3c4bbac9ba432bdf94207aa5` | `f61cef98c508293f92c32564b913edbac411529cb2ae920e037f90734d05fe0b` | `artifacts/checks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json` |
| neutral 预检 | `c0a3562b6b33031a15c302ea693a22af1f0c5dbd` | `85a71cf8e1386b1b5c521eb3b169dee5f25909341632a4ea54e552d273e9fc94` | `artifacts/checks/stage3_porto_e_style_pilot10_neutral_preflight_seed42_20261122_attempt1/run.json` |
| style 预检 | `c0a3562b6b33031a15c302ea693a22af1f0c5dbd` | `688dc26372664f04420059c5c817dc257b00ee4c2f9807d2e2f2bd6e647a3e8e` | `artifacts/checks/stage3_porto_e_style_pilot10_style_preflight_seed42_20261122_attempt1/run.json` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_pairs --city porto --variant E3-c --source artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --verification artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --verification-sha256 d7ef671f0fd6e3af5ff0cb5900d025d8c0361fadf710736ab099e19fbbfc4cf8 --probe artifacts/diagnostics/stage3_porto_e_style_pilot10_endpoint_probe_seed42_20261122_attempt1 --probe-sha256 8b82a3159b43b4fbaef746b6db35fb2b69392edc174eaf9268295e071e112d39 --output artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.verify_stage3_e_style_pilot10_pairs --pair artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --pair-sha256 e63859a5b8c1e0fe62857ef85c8cbf75b78140a3854ced8a6793e72915f48146 --output artifacts/checks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_sft --city porto --variant E3-c --arm neutral --mode preflight --corpus artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 e63859a5b8c1e0fe62857ef85c8cbf75b78140a3854ced8a6793e72915f48146 --verification artifacts/checks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 f61cef98c508293f92c32564b913edbac411529cb2ae920e037f90734d05fe0b --output artifacts/checks/stage3_porto_e_style_pilot10_neutral_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_sft --city porto --variant E3-c --arm style --mode preflight --corpus artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 e63859a5b8c1e0fe62857ef85c8cbf75b78140a3854ced8a6793e72915f48146 --verification artifacts/checks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 f61cef98c508293f92c32564b913edbac411529cb2ae920e037f90734d05fe0b --output artifacts/checks/stage3_porto_e_style_pilot10_style_preflight_seed42_20261122_attempt1
```

[成都 Notion 记录](https://app.notion.com/p/41fc24a261be8102a3faeda34abe9b55) · [Porto Notion 记录](https://app.notion.com/p/41fc24a261be8129ab2cf2a33fb24785)
