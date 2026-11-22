# E-style 同路线生成和评分协议

本记录冻结 32 码与中性提示两臂的生成预算、物理多样性和质量门槛。实际 GPU 训练与预测尚未启动。终点探针在两城均未通过，其结果可独立解释。

| 方法组成 | 定义 |
| --- | --- |
| 样本物理单元 | TRAIN 是整 trip，VAL 是给定路线的四次独立请求与固定六对输出。全冻结 10% 分区，每臂成都 10,420 和 Porto 9,688 个请求。 |
| 视图、覆盖与对齐 | 按 canonical trip ID 和复制号对齐；两臂共享道路、标称采样间隔、提示长度和生成种子。TEST 封存。 |
| 输入与单位 | 物理校准以全原始 native GPS 和秒为底。四维为 log1p 正时长、正时长加权的 log1p 速度（m/s，裁剪至 60）、速度不超过 0.5 m/s 的正时长比例、有效相邻间隔中点时间差加权的 log1p 绝对加速度（m/s²，裁剪至 12）。 |
| 编码与下采样 | 冻结 E3-c pilot10 full-native tokenizer/解码器。各臂 SFT 只使用其给定路线同一槽位的一个提示原子。 |
| Token 支持 | 一个中性 atom 或一个 32 码风格 atom。固定生成上限 768 个 token，覆盖两城 E3-c TRAIN 目标的已核验最大长度 712、698。 |
| 量化与码本 | Qwen 目标相同，32 码量化来自冻结 TRAIN K-means。VAL 请求只看 TRAIN 码频率分配四个码，给定路线便于配对。 |
| 解码与输出锚点 | 首 EOS 截止。无 EOS、改路线、语法错误等照原轨迹 decoder 记录失败。静态地图和 TRAIN 归一化来自同一认证 E3-c 模型，实际生成 token 唯一决定点数、时序和 GPS。 |
| 初始化与冻结 | 生成前逐条核验两轮 SFT 步进、checkpoint 进度、最终权重与第二轮逐 tensor 一致及缓存 CPU 前向有效。正式推理无训练。 |
| 重建与 VQ 目标 | 不适用。评估复用原 E3-c 输出。 |
| 新增损失 | 无。 |
| 超参数 | 数学 SDPA、BF16、batch16，temperature 0.7、top-k20、top-p0.95。CPU per-request seed 生成独立均匀数流，两臂逐请求共用，下一 token 用截断后分布的逆累积分布选出。 |
| 评估 | 四维按城 TRAIN 总体标准差缩放，欧氏范数除以 √4。每条路线固定 6 对，无效对贡献 0，分母仍含全部对。另报共同可比较对。主门槛为多样性改善至少 10%，按用户聚类的 2,000 次 bootstrap 单侧 95% 下界大于零。有效轨迹及可用样本对的覆盖最多下降 2 个百分点。PR-Wm、速度、最长停留、点数 JSD 的四复制均值最多相对增加 5%。每个复制保留全部 HTP8、物理分布和输出失败诊断。 |

CPU 标定和预检环境为空 CUDA、OMP/OPENBLAS/MKL 单线程、`nice -n 10`。盲请求预检另限制 RAYON 单线程。下列命令从权威工作区根执行。

## chengdu

TRAIN 可用 51653 / 51653。四维标准差为 `[0.5323441619969179, 0.33768894541651534, 0.09897586382446642, 0.04397706811334264]`。

| 运行 | Git | SHA-256 | 产物 |
| --- | --- | --- | --- |
| 物理标定 | `2e03adaac9bfe94b4596eae5d8de213ee08a2570` | `739d4cdef1ae8026c13c13e0929455bcb4a5e167a83fee925f205c7c8e8b4bd3` | `artifacts/diagnostics/stage3_chengdu_e_style_pilot10_train_calibration_seed42_20261122_attempt1/run.json` |
| neutral 盲请求预检 | `fc4e9be844d89cf1e44be870df9dca37da5e4183` | `ec0ac7bffe973f9f53c24626710ae61dd0d6f7aa42c0826a7caef4a5a65bb29e` | `artifacts/checks/stage3_chengdu_e_style_pilot10_neutral_blind_val_preflight_seed42_20261122_attempt1/run.json` |
| style 盲请求预检 | `fc4e9be844d89cf1e44be870df9dca37da5e4183` | `64e0fa238fa918aa9f53d197f0b1babc322322c5a1ea9e3adbaf8fd889ed84aa` | `artifacts/checks/stage3_chengdu_e_style_pilot10_style_blind_val_preflight_seed42_20261122_attempt1/run.json` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_score --mode calibrate --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_chengdu_e_style_pilot10_train_calibration_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_infer --mode preflight --arm neutral --corpus artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 4ac7aecb5becbc74cbf03c6790c8922b4adad08036adca7a48c0c5de3fe34734 --verification artifacts/checks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 cd6996a2b7cb57a68055446f7a1ba2508b3ec3a84926801440bd63dae246d8a3 --output artifacts/checks/stage3_chengdu_e_style_pilot10_neutral_blind_val_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_infer --mode preflight --arm style --corpus artifacts/stage3_tasks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 4ac7aecb5becbc74cbf03c6790c8922b4adad08036adca7a48c0c5de3fe34734 --verification artifacts/checks/stage3_chengdu_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 cd6996a2b7cb57a68055446f7a1ba2508b3ec3a84926801440bd63dae246d8a3 --output artifacts/checks/stage3_chengdu_e_style_pilot10_style_blind_val_preflight_seed42_20261122_attempt1
```

## porto

TRAIN 可用 51377 / 51377。四维标准差为 `[0.3571301093799376, 0.36359611586228285, 0.08504636777595755, 0.04168443872933619]`。

| 运行 | Git | SHA-256 | 产物 |
| --- | --- | --- | --- |
| 物理标定 | `2e03adaac9bfe94b4596eae5d8de213ee08a2570` | `11a09994f81e42dd225f52a8acd44e6929edf41590623f3fa04603a8eedfd3e2` | `artifacts/diagnostics/stage3_porto_e_style_pilot10_train_calibration_seed42_20261122_attempt1/run.json` |
| neutral 盲请求预检 | `fc4e9be844d89cf1e44be870df9dca37da5e4183` | `19148e41d0bec97a832fb4f5406f6f8fee9daacda43ffdd0d78efd601c5f2a8a` | `artifacts/checks/stage3_porto_e_style_pilot10_neutral_blind_val_preflight_seed42_20261122_attempt1/run.json` |
| style 盲请求预检 | `fc4e9be844d89cf1e44be870df9dca37da5e4183` | `b0954213cb1140963345f768b282bb5f0207937e12a5666164b3c9baeba75485` | `artifacts/checks/stage3_porto_e_style_pilot10_style_blind_val_preflight_seed42_20261122_attempt1/run.json` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_score --mode calibrate --city porto --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_porto_e_style_pilot10_train_calibration_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_infer --mode preflight --arm neutral --corpus artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 e63859a5b8c1e0fe62857ef85c8cbf75b78140a3854ced8a6793e72915f48146 --verification artifacts/checks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 f61cef98c508293f92c32564b913edbac411529cb2ae920e037f90734d05fe0b --output artifacts/checks/stage3_porto_e_style_pilot10_neutral_blind_val_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_infer --mode preflight --arm style --corpus artifacts/stage3_tasks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1 --corpus-sha256 e63859a5b8c1e0fe62857ef85c8cbf75b78140a3854ced8a6793e72915f48146 --verification artifacts/checks/stage3_porto_e_style_pilot10_route_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 f61cef98c508293f92c32564b913edbac411529cb2ae920e037f90734d05fe0b --output artifacts/checks/stage3_porto_e_style_pilot10_style_blind_val_preflight_seed42_20261122_attempt1
```

## GPU 入口

`bash scripts/run_e_style_pilot10_arm_20261122.sh {chengdu|porto} {neutral|style} --gpu PHYSICAL_GPU ATTEMPT` 依次运行工程重放、两轮 SFT、终态适配器核验和盲 VAL 生成。CPU 评分入口为 `htp_reproduction.stage3_e_style_pilot10_score --mode score`，读取同城两臂完整生成及标定 SHA。

[成都 Notion 记录](https://app.notion.com/p/41fc24a261be8185a11dce842299d5a1) · [Porto Notion 记录](https://app.notion.com/p/41fc24a261be81019d34c3916e29c736)

## 远程评分接线复核

使用认证的 E3-c 两城真实 VAL 答案 token 做教师标签回放，每城取 canonical 前 32 条路线，每条复制四次。成都和 Porto 各 128 个复制全部可解码，GPS 与物理特征覆盖均为 100%。两臂输入同一答案，物理多样性差值为 0。该测试验证解码和评分接线，真实风格对照使用模型生成。另执行 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage3_e_style_pilot10_generation.py`，通过 3 项测试。
