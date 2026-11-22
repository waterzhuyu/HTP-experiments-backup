# E2 Qwen 路线验证入口与八臂公开条件预检

在 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113` 实施。协议代码 Git `95b763cd01f5a40aae79f4b5accec9db6f84bc07`，静态图路径修复 `4cb171927f28b30b3efe639aca058005fa5632ed`，验证队列 `b6001a07b19a037ecd01bff641b5b0680549b0ba`。

## 具体方法

| 方法组成 | 实际配置及对照 |
| --- | --- |
| 样本物理单元 | 冻结的完整原生 trip。成都与 Porto 全域 2,605／2,422 条 VAL。D5 西区 368、东区 773 条是 Porto 的独立道路子域，另记域内分母。 |
| 视图构造与覆盖范围 | 无需重采样；与原冻结 paired corpus 对齐。输入 public OD，完整 `cpath` 由独立 CPU 评分阶段读取。 |
| 输入特征与单位 | Qwen 统一系统模板、城市、本 trip 两个公共道路 ID；整数 token IDs 和左侧 pad/mask。邻接约束另读目标静态 WGS84 路网的道路长度米、方位度和入出度。 |
| encoder/downsampling | 不适用。Qwen 自回归路段序列。Qwen 基模型和独立验收的 LoRA/新增行冻结。 |
| token 时间/空间支持 | raw 一符号/road occurrence；factor 四个顺序类型。共同上限 256 occurrence，对应最多 259 或 1,027 个输出 token，含两个控制符和 EOS；无时间锚点。 |
| quantizer/codebook | 不启用可训练 VQ。静态长度 7、方位 9、截断入度 5、出度 5；固定离散类型字典。 |
| decoder 与输出时间锚点 | 四样本批次、单 beam，复用原生 Qwen 缓存。Transformers 4.57.6 在两组西区源推理中继承模型采样参数，实际 temperature=0.6、top-k 20、top-p 0.95，详见终止审计。图解码仅允许合法后继和可达公共终点。因子逐 token 跟踪所有仍可能的道路，EOS 后按静态图精确回溯。相同分数按较小前驱 ID 固定解。未执行 GPS 解码。 |
| 初始化与冻结模块 | 终态独立重放 TRAIN 账本及 checkpoint，保存适配器等于第 2 轮；源模型与词表 SHA。验收后按原 FP32 精度加载，冻结参数。 |
| reconstruction/VQ loss | 不适用。 |
| 新增 loss 与权重 | 评分无优化器。预检及评分不做新拟合。 |
| 训练数据与超参数 | 本工序无训练。原 10% seed42 数据、两城/四域；实际 VAL 固定。D5 跨区在推理侧读取目标静态子图与公开 OD，不用目标训练轨迹拟合或校准。 |
| 评估对齐与指标 | 预检比较逐条真实公开前缀 token 与 paired prefix SHA，核对目标图 256 道路内可达。正式评分按 canonical ID 计算解码率、合法率、首尾约束、完整序列 exact、发生次数 F1、有向转移 F1、路数及路长误差和输出 token。语法失败与预算截断保留在全 VAL 分母。 |

## 真实数据预检

| 验证域 | 表示 | 预检终态 | 可达／请求 | run.json SHA-256 |
| --- | --- | --- | ---: | --- |
| chengdu | factors | failed | 不适用 | `7a32fd3a5a66689e972c24bdd9afdc408950b77c9b25af5a4421b0bca7d733c6` |
| chengdu | factors | completed | 2605/2605 | `d2433c8c64754e01c92cdc9dcf0f3744b7cb61a04c1857bf7547d58c370a5636` |
| chengdu | raw | completed | 2605/2605 | `b1be759064124ab2af272251a2b1d46f6f2c27c0c34fc0b0ec6573ae28988189` |
| porto_east | factors | completed | 773/773 | `ac30e5fe215d8d4a552b70e68c30336ac8aa956f90f1e5efd5bf241257ec2cc9` |
| porto_east | raw | completed | 773/773 | `0af4f4050740e9198c70e56c5420868b6414aa61999c5e1154bba4ffa8b8fde1` |
| porto | factors | completed | 2422/2422 | `8af799d6357f369ba544bba459ea25f438e717040e17f80e24533cca7e3fe966` |
| porto | raw | completed | 2422/2422 | `d5773dd783e082dab39c1f0ac8c7dbace91ed2a6d2a4e4f4b21fe1becf50327e` |
| porto_west | factors | failed | 不适用 | `25303f297a7db92876bb30bdcd8219f7907aeba272b5288837eda9f62aebd6dc` |
| porto_west | factors | completed | 368/368 | `e0da66edf736396737e879b42e48b50d8ffbf8109700ed6bfbde07100db409a4` |
| porto_west | raw | completed | 368/368 | `33ee909be985066c7f2c6d5d76af92a1f0f01c31ca6e0886fb0cab3a1e6be8a6` |

成都 factor 与 Porto 西区 factor 的 attempt1 在认证静态地图时，查找的是软链接路径而清单按实际文件路径索引。两个进程均在加载公开条件之前失败。提交 `4cb171927f28b30b3efe639aca058005fa5632ed` 后，以解析后的真实路径核对原 SHA，在独立 attempt2 重跑成功。其余六臂使用修复后的代码首次完成。

对八个通过的回执核对依赖文件，没有原始 `traj.parquet`、TRAIN 条件或 TRAIN ID 列表。可达检查与真实 Qwen 推理分开。当前只有西区 factor 正式训练在运行，预检不包含模型生成或质量分数。

`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage3_e2*.py` 通过 16 项，覆盖不同长度 batch 的真实 Qwen 类、EOS、不可达、路网和软链接路径。测试模型宽度和深度缩小，真实预检核对的是完整数据。

## 正式验证衔接

`scripts/run_e2_porto_region_qwen_validation.sh` 已于 04:06 CST 启动。PID 3750126 核对源训练 Python PID 3736107 和内核进程起始刻度后等待。终态先在 CPU 验证完整 TRAIN 样本账本、checkpoint、优化器和最终适配器相等，再争取空闲 GPU 3，依次生成和评分西区与东区的完整请求。CPU scorer 独立解析实际产生的 token，在静态目标图上逐 token 验证约束，再对齐原 `cpath`。

```bash
bash scripts/run_e2_porto_region_qwen_validation.sh artifacts/runs/porto/stage3_e2_porto_west_factors_qwen_math_4090s_seed42_sft_attempt1 artifacts/checks/stage3_e2_porto_west_factors_qwen_math_4090s_seed42_engineering_attempt1 3736107 3 1
```

调度日志 `artifacts/logs/launch_stage3_e2_porto_west_factors_qwen_graph_two_val_seed42_20261122_attempt1.log`。

## 精确预检命令

### chengdu factors · attempt1

Git `95b763cd01f5a40aae79f4b5accec9db6f84bc07`。回执 `artifacts/diagnostics/stage3_e2_chengdu_factors_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:03:55.425980+00:00`。初次失败保留，未完成推理或预检数据。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain chengdu --representation factors --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_chengdu_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 ddfd5fd94f98302e9f5c1b65fb5419df5e3a1aab321e90f9c754ae73284d3457 --output artifacts/diagnostics/stage3_e2_chengdu_factors_qwen_eval_preflight_seed42_20261122_attempt1
```

### chengdu factors · attempt2

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_chengdu_factors_qwen_eval_preflight_seed42_20261122_attempt2/run.json`。结束 UTC `2026-11-21T20:05:37.733311+00:00`。配对 VAL 前缀 SHA-256 `aa5e7ab2e4fec78d5de51817dd5df1c92bf577226d1fd8fa3cff31ed78d42e80`；最大前缀 84 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain chengdu --representation factors --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_chengdu_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 ddfd5fd94f98302e9f5c1b65fb5419df5e3a1aab321e90f9c754ae73284d3457 --output artifacts/diagnostics/stage3_e2_chengdu_factors_qwen_eval_preflight_seed42_20261122_attempt2
```

### chengdu raw · attempt1

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_chengdu_raw_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:06:35.343604+00:00`。配对 VAL 前缀 SHA-256 `aa5e7ab2e4fec78d5de51817dd5df1c92bf577226d1fd8fa3cff31ed78d42e80`；最大前缀 84 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain chengdu --representation raw --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_chengdu_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 ddfd5fd94f98302e9f5c1b65fb5419df5e3a1aab321e90f9c754ae73284d3457 --output artifacts/diagnostics/stage3_e2_chengdu_raw_qwen_eval_preflight_seed42_20261122_attempt1
```

### porto_east factors · attempt1

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_porto_east_factors_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:05:06.247294+00:00`。配对 VAL 前缀 SHA-256 `53ea83d860761d678865fd799ec021b43a93d483c8566669140b814d472566d1`；最大前缀 83 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto_east --representation factors --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_east_factors_qwen_eval_preflight_seed42_20261122_attempt1
```

### porto_east raw · attempt1

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_porto_east_raw_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:05:24.381247+00:00`。配对 VAL 前缀 SHA-256 `53ea83d860761d678865fd799ec021b43a93d483c8566669140b814d472566d1`；最大前缀 83 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto_east --representation raw --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_east_raw_qwen_eval_preflight_seed42_20261122_attempt1
```

### porto factors · attempt1

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_porto_factors_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:05:41.469593+00:00`。配对 VAL 前缀 SHA-256 `c1c600d5aab13bd702e5d4e056d9756205a4edee8c196dc3bd5d9e8cee037612`；最大前缀 83 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto --representation factors --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_factors_qwen_eval_preflight_seed42_20261122_attempt1
```

### porto raw · attempt1

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_porto_raw_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:05:59.078331+00:00`。配对 VAL 前缀 SHA-256 `c1c600d5aab13bd702e5d4e056d9756205a4edee8c196dc3bd5d9e8cee037612`；最大前缀 83 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto --representation raw --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_raw_qwen_eval_preflight_seed42_20261122_attempt1
```

### porto_west factors · attempt1

Git `95b763cd01f5a40aae79f4b5accec9db6f84bc07`。回执 `artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:03:39.700393+00:00`。初次失败保留，未完成推理或预检数据。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto_west --representation factors --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_eval_preflight_seed42_20261122_attempt1
```

### porto_west factors · attempt2

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_eval_preflight_seed42_20261122_attempt2/run.json`。结束 UTC `2026-11-21T20:04:57.438088+00:00`。配对 VAL 前缀 SHA-256 `be944bd02196ccda2863b2533b5a72ae303757da9d8df07a76abc1fb94f0170a`；最大前缀 82 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto_west --representation factors --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_eval_preflight_seed42_20261122_attempt2
```

### porto_west raw · attempt1

Git `4cb171927f28b30b3efe639aca058005fa5632ed`。回执 `artifacts/diagnostics/stage3_e2_porto_west_raw_qwen_eval_preflight_seed42_20261122_attempt1/run.json`。结束 UTC `2026-11-21T20:05:14.845981+00:00`。配对 VAL 前缀 SHA-256 `be944bd02196ccda2863b2533b5a72ae303757da9d8df07a76abc1fb94f0170a`；最大前缀 82 token。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval --operation preflight --domain porto_west --representation raw --decode graph --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --conditions-sha256 8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5 --output artifacts/diagnostics/stage3_e2_porto_west_raw_qwen_eval_preflight_seed42_20261122_attempt1
```

## Porto 西区共享因子正式 SFT 及独立照验

正式训练 2026-11-22 04:46:29 CST 结束。两轮各 8,121 个唯一 TRAIN ID、每轮 1,372,839 个监督 token，共 254 次优化器更新、16,242 次轨迹访问，GPU 0.93428 小时。每轮目标 token 交叉熵由 2.4850675464 降至 0.3088122155；生成质量另由完整 VAL 评价。真实训练 Git `6efa491354d004064788f90f148f975dbdc9bb38`，run.json SHA-256 `dcfb79e4099185bc106427a833ad685a4c840f4bfb76a86d7f5bcab425a9060e`。

末轮 checkpoint SHA-256 `f822a593aae625ac2b77b461d172288d36f2d94101917a0aa326fd68d4160b54`，导出适配器 SHA-256 `d60253ce9672a8a0b0e3c8a5d76fd40eb8d240249f32455694cfc5402c742d3e`。

独立验收于 04:47:12 CST 通过。验收 Git `4eade1013b7dd61ce78f996a5c4544b8112a8ac9`。真实逐更新及 epoch 轨迹次序重放，两个完整 checkpoint 的合约与优化器布局检查，393 个适配器张量与末轮 checkpoint 精确相等，6-token 的合成文字缓存探测 logits 有限且长度正确。验收回执 `artifacts/checks/stage3_e2_porto_west_factors_qwen_math_4090s_seed42_sft_attempt1_validation_terminal_attempt1.json` SHA-256 `6efd8dc3fa766693a5000e75b0d8535dc3acdb078946c26bff72280059990646`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --frozen python -m htp_reproduction.verify_stage3_e2_pilot10_route_sft --sft-run artifacts/runs/porto/stage3_e2_porto_west_factors_qwen_math_4090s_seed42_sft_attempt1 --sft-sha256 dcfb79e4099185bc106427a833ad685a4c840f4bfb76a86d7f5bcab425a9060e --engineering-run artifacts/checks/stage3_e2_porto_west_factors_qwen_math_4090s_seed42_engineering_attempt1 --output artifacts/checks/stage3_e2_porto_west_factors_qwen_math_4090s_seed42_sft_attempt1_validation_terminal_attempt1.json
```

认证终态触发 `artifacts/inference/stage3_e2_porto_west_to_porto_west_factors_qwen_graph_val_seed42_20261122_attempt1` 在 4090s GPU 3 上进行西区 368 条真实请求的图 mask Qwen 推理。随后同一脚本依次执行西区评分、东区 773 条真实请求推理及东区评分。
