# Porto E-POI 配对语料、训练入口与生效门槛

POI 字段只提供已公开且已观测道路的静态历史计数。使用等长的字段掩码控制长度和位置，旧无新增输入的 E3-c 可作为额外描述性参照。本次先制作训练数据，未开始模型训练或生成评估。

原始历史档为 Geofabrik 2014-01-01 PBF 内保留且编辑时间严格早于 2013-07-01 00:00 UTC 的公开节点。`road_poi_counts.npz` SHA-256 `bb697b091269c183c8c81cb1f45bbaa765d6a1eadf370eb966557615175f6816`。列 `train_road_visits` 不进入特征。office、healthcare 两键在保守存档内全无观测，不纳入 POI 向量。原 D6 路网与 E3-c 索引按实际文件哈希绑定。

| 方法组成 | 原任务与共有控制 | POI 配对实施 |
| --- | --- | --- |
| 样本物理单元 | Porto 固定 10% 原生整 trip；每路 occurrence 可对应一个 POI 向量 | 两臂使用相同样本；有连续道路标签的下一道路样本接受监督 |
| 视图构造与覆盖范围 | 给定路线读取经核验的公开完整路线；下一道路按原点索引 [0:floor(4N/5)] 后独立地图匹配，仅读已观测前缀 | 和旧 E3-c 输入相同；匹配失败沿用 `<match_failed>`，两臂无可用道路特征 |
| 输入特征与单位 | 原城市、途经道路、原 rhythm 及时间等公开输入；旧 tokenizer token ID 保留 | 500 m 整段折线附近历史节点标签。每 observed road occurrence 加 total、amenity、shop、tourism、leisure 共五个 token。赋值为 0/1/2–3/4–7/8–15/16+；对照各字段各一掩码 |
| encoder/downsampling | 冻结 E3-c，原道路 occurrence 块、CNN 三次 stride2、块间因果 | Qwen 读取追加特征，冻结原 E3-c 编码和输出格式 |
| token 时间/空间支持 | 原 E3-c RQ tuple 和秒级 duration；每 POI slot 属于同一条可观测路段的静态 500 m 半径 | 同一观察支持，POI 值相异；计数零只表示保守存档内未观察到 |
| quantizer/codebook | 冻结 RQ4 32/64/128/256，原受控码本不更新 | 五字段 ×（六箱 + 掩码）35 个公共 Qwen 原子符号，无可训练 VQ 变化 |
| decoder 与输出时间锚点 | 预定给定路线复用 E3-c 生成→GPS decoder，输出按自己的 duration/cadence；下一道路输出单一 road ID | POI 不参与 GPS 后处理或评测参考；当前语料未执行解码 |
| 初始化与冻结模块 | 共用固定 Qwen3-1.7B BF16 基模型、完全相同词表和 seed42 初始化 | 只有 FP32 LoRA 和扩展 token 行可训练。给定路线和下一道路各自配对，各两臂的新模型从同策略起步 |
| reconstruction/VQ loss | 不适用，冻结源 RQ 和编码 | 两臂相同 |
| 新增 loss 与权重 | 与既有 E3-c 相同，用户/助手前缀全部忽略，只计答案+EOS | 按每次优化的有效 label token 数归一化的交叉熵，权重 1；语料阶段无优化器 |
| 训练数据与超参数 | 固定 seed42，给定路线 TRAIN/VAL 为 51,377/2,422；下一道路有标签 50,079/2,364，另保留 1,298/58 无标签 | 同一任务两臂同序、同有效批 64、微批 2、两轮、保留尾批。math SDPA、AdamW 5e−4/wd1e−4、clip1、5% warmup 线性降至0 |
| 评估对齐与指标 | 全 VAL canonical ID。下一道路保留全请求并在同一有标签子集计算 top-1/5 | 生成评分保留无效样本，主要比较最长停车时长 JSD，保护有效 GPS 轨迹率。补齐 HTP8、PR-W 和速度 JSD |

## 生效门槛

两个主门槛在任何配对模型更新前固定。给定路线全 2,422 VAL 最长停车 JSD 相对减少至少 5%，有效 GPS 覆盖降低至多 1 个百分点；基线 JSD 为零时没有可计的相对减少。下一道路在相同的 2,364 个有标签 VAL ID 上 Acc@1 绝对增加至少 1 个百分点。两主门槛均满足才判两个任务共同受益，否则分别报告。每个臂仍走完整流程。

统一最长停车评分沿用 Stage2。先用半径 6,371,000 m 的 haversine 计算相邻点速度，正时间间隔且速度 ≤0.5 m/s 的连续累计时长取最大。一条请求一个直方图单位，生成失败、无采样间隔、有非正间隔各保留独立槽；使用原代码 bin、base2 JS 加 1e-10 平滑。GPS 采用实际生成时长，无真值时间对齐回填。

## 执行与状态

截至 04:20 CST，给定路线的两组已各写完 51,377 TRAIN 和 2,422 VAL，答案 token 分别为 12,108,002／556,790，按样本逐行同长同标签。最长 TRAIN context 1,979 token。观察 POI 与掩码只在预定 POI token 槽不同。下一道路处理仍在运行。

跟踪语料实际 Python PID 3757877、startticks 1188077389 的 CPU 进程 PID 3762069。确认已完成后调用 `verify_stage3_e_poi_pilot10_pairs`，逐条从原任务提示和 D6 重放值，检查两个词表输入、完整回答和无标签请求；随后运行四组 `stage3_e_poi_pilot10_sft --mode preflight`。同一组正式训练须通过实际最重几何的 GPU 工程回放。

权威工作目录 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113`。语料代码和门槛 Git `ba02d3cb13d1907650cc47dd53493a7caba8e950`，独立复算 Git `46309832b9b4852f33de39583df31b2d2f424a40`，训练与 CPU 预检入口 Git `5ca32c0835b8b3cee6ef3a1c265ba2b5db6fcc21`。两项语料单测通过。当前为可复现实验设计及运行中记录。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_pairs --given-route artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --next-road artifacts/stage4_tasks/stage4_porto_e3c_pilot10_u_corpora_seed42_20261122_attempt1 --given-route-terminal artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --next-road-terminal artifacts/checks/stage4_porto_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --given-route-terminal-sha256 d7ef671f0fd6e3af5ff0cb5900d025d8c0361fadf710736ab099e19fbbfc4cf8 --next-road-terminal-sha256 963039a68b88caf7e999b789fd6aacc9d91c6094dd718841fac74c190d07a755 --poi-audit artifacts/diagnostics/stage3_porto_pilot10_e_poi_d6_coverage_seed42_20261122_attempt2 --poi-sha256 3cd4e3305ecf3b634b5b6f595d14b6c4277e93e6f0c76618a7ea516575c44c68 --output artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1
```

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage3_e_poi_pilot10_pairs --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 "$(sha256sum artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1/run.json | cut -d' ' -f1)" --output artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json
```

正在写入 `artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1`，CPU 追踪日志 `artifacts/logs/launch_stage3_porto_e_poi_pilot10_pairs_validation_seed42_20261122_attempt1.log`。

## 实际四份语料、独立复验和 CPU 训练预检

04:23:56 CST 四份配对语料完整结束。给定路线已覆盖 51,377 TRAIN / 2,422 VAL。下一道路覆盖相同请求，实际有监督 50,079 TRAIN / 2,364 VAL；1,298 / 58 个无标签请求均保留在各臂的 unsupported 分片。所有答案 token IDs 和每个 ID 的输入长度配平。统计包含相同 E3-c 和扩展词表，只有可观测道路 POI 槽中输入的符号不同。语料 run.json SHA-256 `d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8`。

独立逐行复验于 04:29:24 CST 结束。从原任务恢复可见道路和所有标签，独立从历史数组重算 500 m 计数分箱，重放控制臂和 POI 臂实际 Qwen 前缀，检查每个 ID 和每个支持状态，全部通过。实读全部输出哈希。下一道路原匹配失败 307 TRAIN / 17 VAL 的公共输入未增加 POI 值。

| 任务 | 组 | 每轮有标签 TRAIN | 监督 token／轮 | context token／轮 | 两轮优化步 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| given_route | masked | 51377 | 12108002 | 38756809 | 1606 |
| given_route | poi | 51377 | 12108002 | 38756809 | 1606 |
| next_road | masked | 50079 | 100158 | 23461876 | 1566 |
| next_road | poi | 50079 | 100158 | 23461876 | 1566 |

各任务两臂的排序后 TRAIN ID SHA、两轮逐 epoch sampler 哈希、样本数、每轮真实监督和实际 context token 合计一致。CPU 阶段已完成，等待可用 GPU 做正式回放与训练。

- 独立复验 Git `178310753beffe427e514a0cc2e88d7cb6556b24`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json` SHA-256 `bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.verify_stage3_e_poi_pilot10_pairs --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --output artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json
  ```

- given_route masked，Git `178310753beffe427e514a0cc2e88d7cb6556b24`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_given_route_masked_seed42_20261122_preflight_attempt1/run.json` SHA-256 `d63e2f998d2f4a9642c1d6836b10bbb4bd54d458e713c7b231922121f5e18303`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_sft --mode preflight --task given_route --arm masked --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_given_route_masked_seed42_20261122_preflight_attempt1
  ```

- given_route poi，Git `178310753beffe427e514a0cc2e88d7cb6556b24`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_given_route_poi_seed42_20261122_preflight_attempt1/run.json` SHA-256 `7b4556bce62ef04a4dfb8d665510cf008f9e25c95d70cd448f8c04587c7f5410`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_sft --mode preflight --task given_route --arm poi --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_given_route_poi_seed42_20261122_preflight_attempt1
  ```

- next_road masked，Git `178310753beffe427e514a0cc2e88d7cb6556b24`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_next_road_masked_seed42_20261122_preflight_attempt1/run.json` SHA-256 `2a6a6981fb38bd0cb5ad741123324f2a525a24c0a6f376812f77a84bb4390932`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_sft --mode preflight --task next_road --arm masked --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_next_road_masked_seed42_20261122_preflight_attempt1
  ```

- next_road poi，Git `178310753beffe427e514a0cc2e88d7cb6556b24`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_next_road_poi_seed42_20261122_preflight_attempt1/run.json` SHA-256 `810665c2fbed51876affbf0e538a7e31bb5120e430eecd887e959ee1fc94b415`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_sft --mode preflight --task next_road --arm poi --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_next_road_poi_seed42_20261122_preflight_attempt1
  ```

## 最终适配器验证和评分入口

代码 Git `92f9cb02f20710bb5092584bc0daa8fa4cc1d774` 独立核对工程回放、全部 TRAIN journal、实际训练顺序及完整两轮 checkpoint。最终导出适配器须与第二轮保存的权重逐张量一致、在固定 Qwen 上通过有缓存的前向。该验收为以后的训练运行准备，实际 POI 模型尚未训练。

评估 Git `4cd61309cd45faa9540c86efe3b422073ae8b74f` 含真实推理、隔离评分和配对判定三个入口。两臂使用相同组序、16 个请求的左 padding batch。给定路线保持同一 max_new_tokens=768、温度 0.7、top-k 20、top-p .95、单束采样，按 canonical ID batch 顺序 seed42+批次编号重置。只有前缀张量送入 Qwen。所有预测先落盘，再独立验收 EOS、样本 ID、真实输出 token 与原公开路线。冻结 E3-c 解码器只读取生成答案和公开路线，使用模型发出的时长恢复 GPS，参考位置只在评分阶段读取。下一道路预测用最后一位置的全词表分数，在原 Porto 10,537 个道路词符内排序，分数并列按较小 ID 处理，保留无标签请求。

正式逐臂评分结束后，比较器再核对不同适配器、相同原始语料、同任务完整 TRAIN samplers、同监督/上下文预算、同一 VAL 分母与逐条输入布局。随后执行已冻结的最长停车时长和下一道路门槛。运行测试 `uv run --frozen pytest -q tests/test_stage3_e*poi*.py tests/test_stage3_e2_pilot10_route_eval.py` 共 7 项通过。

### 四份实际 VAL 的公开输入预检

| 任务 | 臂 | VAL 请求 | 有标签 | 实际前缀 token |
| --- | --- | ---: | ---: | ---: |
| given_route | masked | 2422 | 2422 | 1232576 |
| given_route | poi | 2422 | 2422 | 1232576 |
| next_road | masked | 2422 | 2364 | 1093263 |
| next_road | poi | 2422 | 2364 | 1093263 |

同任务两臂逐条 `traj_id`、前缀长度、匹配状态和有标签指示的哈希完全一致。给定路线布局 SHA-256 `b758f88854d7059c0d36c35e228e362a634555e8a65b71b807abc24303a9f027`；下一道路布局 SHA-256 `095165c69316bf514f94bcf56b737008e1572f3c928eec4b4ff72199a863cb0f`。四份都是 CPU 实际公开输入预检，模型输出和比较结果需要 GPU 完成训练后测量。

- given_route masked，Git `4cd61309cd45faa9540c86efe3b422073ae8b74f`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_given_route_masked_val_preflight_seed42_20261122_attempt1/run.json` SHA-256 `cc77916bc1f292e0179e939e8e1490bc62e20fb1817eb31393f50ee0f01d52fa`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_eval --operation preflight --task given_route --arm masked --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_given_route_masked_val_preflight_seed42_20261122_attempt1
  ```

- given_route poi，Git `4cd61309cd45faa9540c86efe3b422073ae8b74f`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_given_route_poi_val_preflight_seed42_20261122_attempt1/run.json` SHA-256 `0d398579463e0a4d3816b2732edeb4b65096c9dd615643fe30e6d086d36f4a89`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_eval --operation preflight --task given_route --arm poi --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_given_route_poi_val_preflight_seed42_20261122_attempt1
  ```

- next_road masked，Git `4cd61309cd45faa9540c86efe3b422073ae8b74f`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_next_road_masked_val_preflight_seed42_20261122_attempt1/run.json` SHA-256 `211ba29d97085051d1b6cf1770de1087cf7a6da867828d28ec858d41541341d1`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_eval --operation preflight --task next_road --arm masked --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_next_road_masked_val_preflight_seed42_20261122_attempt1
  ```

- next_road poi，Git `4cd61309cd45faa9540c86efe3b422073ae8b74f`，回执 `artifacts/checks/stage3_porto_e_poi_pilot10_next_road_poi_val_preflight_seed42_20261122_attempt1/run.json` SHA-256 `422bb0ca4eedfe72ad6c81e135e924ae3de582dd47116b0d2647e8c89c4fe66f`。

  ```bash
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    ionice -c 3 nice -n 8 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_eval --operation preflight --task next_road --arm poi --corpus artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1 --corpus-sha256 d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8 --verification artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json --verification-sha256 bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d --output artifacts/checks/stage3_porto_e_poi_pilot10_next_road_poi_val_preflight_seed42_20261122_attempt1
  ```

### 训练派发

脚本 Git `551f15bd3f7b9856e18246c36cfdd0b881a5c859`。调用 `bash scripts/run_porto_e_poi_pilot10_arm_20261122.sh <given_route|next_road> <masked|poi> <idle_GPU> <attempt>`。脚本先核对本臂实际 TRAIN/VAL 预检，再在经检查的空闲物理 GPU 完成工程、正式两轮 SFT、CPU 终态验收、真实 GPU 推理和 CPU 评分。所有运行产物使用独立 attempt 目录。当前等待 GPU。
