# E2 路段因子表示与连续道路解码

固定 seed42 整 trip 10% 数据，4090s CPU。检验在已知公开首末道路、已知逐 occurrence 的真值因子序列时，分因子内容表示对原连续道路的保留和拓扑约束效果。此诊断不使用拟合好的 LLM，不产生模型路线，也不把无先验静态图对照计为跨城模型零样本。

| 方法组成 | 原始 ID / 本次因子和图 |
| --- | --- |
| 样本物理单元 | 一条固定整 trip 的完整 `cpath`，保持全部道路 occurrence。 |
| 视图与覆盖 | 原连续序列首末道路作为公开条件，原顺序和长度保持；不采样、插值或使用逐点 opath。 |
| 输入特征与单位 | 静态道路长度 m、bearing 度、去重入度与出度，读取 CSV 行号为原 road ID；不使用任何速度估计、POI 或城市专用道路类别。 |
| encoder/downsampling | 本诊断没有神经网络。道路 ID 单次查表得到固定四因子，无下采样。 |
| token 时间/空间支持 | 一个原 road occurrence 一组四个有类型的原子；没有对齐 GPS 点或时长。 |
| quantizer/codebook | 固定边界离散，不训练码本。长度阈值 [10/25/50/100/200/500] 米，等边界归下一档；方位按 floor((degrees+22.5)/45) mod 8，缺失单独一档；两向度分别 cap4。 |
| decoder 与时间锚点 | 固定公开端点；因子逐位置精确匹配，有邻接臂用 Viterbi，同权更小前序 road ID，数可行路线至上界2；无邻接臂逐位置独立选择。未执行 GPS 解码。 |
| 初始化与冻结 | 固定原路网及上述离散箱，唯一数据统计来自同城 selected TRAIN 道路出现次数；另有零权重、只用静态图的对照。 |
| reconstruction/VQ loss | 不训练，不使用 VQ 或深度重建损失。 |
| 新增 loss 与权重 | 路径得分是各 road 的 log(1+TRAIN 计数) 求和；零先验替换为零。现阶段无监督模型损失。 |
| 训练数据及超参 | 固定 seed42 10% TRAIN、VAL，原分区验证，CPU解码，无 optimizer 或 epoch。TEST封存。 |
| 评估与对齐 | 真值 cpath 只生成用于此工程诊断的因子序列和对照标签；逐 trip 报完整路线、拓扑合法、逐 occurrence、歧义。每项分母包含全部请求。 |

两城粒度与类型词表可完全复用，固定 atom 数 7+9+5+5=26。每次道路 occurrence 用四个 typed atom。这里的词表是内容子词表数量和符号数测量，不等同于 Qwen 输出 token 实测。原有 road ID 组的原始词表由认证路网大小给出。静态路网 arcs 保持原方向，禁止在无边时补造道路。

| 城市 | VAL | 原道路 occurrence | 原道路词表 | 因子词表 | 静态有区别总 tuple |
| --- | ---: | ---: | ---: | ---: | ---: |
| chengdu | 2605 | 66220 | 39503 | 26 | 943 |
| porto | 2422 | 104100 | 10537 | 26 | 727 |

| 城市 | 解码 | 完整路线精确 | 合法/全部请求 | 道路 occurrence 精确 | 非唯一解 |
| --- | --- | ---: | ---: | ---: | ---: |
| chengdu | raw_road_ids | 100.0000% | 100.0000% | 100.0000% | 0.0000% |
| chengdu | factor_only_train_prior | 0.0000% | 0.0000% | 19.5938% | 100.0000% |
| chengdu | factor_graph_train_prior | 97.3896% | 100.0000% | 99.7931% | 6.7179% |
| chengdu | factor_graph_no_prior | 95.8925% | 100.0000% | 99.4533% | 6.7179% |
| porto | raw_road_ids | 100.0000% | 100.0000% | 100.0000% | 0.0000% |
| porto | factor_only_train_prior | 0.0000% | 0.0000% | 33.0970% | 100.0000% |
| porto | factor_graph_train_prior | 99.9174% | 100.0000% | 99.9981% | 0.6193% |
| porto | factor_graph_no_prior | 99.6697% | 100.0000% | 99.9914% | 0.6193% |

两城都独立复核逐行输出 SHA、冻结 canonical ID 和聚合统计。首轮使用逐点 `opath`，导致参考真值自身的邻接合法率为 0，属于字段错误，整轮结果无效。切换 `cpath` 后，完整参考合法率和有图解码合法率均为 100%。两项回归测试均通过，覆盖两个字段有差异、端点和有多个候选的最短动态状态。

## 复现

权威目录 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113`。

- chengdu attempt1（错误输入，结果无效），Git `a9ebc54629a03a49feb26946ed96e9289999704e`，权威 `artifacts/diagnostics/stage3_chengdu_e2_pilot10_content_route_audit_seed42_20261122_attempt1/run.json`，SHA-256 `520e8bda18e0f413c8855a3f998ad1176b1b970a0ad9a431027bd8082eab99cf`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_content --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --manifest-sha256 f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6 --output artifacts/diagnostics/stage3_chengdu_e2_pilot10_content_route_audit_seed42_20261122_attempt1
```

- chengdu attempt2（有效），Git `8396062d3118726407699dab5cf2341f18633a57`，权威 `artifacts/diagnostics/stage3_chengdu_e2_pilot10_content_route_audit_seed42_20261122_attempt2/run.json`，SHA-256 `7093661b44baf4e2b1a01efe70d35d1afcb7228071c57756d8d7116b6b620d6f`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_content --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --manifest-sha256 f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6 --output artifacts/diagnostics/stage3_chengdu_e2_pilot10_content_route_audit_seed42_20261122_attempt2
```

- porto attempt1（错误输入，结果无效），Git `a9ebc54629a03a49feb26946ed96e9289999704e`，权威 `artifacts/diagnostics/stage3_porto_e2_pilot10_content_route_audit_seed42_20261122_attempt1/run.json`，SHA-256 `aca1b31db725009576d84bae2abfba9bf33e68e6a3df67968300cf26079287fb`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_content --city porto --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --manifest-sha256 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 --output artifacts/diagnostics/stage3_porto_e2_pilot10_content_route_audit_seed42_20261122_attempt1
```

- porto attempt2（有效），Git `8396062d3118726407699dab5cf2341f18633a57`，权威 `artifacts/diagnostics/stage3_porto_e2_pilot10_content_route_audit_seed42_20261122_attempt2/run.json`，SHA-256 `7630d681da41a937a624d88f525863a867c4550fde060bed72f1c00edddd0cc9`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_content --city porto --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --manifest-sha256 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 --output artifacts/diagnostics/stage3_porto_e2_pilot10_content_route_audit_seed42_20261122_attempt2
```

正式同城生成和跨城模型迁移仍需由仅见公开条件的模型产生因子序列，再接入上述图解码。
