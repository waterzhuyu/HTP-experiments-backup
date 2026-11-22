# E2 Qwen 路线语料和训练衔接

真实生成八份语料。每个域两种表示共享完全相同的 canonical 整 trip 排序和输入字符串，公开条件只有城市和原始首尾道路 ID。输出原始完整 `cpath`，写入两个边界控制符及 EOS。Porto 分区验证按 D5 已冻结的道路和样本清单。先匹配样本和优化器更新，原 ID / 四因子有不同输出 token 数、词表大小及计算量，实际 token 预算分开报告。

## 方法

| 方法组成 | 原始道路 ID | 共享四因子 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 完整 `cpath` 一条整 trip | 同一批整 trip，首尾公开 | 相同 |
| 视图构造与覆盖范围 | 原始完整连续路线，无重采样 | 与原始路线相同，Porto 两子区由已冻结分区筛选 | 相同 |
| 输入特征与单位 | Qwen 英文固定模板、城市名和以普通数字编码的公开首尾道路 ID | 实际 Qwen 前缀逐行与原始道路臂完全相同；目标无额外时刻、长度或原 GPS | 相同 |
| encoder/downsampling | 静态道路符号，无神经 encoder | 静态分箱长度米、方位度、有向入出度。长度切点 10/25/50/100/200/500 m；8 居中方位加未知，入出度截断至 4 | 道路表示 |
| token 时间/空间支持 | 每个有向道路 occurrence 一个 `<e2_road_i>` | 每个 occurrence 四个原子，顺序长度／方位／入度／出度，含首尾 | 输出码长 |
| quantizer/codebook | 每城原道路 ID，共成都 39,503、Porto 10,537 | 共 26 个有类型符号，外加两种边界控制；无可训练 VQ | 新增词表及维度 |
| decoder 与输出时间锚点 | 语料阶段未执行解码 | 后续使用实际 Qwen 输出，静态有向图按公共端点和有限长度解码，未执行 GPS 解码 | 同语料阶段 |
| 初始化与冻结模块 | 同一固定 Qwen3 基础文本词表；只创建 tokenizer | 基词表及端点编码完全相同，新答案符号布局相异，无 LLM 权重前向构造 | 答案词表 |
| reconstruction/VQ loss | 不适用 | 不适用 | 无 |
| 新增 loss 与权重 | 语料阶段不优化；文本 assistant 前缀忽略，答案和 EOS 的 label 有效 | 同规则，无截断或删样本 | 相同 |
| 训练数据与超参数 | 城市固定 10% 原 TRAIN/VAL，seed42 | 同城同 ID；Porto 东西各固定 TRAIN 8,121，且为直接子集；CPU 分片 1024 | 相同 |
| 评估对齐与指标 | canonical ID 与答案边界 | 逐行 Qwen IDs 完全重放，检查相同前缀、实际答案长度和包含 EOS；记录 context 上限 | 相同 |

## 产物与验收

| 域 | TRAIN | VAL | TRAIN 答案 token 原 ID / 因子 | VAL 答案 token 原 ID / 因子 |
| --- | ---: | ---: | ---: | ---: |
| chengdu | 51653 | 2605 | 1470266 / 5416187 | 74035 / 272695 |
| porto | 51377 | 2422 | 2420272 / 9218695 | 111366 / 423666 |
| porto_west | 8121 | 368 | 361482 / 1372839 | 16518 / 62760 |
| porto_east | 8121 | 773 | 343913 / 1302563 | 31812 / 120291 |

独立读回 284 个输出文件，复核每个文件 SHA，重放全部原始路线、冻结 ID、两臂 Qwen 前缀和答案边界。源字段 `cpath`，未重采样、无 GPS 解码、无 TEST 读取。CPU 工序 03:48:06 CST 完成。成都、Porto 全域 raw TRAIN 最大 context 为 205/212，factor 为 562/596。

运行 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`。工作目录 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113`。run.json SHA-256 `c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26`，日志 `artifacts/logs/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1.log`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  ionice -c 3 nice -n 10 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_corpus \
  --chengdu-manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 \
  --chengdu-sha256 f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6 \
  --porto-manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 \
  --porto-sha256 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 \
  --regions artifacts/diagnostics/stage3_e2_pilot10_porto_d5_regions_seed42_20261122_attempt1 \
  --regions-sha256 d6ac755889e11178b6155bd43712aa7a487b80e3be873117fcc929c0e7159e92 \
  --output artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1
```

## 训练衔接

Qwen3-1.7B 路线 SFT 入口复用 E3 的训练核心，源模型文件、语料 SHA、每轮谱和对答案 token 的损失归一化逐组固定。LoRA r16/alpha32/dropout .05、有效批量 64、微批 2、两轮、AdamW 5e−4 与 wd 1e−4、clip1、5% warmup 线性衰减、math SDPA、CPU randperm seed42+epoch 保留尾批。区域臂各计划 254 更新；成都全域 1,616，Porto 全域 1,606。`638fd0c` 的 13 项 CPU 测试含不允许方向错误、公开端点、类型、预算上限和无 EOS 的失败保留。真实生成推理入口和 GPS 评价后续完成。
