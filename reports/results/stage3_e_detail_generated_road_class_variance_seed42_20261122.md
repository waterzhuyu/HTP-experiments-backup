# E-detail 两城真实生成的道路等级偏移方差

## 切分与配对方法

固定 10% 全部 VAL 请求，seed 42。Chengdu TRAIN 51,653、VAL 2,605，Porto TRAIN 51,377、VAL 2,422，TEST 封存。在两城已封存的 E3-c 给定道路真实生成上复查原 Cartesian、局部回归、Gaussian、AR(1)、Flow 的横向偏移方差。参考与生成分别使用各自的已匹配道路，所有生成臂路段、时间、点数、EOS 与失败状态一致。无多视图、重采样、逐点真值对齐或 GPS 重建重跑。

生成输入、冻结 64 维四层 RQ（32/64/128/256）、decoder stride、token 时间支持、头权重和采样设置继承源运行；本次仅读取已封存坐标和道路，不执行模型前向、编码/量化、损失或优化。校验源 tokenizer 认证及输入 SHA256 时在 CPU 装载其冻结权重。用同城米制投影将 GPS 投到已分配的道路折线，按切向的左法向得到带符号横向偏移 `l_i`（米）。沿用源道路等级字段，Chengdu 用 `road_type` 原字符串（合并道路保留组合标签），Porto 用 `highway_type` 原整数编码。缺等级保留 unknown；有效几何按点加权，每级分别计算 `Var(l)=sum((l_i-mean(l))^2)/n`（m²，ddof=0）、平均偏移、参考和生成点数及 Wasserstein 距离。任一侧低于 30 点标为稀疏，无样本侧的方差保留空值。下表额外给出两侧均至少 30 点且参考方差为正的等级中，绝对相对方差误差的跨等级中位数。该统计为描述性结果，无单独验收阈值。

## 结果

| 城市 | 有效生成 / 请求 | 参考 / 生成点 | 等级总数 / 纳入中位数 | Cartesian | 回归 | Gaussian | AR(1) | Flow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chengdu | 2506 / 2605 | 148462 / 157472 | 36 / 19 | 89.63% | 96.88% | 39.66% | 51.62% | 41.87% |
| Porto | 2387 / 2422 | 101905 / 94879 | 8 / 8 | 87.14% | 84.73% | 33.24% | 29.73% | 35.96% |

各城参考点最多的四个等级的方差（m²）：

| 城市 | 道路等级 | 参考 / 生成点 | 参考 | Cartesian | 回归 | Gaussian | AR(1) | Flow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chengdu | primary | 59652 / 64331 | 121.70 | 20.23 | 7.67 | 149.68 | 116.63 | 125.17 |
| Chengdu | secondary | 30097 / 31368 | 138.40 | 20.68 | 7.37 | 141.65 | 113.64 | 131.53 |
| Chengdu | tertiary | 26809 / 27607 | 140.07 | 15.15 | 4.97 | 145.36 | 122.03 | 127.43 |
| Chengdu | trunk | 13908 / 16551 | 52.79 | 11.82 | 4.11 | 107.83 | 92.06 | 99.10 |
| Porto | 4 | 45915 / 42816 | 71.39 | 4.98 | 6.46 | 77.43 | 76.93 | 76.08 |
| Porto | 2 | 19661 / 19203 | 183.58 | 135.40 | 118.18 | 174.52 | 156.06 | 218.73 |
| Porto | 5 | 12768 / 11566 | 129.79 | 32.66 | 60.80 | 136.86 | 133.86 | 127.43 |
| Porto | 3 | 12264 / 9780 | 196.24 | 47.18 | 33.39 | 113.20 | 103.67 | 128.94 |

Flow 的方差误差中位数在成都比 AR(1) 低 9.75 个百分点、在 Porto 高 6.22 个百分点，两城均低于 Cartesian。原五项生成迁移门槛仍独立以 ACF1 和空间/物理分布为准。

## 证据和可复现命令

尝试 1 的两个 CPU 运行都因语料来源对象缺少原生归一化与切分信息退出。修复提交 `31f0856c675ccde036ea8fe47a1f2456b1d38ee4` 改用已有原生资产认证入口，保持样本、指标及源产物一致。正式输出使用新 attempt2；E-detail 测试 10 项通过。

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e_detail_pilot10_generated_road_classes \
  --detail-run artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_generated_tokens_seed42_20261122_attempt1 \
  --detail-sha256 c255c8abe5defd528faa49cc0164d77b2657822acc740294d3091364391b2876 \
  --output artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_generated_road_classes_seed42_20261122_attempt2
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e_detail_pilot10_generated_road_classes \
  --detail-run artifacts/diagnostics/stage3_porto_e_detail_pilot10_generated_tokens_seed42_20261122_attempt1 \
  --detail-sha256 fb8ea62771799fa517e4dea33d27742421b47993a697445d96313f64154f84bf \
  --output artifacts/diagnostics/stage3_porto_e_detail_pilot10_generated_road_classes_seed42_20261122_attempt2
```

- chengdu 输出 `artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_generated_road_classes_seed42_20261122_attempt2`，运行收据 `8b8c3a4bab6254d47d476a78ba6a950234b0d6f7f6034a4f8038d4b4ad2c9189`、`metrics.json` SHA256 `9d74c07bfa42233eb6dc6c58250ae5b8a6bc4aaf581e3d196dcf60c04b128407`。每城绑定 681 路源和产物字节，CPU 0 GPU 小时。类别级指标见 `metrics.json`。
- porto 输出 `artifacts/diagnostics/stage3_porto_e_detail_pilot10_generated_road_classes_seed42_20261122_attempt2`，运行收据 `5e40febd02d8b277ae68906ee13cc7b81b7b135d6d567f969fb8f65acba16f60`、`metrics.json` SHA256 `50a95731cbb58d992b6072260f27e4fe553b02dc4f80983a0c240ae4a25d7997`。每城绑定 681 路源和产物字节，CPU 0 GPU 小时。类别级指标见 `metrics.json`。
