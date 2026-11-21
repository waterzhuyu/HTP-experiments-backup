# E-detail 固定 10% 细节头对比

两城各自使用 E3-c 的 100 轮冻结 tokenizer。Chengdu TRAIN/VAL 为 51,653/2,605 条整轨迹，Porto 为 51,377/2,422；seed42，TEST 封存。各头看到同一批原始点。按原时刻保留重复间隔，在整轨迹、道路 occurrence 或零正间隔处重置。原代码、预测 road-center 及 true count/time 固定。本轮比较原点重建，生成端需要另跑真正预测的 token。

| 方法组成 | 原 Cartesian 参照 | 局部回归 / 高斯 / AR(1) | 流匹配 |
| --- | --- | --- | --- |
| 样本物理单元 | 固定整 trip 的每个原点 | 相同 | 相同，按 reset 切为独立段 |
| 视图和覆盖 | 完整 native | 无增强或重采样 | 相同 |
| 特征与单位 | 原冻结解码 hidden | 共同 frozen hidden；切向/左法向 offset ÷ 30 m | 另拼二维 flow state 及 t |
| 编码与下采样 | 原 E3-c | E3-c 不变，只训细节头 | 同样冻结；小头的两层 k3 stride1 卷积 |
| token 时空支持 | 原道路、RQ4、秒级 duration，真实点数/时间 | 相同 | 相同 |
| 量化与码本 | E3-c 终态 100 轮 | 相同 | 相同 |
| GPS 解码与时间 | 冻结 percent head、Cartesian offset、native 时间 | 预测道路切向基旋回经纬度米制并叠加在原预测 road-center | 同一预测中心和原时间，32 步显式 Euler |
| 初始化与冻结 | 原已训练 dxy head | 复制原首层并继续训练，mean 初始化零；高斯 sigma 初始 5 m，AR rho 初始 .1 | 独立 seed42，末层为零 |
| 重构与 VQ | 冻结，无训练更新 | 局部回归 MSE；高斯 NLL；无 VQ 更新 | 无 VQ 更新 |
| 新增损失、权重 | 不适用 | 高斯的异方差条件 NLL，含 sigma 的对数 Jacobian。AR 以 rho^gap 的前残差和 1-alpha² 为条件方差。各自唯一损失，权重 1 | 线路 (1-.99t)ε+ty，目标速度 y-.99ε。有效点 MSE 权重 1 |
| 训练预算 | 无新增预算 | 五轮，32 整 trip/批，保留尾批；AdamW 1e-3、wd .01、clip1、常数 LR，期末模型 | 同样本和更新次数；增加训练噪声 seed42043，参数与计算量不同 |
| 评估对齐 | 所有原点、同轨迹同时间 | 解析 mean，seed42042 采样；原 HTP8 和未舍入 PR、横向 W、ACF1–5、道路等级方差、速度/停车、点位 RMSE | 同指标；均值用 seed42044 四对正负初值共八次求解 |

TRUE 参考偏移在原匹配位置的道路局部基中归一化。各相同点/时间使用原冻结模型预测位置处的同一套道路基。每轮按 seed42 发生器乱序，每批点及坐标等权。每个概率头的尺度范围为 0.3 到 100 米，AR 各维 0.99×sigmoid(rho) 且使用 Δt/城市原生 cadence 的幂。AR reset 后不带前段状态。Flow 与 AR 同时改变架构、初始化、分布族和损失，是容量对照。

配对门槛沿用冻结前一次筛选。不修改 5% 阈值。Gaussian 比局部回归的横向 W、PR-W 均下降至少 5%，mean GPS RMSE 增幅至多 5%。AR 比 Gaussian 的 ACF1 绝对误差下降至少 5%，横向 W、PR-W、mean RMSE 各增幅至多 5%。Flow 比 AR 的 ACF1 绝对误差下降至少 5%，横向 W、PR-W、速度 JS、最长停车 JS、八采样 mean RMSE 增幅各至多 5%。相对变化用 (new-old)/max(abs(old),1e-9)，不可定义的主指标不能通过。

32 trip/批用于固定 10% 扩大实验，旧 1,024/256 筛选是 8 trip/批。四组在同城固定新预算，成都每头共 8,075 更新，Porto 每头共 8,030 更新。道路基使用市域中点纬度米制的最近非零线段，平局选最早线段。此轮重建的 ACF 不跨 reset，按 native 观测索引，无固定秒 lag。速度和停车按共享的阶段二全 trip 扩展定义统计。以上口径与旧探索范围一起记录。

`scripts/run_e_detail_pilot10_heads_20261122.sh` 等待指定活跃特征脚本结束，再依次读取两个城市正式终态及其 SHA。它使用 CPU 独占槽，每城完整加载一次缓存，四头各保存训练历史、完整 VAL 指标和权重 SHA。原 GPS 不离开服务器。单城入口支持 `--heads` 及新输出路径以定位失败。每次开始之前验收来源、精确 canonical IDs 和 shard digest。

本次测试含四头均用真实上游评分路径完成最小训练和评估、AR 重置、流匹配 mask、缓存缺失或字节篡改防护、真实解码器对齐，7 项通过。真实固定 10% 头实验以已完成缓存为启动条件。

## 成都前三个头的终态核验

同一冻结 Cartesian 参照和完整 2,605 条 VAL，共 148,462 个原始点。三个头各完成 8,075 步；各指标文件的 SHA-256 与独立 run receipt 逐项相符。

| 头 | 横向 W (m) | PR-W (m) | ACF1 绝对误差 | GPS RMSE (m) | 速度 JS | 最长停车 JS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| regression | 6.185568 | 6.281568 | 0.036371 | 622.737979 | 0.032437 | 0.160222 |
| gaussian | 1.911278 | 1.864173 | 0.841284 | 622.737842 | 0.053415 | 0.328632 |
| ar1 | 1.526831 | 1.512901 | 0.044158 | 622.748971 | 0.038253 | 0.214214 |

Gaussian 相对回归的横向 W 与 PR-W 分别下降 69.10% 和 70.32%，GPS RMSE 保护项通过。AR(1) 相对 Gaussian 的 ACF1 误差下降 94.75%，横向 W、PR-W 与 GPS RMSE 保护项均通过。Gaussian 的速度和最长停车 JS 相对回归上升，AR(1) 回落后仍高于回归；这些物理分布代价保留在表中。当前仅为冻结 tokenizer 的点位重建。Flow 的真实训练已完成，仍待评分和同预算配对。

- `artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_heads_seed42_20261122_attempt1/regression/metrics.json`，SHA-256 `0c2de1687fe374c260e950b8aea3e7234cdfafb017806dd41f559f6d727f3e52`。
- `artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_heads_seed42_20261122_attempt1/gaussian/metrics.json`，SHA-256 `34369b96604181b14b62ba1d14316f20adc9278b94bbc1cfc6d92440d5843554`。
- `artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_heads_seed42_20261122_attempt1/ar1/metrics.json`，SHA-256 `8911ace8e4d5cee1dc498a5987519545227104bd7f7b851db0817390dd5ba7cb`。

## 成都四头配对终态

Flow 在 2,605 条冻结 VAL、148,462 点的 oracle 重建上完成 8,075 次更新和评价。横向 W 0.258541 m、PR-W 0.158604 m、ACF1 误差 0.014432。相对 AR(1)，三个指标分别下降 83.07%、89.52%、67.32%；速度与最长停留 JS 分别下降 8.74% 和 12.87%；GPS RMSE 增 0.00660%。四组均覆盖同一完整点位分母，Gaussian、AR(1)、Flow 的三组预设门槛全部通过。Flow 的最长停车 JS 仍比局部回归高，结果限于使用真实道路、点数、时刻和代码的重建。

- 训练／评分 Git `19e05a45c0de1d4f79666490c6e5d3c0883a27d2`。总回执 `artifacts/diagnostics/stage3_chengdu_e_detail_pilot10_heads_seed42_20261122_attempt1/run.json`，SHA-256 `645b8c5cc6b53da49c28c04c3205310d4f5153a74e12818cd24c328769592d79`。
- 配对门槛 `paired_gates.json`，SHA-256 `1cc54be481aeafc79386768ceb644c38cc2abd5d8f15f71769f4a4e657aa3fb8`；Flow 指标 SHA-256 `292b3d52539aa54086ee9f5766167ebc218b9b3e0c9a86676889c87c8358b850`。

独立复算四个头的完整样本与点数、终态哈希、GPS 数组形状与有限值及配对门槛，均一致。生成端仍需要实际生成 token 的独立检查。

## Porto 四头配对终态

Porto 四个头均已在 4090s CPU 完成 8,030 步及 2,422 条冻结 VAL 共 101,905 个原始点的评分，2026-11-22 03:23:26 CST 结束。验证每个头的 run、指标、权重、历史及输出数组哈希，并复算配对门槛。偏移、时间与解码方法见上表。

| 头 | 横向 W (m) | PR-W (m) | ACF1 绝对误差 | GPS RMSE (m) | 速度 JS | 最长停车 JS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| regression | 4.108472 | 4.141436 | 0.104175 | 351.164059 | 0.032256 | 0.153522 |
| gaussian | 1.917225 | 1.884233 | 0.681593 | 351.176454 | 0.053275 | 0.277859 |
| ar1 | 2.105350 | 2.088680 | 0.098617 | 351.181387 | 0.044220 | 0.194374 |
| flow | 0.381367 | 0.402849 | 0.000455 | 351.172810 | 0.038114 | 0.159118 |

- 高斯相对回归通过。横向 W 与 PR-W 下降 53.33%、54.50%；均值 GPS RMSE 增幅 0.00353%。
- AR(1) 相对高斯的 ACF1 误差下降 85.53%，但横向 W 和 PR-W 分别上升 9.81% 和 10.85%，超过各自 5% 保护线，配对未通过。
- Flow 相对 AR(1) 通过。ACF1、横向 W、PR-W 分别下降 99.54%、81.89%、80.71%，速度、最长停车 JS 分别下降 13.81%、18.14%，均值 GPS RMSE 下降 0.00244%。Flow 在两城均通过与 AR(1) 的对比，AR(1) 这一步未在两城同时通过。

目前评分使用真实道路、点数、原时间及冻结 tokenizer 的 codes。下一步使用阶段二的实际生成 token 验证迁移；本轮只支持相同条件下的重建比较。

运行 Git `59ea3c2569fbb9abbf10847ad147cafdd7ccbb99`。原 E3-c 100 轮冻结 tokenizer checkpoint SHA-256 `f3140a578b21dca3b11ecfbd4870d277971e469693ad100d585c218d64db91b6`。固定 population SHA-256 `48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25`。在 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113` 执行：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --frozen python -m htp_reproduction.stage3_e_detail_pilot10_train --city porto --features artifacts/diagnostics/stage3_porto_e_detail_pilot10_features_seed42_20261122_attempt1 --features-sha256 9d29c33f0284f9b46c7b7ef53f67397ff94cca326d7521d50164fa78ef975eb8 --output artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1
```

总回执 `artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1/run.json` SHA-256 `4a56154446cb6a9095c167beb45d6b28bd57f6888adad9a3101972aa2576b3ed`；配对门槛 `artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1/paired_gates.json` SHA-256 `257816682ff148face3625797a7a06ec1400d4a647469fc4279a94fac956bde0`。各头产物位于对应子目录。

- `artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1/regression/metrics.json` SHA-256 `43b87a08fb274e8af3d5596e7ad7007809413092b39a2b073a8ba7215793bd23`。
- `artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1/gaussian/metrics.json` SHA-256 `86db971f772f7596ac639ccb91bccf418003e7d054ff69aeb0258dc6e3d59cac`。
- `artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1/ar1/metrics.json` SHA-256 `a7f5ab013ee196038720c2cf1657c7544fa927764c3e8a297c262ef6a0a535da`。
- `artifacts/diagnostics/stage3_porto_e_detail_pilot10_heads_seed42_20261122_attempt1/flow/metrics.json` SHA-256 `2f9cdc7f0bb3e73ce73879f9062c3a2f16507b921f8663fc3bdf4614ee82681c`。
