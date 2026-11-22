# E-style 全局风格码终点泄漏探针

运行日 2026-11-22，4090s CPU，Git `f9313a67e4093feaa600f36fe51c4cadfc1de854`。两城的固定 seed42 整 trip 10% 分区均保持 TRAIN/VAL 用户隔离，TEST 封存。两城在道路和坐标分区的 log score 上均超过预设优势上限。该 32 码设计仍携带终点信息。

| 城市 | TRAIN / VAL trip | VAL 用户聚类 | 终点标签 | Top-1 真实码 / 置换码 | 准确率提升及单侧上界 | Log score 提升及单侧上界 |
| --- | --- | --- | --- | --- | --- | --- |
| Chengdu | 51,653 / 2,605 | 580 | 道路 | 0.88% / 0.31% | 0.57 / 0.99 pp | 0.291 / 0.373 nat |
| Chengdu | 51,653 / 2,605 | 580 | 4×4 分区 | 9.33% / 6.69% | 2.64 / 3.88 pp | 0.065 / 0.076 nat |
| Porto | 51,377 / 2,422 | 22 | 道路 | 4.09% / 2.53% | 1.56 / 2.21 pp | 0.477 / 0.558 nat |
| Porto | 51,377 / 2,422 | 22 | 4×4 分区 | 14.74% / 9.69% | 5.05 / 6.62 pp | 0.145 / 0.161 nat |

两城 VAL 全部有合格特征，32 码全部出现。有效码数分别为 28.41 和 29.99，运行耗时 90.25 和 88.73 秒，GPU 小时 0。Porto 验证折只有 22 个用户聚类。

| 方法组成 | 运行定义 |
| --- | --- |
| 样本物理单元 | 冻结整 trip，每个 trip 一个风格码。至少一个合格间隔用于码本拟合。缺少合格间隔时使用 TRAIN 众数码并记录掩码。 |
| 视图与覆盖 | 全原始点的时间顺序和最早单调道路出现次序。每个间隔使用右端点道路与当地时段，排除零秒、非有限和超过 60 m/s 的间隔；终点为最后原始观测。 |
| 输入与单位 | 经纬度为度，仅用来算大圆间距和定义独立的空间评分标签。时标为 Unix 秒，速度 m/s，加速度 m/s²。相对速度为观察速度除以冻结 E3′ TRAIN 道路时段先验。 |
| 编码与下采样 | 全 trip 五维。正时间加权的 log1p 相对速度均值和总体标准差、相对速度小于 0.25 的时长比例、按间隔中点时间差加权的 log1p 绝对加速度数值的均值和总体标准差。加速度使用相邻合格间隔的速度差除以中点时间差，无相邻合格间隔时取零。按 TRAIN 五维总体均值和标准差标准化，零标准差取缩放 1。 |
| Token 支持 | 1 个 ID 覆盖整 trip，32 个取值，固定长表示 5 bit。 |
| 量化与码本 | 每城在标准化 TRAIN 特征上拟合独立五维 K-means，32 中心，k-means++，Lloyd 算法，10 初始点组、每组最多 300 次迭代，容差 1e-4。中心按五维坐标字典序固定码号，最近平方欧氏中心分配。 |
| 解码与输出锚点 | 本次无 GPS 解码或生成。输出冻结码本、逐 split 的 trip ID、码号和支持掩码。 |
| 初始化与冻结 | E3′ 的先验及独立核验 SHA 如下。码本、标准化和分类器只在 TRAIN 拟合，VAL 使用冻结参数，无神经网络权重更新。 |
| 重建与量化目标 | 优化 TRAIN 标准化特征到分配中心的平方欧氏距离和，报告支持 trip 的均方量化误差。GPS 重建损失不适用。 |
| 新增损失 | 无神经目标。仅风格码的分类探针用 TRAIN 标签经验计数拟合，对每个码加入强度 100 的全局边际先验。全局边际按标签加一平滑。 |
| 数据与超参数 | 每城 seed42，float64 单线程 CPU，没有 batch、梯度、学习率或 GPU。冻结分区 run.json SHA 和完整文件哈希见运行证据。 |
| 评估与指标 | 终点标签为最终 GPS 点道路和 TRAIN 经纬度各用 25%、50%、75% 分位切出的 4×4 区域。比较 VAL 真实码和均匀置换 VAL 码的解析期望，辅助报告 TRAIN 边际众数。整用户聚类 bootstrap 2,000 次，四次判定分别使用单侧 98.75% 上界。两种标签的准确率提升上限 1 pp，log score 提升上限 0.02 nat。 |

## 复跑

在 `/workspace/guozuyu/HTP-full-reproduction-20261113` 使用干净的实验 Git。原命令如下，重跑时使用独立输出目录。

```bash
for city in chengdu porto; do
  case "$city" in
    chengdu) prior_sha=f95c9bf0dc532c90307a7dc4cddb182fb26a2a85240651183f88badfe32bc7a2 ;;
    porto) prior_sha=dc273e97f4254a056f235f5a09f830a9a313f70fbbfb18c0fe5054303eeccf78 ;;
  esac
  env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    nice -n 10 uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_probe \
    --city "$city" --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
    --prior "artifacts/diagnostics/stage3_${city}_e3prime_pilot10_train_prior_seed42_20261122_attempt2" \
    --prior-report-sha256 "$prior_sha" \
    --output "artifacts/diagnostics/stage3_${city}_e_style_pilot10_endpoint_probe_seed42_20261122_attempt1"
done
```

| 城市 | 冻结分区 run.json SHA-256 | 本实验终态 run.json SHA-256 |
| --- | --- | --- |
| Chengdu | f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6 | 065ef5498336c67e8afb9ce4908566832a83d2d362ee2a04e0cc3cae9cf928d8 |
| Porto | 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 | 8b82a3159b43b4fbaef746b6db35fb2b69392edc174eaf9268295e071e112d39 |

输出哈希、逐 split 冻结 ID、有效掩码和码频率已核验。日志位于 `artifacts/logs/stage3_<city>_e_style_pilot10_endpoint_probe_seed42_20261122_attempt1.log`。

后续保留无风格信息与 32 码的同路线生成比较。用于生成的风格码从 TRAIN 频率独立分配给给定路线，避免读取 VAL 真实轨迹提取的码来构造提示。两臂使用同一位置的单 token、相同目标序列、训练预算和生成随机种子。由生成输出计算重复样本之间的速度、停留、时长和加速度差异，并同步报告有效生成覆盖率和 GPS 质量。终点探针的否定结果继续保留。

[成都 Notion 运行](https://app.notion.com/p/41fc24a261be81babd24ebc5a4b49389) · [Porto Notion 运行](https://app.notion.com/p/41fc24a261be8183b716ce4675992c17)
