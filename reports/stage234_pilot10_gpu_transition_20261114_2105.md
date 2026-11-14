# 10% GPU实际启动与工程失败交接

## 2026-11-14 21:05+08｜四项10% tokenizer启动与GPU工程失败

原tokenizer队列自动启动Ch/Po E3-b（GPU4/5）及Ch/Po E3-a（GPU7/6），全为新独立seed42/固定10% TRAIN；启动前与CUDA前均1MiB/0%。现在六项均派发，tokenizer控制器以all_jobs_dispatched_or_existing结束并真实退出，五个worker继续训练，uv父进程转为1属正常脱离已完成控制器。CPU恢复队列仍11launch/11成功receipt，70pin一致，等待后续模型100epoch。

Ch E3-c given_route首个1.7B工程于20:48:43启动、20:55:09失败（385.881823秒，GPU214.068949秒）。64最长context+64最长target重叠49，唯一79trip；两条更新loss20.72082698/20.66938055、监督36873/37337，第三次回放已执行后adapter/token参数一致性检查失败，具体张量和误差未保存，根因未定。dense/answer-only eval损失同为20.40130234通过；不能记0更新，不能宣称通过或两轮训练完成。run SHA8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8；step1 state SHA90af626d1b4337377a6c73d3bdfa025cb00f1bf0d30f0f3c3b5b7518cdd0c2dc。

原downstream attempt1在20:55:44记录worker_exit_1，stopped_requires_review，uv1624317/python1624321及worker1897631/1897641均已退出，1launch/0成功receipt。保留全部失败输出，禁止恢复原队列/自动重试attempt1；两轮SFT/VAL被关闭。14/70/89源码pin均一致。工程真实GPU forward/优化已发生，但生产两轮SFT、VAL raw、LLM/GPS质量仍0，TEST封存。

21:02完整snapshot Po E3-c82/100epoch2145updates，epoch82 SHA0103e44ce32cb08c3b881e85479e3aeee6b6f471d6da537046bf915716fd6989通过（仅SHA无tensor重载/resume）。21:05四新训练分别Chb6epoch180步/Pob6epoch175步/Cha8epoch215步/Poa4epoch125步，GPU0/4/5/7/6忙，0/8idle。完整实际命令、Git93dc055、来源/配置/SHA/进程与12项方法表见各运行卡和reports/stage234_pilot10_gpu_transition_20261114_2105.json/md。

- <mention url="https://app.notion.com/p/418c24a261be81e68298f87f0c1e59f1">Chengdu E3-b｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be8123bb87d37c6534baf9">Porto E3-b｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be81d6adb5de28b569c746">Chengdu E3-a｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be81a0a982c23787718253">Porto E3-a｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be81b8b666ebccf3f3ccff">Chengdu E3-c｜10% given_route SFT工程失败 seed42 attempt1</mention>

下一步优先只读定位checkpoint回放失配；需要修复时用独立模块，先提交并验证，明确审阅新attempt后才运行，禁止修改已pin源码/放宽门槛冒充通过。维持CPU队列和五个训练worker；E5自有SFT/VAL与兼容调度、阶段三四其余10%适配继续待办，未新增E5队列或重复工序。


## Chengdu E3-b｜10% tokenizer seed42 attempt1

## 实际启动与当前终态

原tokenizer队列自动启动GPU4，两次idle均1MiB/0%。6/100epoch、180更新（读取时间2026-11-14T13:04:59.007194+00:00）。自己的固定10% TRAIN独立seed42训练，无warmstart。

固定seed42，在原冻结TRAIN/VAL内部按共享manifest抽floor(N/10)整trip，保持原用户隔离。Ch TRAIN51653/VAL2605；Po TRAIN51377/VAL2422。仅缩trip数量，不缩原点；统计仅选中TRAIN。TEST封存，无自动全量、resume、多seed。

生产Git `93dc0558e0557ca025893e7861c851a125052a0b`；远端权威 `/workspace/guozuyu/HTP-full-reproduction-20261113`。原实现和现有pin未修改。小样本探索；非正式质量/假设结论。

## 可重放方法与12项差异

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key_block≤query_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、[32,64,128,256]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean_points(progress_delta误差²)+mean_points_dims(zscore(dxdy)误差²)+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |

## 实际命令、配置与产物

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city chengdu --variant E3-b --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --gpu 4 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1
```

配置解析保留在 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1/run.json`，Git保存源码及uv.lock；JSON报告 `reports/stage234_pilot10_gpu_transition_20261114_2105.json` 记录完整launch（包括shell门闩/environment）、模型配置/归一化/来源SHA、真实proc及checkpoint证据。原始GPS、权重、token及parquet仅留远端。

```json
{
  "launch_utc": "2026-11-14T12:47:57.923148+00:00",
  "worker_started_utc": "2026-11-14T12:48:01.391019+00:00",
  "run_sha256_at_snapshot": "0ac37cf801bbbdf5ca450c532a36f901b1c66d53084bf754cad8e1d2cdc2d965",
  "launch_sha256": "1fd37ff6ef17d06cf18df09d11d00c15e648a87bd30446ca3be2293c0fc17375",
  "source_count": 16,
  "source_sha_all_equal": true,
  "actual_processes": [
    {
      "pid": 1896566,
      "argv": [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "4",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1,
      "start_ticks": 1124916953
    },
    {
      "pid": 1896569,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "4",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1896566,
      "start_ticks": 1124916955
    },
    {
      "pid": 1897322,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "4",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1896569,
      "start_ticks": 1124920005
    },
    {
      "pid": 1897323,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "4",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1896569,
      "start_ticks": 1124920014
    }
  ],
  "initial_idle": [
    1,
    0
  ],
  "launch_idle_recheck": [
    1,
    0
  ],
  "checkpoint_check_at_earlier_monitor": {
    "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1/checkpoints/epoch_005",
    "actual_sha256": "87380bff0d9675a23faecfe7c073ba88bbaff1fd963ed920d24bda16e09278d4",
    "expected_sha256": "87380bff0d9675a23faecfe7c073ba88bbaff1fd963ed920d24bda16e09278d4",
    "passed": true,
    "tensor_reload": false
  }
}
```

## 局限与下一步

最新checkpoint仅SHA核验，未tensor重载/数值训练重放；native-cache训练历史未单独pin的既有限制保留。等待自有100epoch完成及原CPU队列认证；两轮SFT/VAL下游因另一工程失败已停，不能人工绕过。 无实际token/compute公平gate、阶段二赢家、VAL raw或GPS质量；TEST封存。

## Porto E3-b｜10% tokenizer seed42 attempt1

## 实际启动与当前终态

原tokenizer队列自动启动GPU5，两次idle均1MiB/0%。6/100epoch、175更新（读取时间2026-11-14T13:04:59.007194+00:00）。自己的固定10% TRAIN独立seed42训练，无warmstart。

固定seed42，在原冻结TRAIN/VAL内部按共享manifest抽floor(N/10)整trip，保持原用户隔离。Ch TRAIN51653/VAL2605；Po TRAIN51377/VAL2422。仅缩trip数量，不缩原点；统计仅选中TRAIN。TEST封存，无自动全量、resume、多seed。

生产Git `93dc0558e0557ca025893e7861c851a125052a0b`；远端权威 `/workspace/guozuyu/HTP-full-reproduction-20261113`。原实现和现有pin未修改。小样本探索；非正式质量/假设结论。

## 可重放方法与12项差异

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key_block≤query_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、[32,64,128,256]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean_points(progress_delta误差²)+mean_points_dims(zscore(dxdy)误差²)+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |

## 实际命令、配置与产物

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city porto --variant E3-b --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --gpu 5 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1
```

配置解析保留在 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1/run.json`，Git保存源码及uv.lock；JSON报告 `reports/stage234_pilot10_gpu_transition_20261114_2105.json` 记录完整launch（包括shell门闩/environment）、模型配置/归一化/来源SHA、真实proc及checkpoint证据。原始GPS、权重、token及parquet仅留远端。

```json
{
  "launch_utc": "2026-11-14T12:48:28.551169+00:00",
  "worker_started_utc": "2026-11-14T12:48:31.950738+00:00",
  "run_sha256_at_snapshot": "64a365b925a500515547f18f568a3625da713a86914b5e89faa592e05cce36ea",
  "launch_sha256": "2e2942e1c5ab5ac03efdb40eb109b97eebdbc764390a4e51a66cb0312646d980",
  "source_count": 16,
  "source_sha_all_equal": true,
  "actual_processes": [
    {
      "pid": 1897329,
      "argv": [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "5",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1,
      "start_ticks": 1124920015
    },
    {
      "pid": 1897332,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "5",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1897329,
      "start_ticks": 1124920017
    },
    {
      "pid": 1897856,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "5",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1897332,
      "start_ticks": 1124922740
    },
    {
      "pid": 1897857,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-b",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "5",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1897332,
      "start_ticks": 1124922748
    }
  ],
  "initial_idle": [
    1,
    0
  ],
  "launch_idle_recheck": [
    1,
    0
  ],
  "checkpoint_check_at_earlier_monitor": {
    "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1/checkpoints/epoch_005",
    "actual_sha256": "a4ad749e7f2eb815f8a701afcb6ac68b1349e179fc985c0953c3e44fa5bd5c93",
    "expected_sha256": "a4ad749e7f2eb815f8a701afcb6ac68b1349e179fc985c0953c3e44fa5bd5c93",
    "passed": true,
    "tensor_reload": false
  }
}
```

## 局限与下一步

最新checkpoint仅SHA核验，未tensor重载/数值训练重放；native-cache训练历史未单独pin的既有限制保留。等待自有100epoch完成及原CPU队列认证；两轮SFT/VAL下游因另一工程失败已停，不能人工绕过。 无实际token/compute公平gate、阶段二赢家、VAL raw或GPS质量；TEST封存。

## Chengdu E3-a｜10% tokenizer seed42 attempt1

## 实际启动与当前终态

原tokenizer队列自动启动GPU7，两次idle均1MiB/0%。8/100epoch、215更新（读取时间2026-11-14T13:04:59.007194+00:00）。自己的固定10% TRAIN独立seed42训练，无warmstart。

固定seed42，在原冻结TRAIN/VAL内部按共享manifest抽floor(N/10)整trip，保持原用户隔离。Ch TRAIN51653/VAL2605；Po TRAIN51377/VAL2422。仅缩trip数量，不缩原点；统计仅选中TRAIN。TEST封存，无自动全量、resume、多seed。

生产Git `93dc0558e0557ca025893e7861c851a125052a0b`；远端权威 `/workspace/guozuyu/HTP-full-reproduction-20261113`。原实现和现有pin未修改。小样本探索；非正式质量/假设结论。

## 可重放方法与12项差异

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key_block≤query_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、[32,64,128,256]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean_points(progress_delta误差²)+mean_points_dims(zscore(dxdy)误差²)+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |

## 实际命令、配置与产物

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city chengdu --variant E3-a --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --gpu 7 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1
```

配置解析保留在 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1/run.json`，Git保存源码及uv.lock；JSON报告 `reports/stage234_pilot10_gpu_transition_20261114_2105.json` 记录完整launch（包括shell门闩/environment）、模型配置/归一化/来源SHA、真实proc及checkpoint证据。原始GPS、权重、token及parquet仅留远端。

```json
{
  "launch_utc": "2026-11-14T12:48:59.031278+00:00",
  "worker_started_utc": "2026-11-14T12:49:02.418695+00:00",
  "run_sha256_at_snapshot": "2312c02aa04dea9ae9df8849c30e67cea31b08f23cc1a0d732235cfa662fdbab",
  "launch_sha256": "ac28ca42163c610fb5447ae2139f9b9d62bf08f23c3f12decd1d233bbdb27f2b",
  "source_count": 16,
  "source_sha_all_equal": true,
  "actual_processes": [
    {
      "pid": 1897894,
      "argv": [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "7",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1,
      "start_ticks": 1124923063
    },
    {
      "pid": 1897897,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "7",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "R",
      "ppid": 1897894,
      "start_ticks": 1124923066
    },
    {
      "pid": 1898343,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "7",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1897897,
      "start_ticks": 1124926037
    },
    {
      "pid": 1898344,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "chengdu",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
        "--gpu",
        "7",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1897897,
      "start_ticks": 1124926042
    }
  ],
  "initial_idle": [
    1,
    0
  ],
  "launch_idle_recheck": [
    1,
    0
  ],
  "checkpoint_check_at_earlier_monitor": {
    "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1/checkpoints/epoch_006",
    "actual_sha256": "f58ae117e6baa9ccec7b7a7b652d74e043211c20def994fcf9c2e804e9ddfbeb",
    "expected_sha256": "f58ae117e6baa9ccec7b7a7b652d74e043211c20def994fcf9c2e804e9ddfbeb",
    "passed": true,
    "tensor_reload": false
  }
}
```

## 局限与下一步

最新checkpoint仅SHA核验，未tensor重载/数值训练重放；native-cache训练历史未单独pin的既有限制保留。等待自有100epoch完成及原CPU队列认证；两轮SFT/VAL下游因另一工程失败已停，不能人工绕过。 无实际token/compute公平gate、阶段二赢家、VAL raw或GPS质量；TEST封存。

## Porto E3-a｜10% tokenizer seed42 attempt1

## 实际启动与当前终态

原tokenizer队列自动启动GPU6，两次idle均1MiB/0%。4/100epoch、125更新（读取时间2026-11-14T13:04:59.007194+00:00）。自己的固定10% TRAIN独立seed42训练，无warmstart。

固定seed42，在原冻结TRAIN/VAL内部按共享manifest抽floor(N/10)整trip，保持原用户隔离。Ch TRAIN51653/VAL2605；Po TRAIN51377/VAL2422。仅缩trip数量，不缩原点；统计仅选中TRAIN。TEST封存，无自动全量、resume、多seed。

生产Git `93dc0558e0557ca025893e7861c851a125052a0b`；远端权威 `/workspace/guozuyu/HTP-full-reproduction-20261113`。原实现和现有pin未修改。小样本探索；非正式质量/假设结论。

## 可重放方法与12项差异

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key_block≤query_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、[32,64,128,256]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean_points(progress_delta误差²)+mean_points_dims(zscore(dxdy)误差²)+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |

## 实际命令、配置与产物

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city porto --variant E3-a --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --gpu 6 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1
```

配置解析保留在 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1/run.json`，Git保存源码及uv.lock；JSON报告 `reports/stage234_pilot10_gpu_transition_20261114_2105.json` 记录完整launch（包括shell门闩/environment）、模型配置/归一化/来源SHA、真实proc及checkpoint证据。原始GPS、权重、token及parquet仅留远端。

```json
{
  "launch_utc": "2026-11-14T12:55:32.297202+00:00",
  "worker_started_utc": "2026-11-14T12:55:35.680644+00:00",
  "run_sha256_at_snapshot": "8d22740b3fb684f5ad1d359afb52478ccc5a1c6d1965356b16d098015ccc4897",
  "launch_sha256": "105822857365b8b10cc6ed26adbf2e75dd3a34e4ce1157d65ca656b1a9392cf4",
  "source_count": 16,
  "source_sha_all_equal": true,
  "actual_processes": [
    {
      "pid": 1903191,
      "argv": [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "6",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1,
      "start_ticks": 1124962390
    },
    {
      "pid": 1903194,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "6",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "R",
      "ppid": 1903191,
      "start_ticks": 1124962392
    },
    {
      "pid": 1903557,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "6",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1903194,
      "start_ticks": 1124965057
    },
    {
      "pid": 1903561,
      "argv": [
        "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
        "-m",
        "htp_reproduction.stage2_pilot10_train",
        "--city",
        "porto",
        "--variant",
        "E3-a",
        "--manifest",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
        "--gpu",
        "6",
        "--output",
        "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1"
      ],
      "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
      "state": "S",
      "ppid": 1903194,
      "start_ticks": 1124965065
    }
  ],
  "initial_idle": [
    1,
    0
  ],
  "launch_idle_recheck": [
    1,
    0
  ],
  "checkpoint_check_at_earlier_monitor": {
    "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1/checkpoints/epoch_003",
    "actual_sha256": "e58aab44046150dfa1a9c6781e54a776f606c77ac1e9347205cf81c28d445a5f",
    "expected_sha256": "e58aab44046150dfa1a9c6781e54a776f606c77ac1e9347205cf81c28d445a5f",
    "passed": true,
    "tensor_reload": false
  }
}
```

## 局限与下一步

最新checkpoint仅SHA核验，未tensor重载/数值训练重放；native-cache训练历史未单独pin的既有限制保留。等待自有100epoch完成及原CPU队列认证；两轮SFT/VAL下游因另一工程失败已停，不能人工绕过。 无实际token/compute公平gate、阶段二赢家、VAL raw或GPS质量；TEST封存。

## Chengdu E3-c｜10% given_route SFT工程失败 seed42 attempt1

## 实际启动与当前终态

20:48:43启动，20:55:09失败；385.881823秒，GPU214.068949秒。两条实际更新日志，第三次回放执行后adapter/token参数检查失败。下游控制器worker_exit_1自行停止并真实退出，无成功receipt，不自动重试。

固定seed42，在原冻结TRAIN/VAL内部按共享manifest抽floor(N/10)整trip，保持原用户隔离。Ch TRAIN51653/VAL2605；Po TRAIN51377/VAL2422。仅缩trip数量，不缩原点；统计仅选中TRAIN。TEST封存，无自动全量、resume、多seed。

生产Git `93dc0558e0557ca025893e7861c851a125052a0b`；远端权威 `/workspace/guozuyu/HTP-full-reproduction-20261113`。原实现和现有pin未修改。小样本探索；非正式质量/假设结论。

## 可重放方法与12项差异

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | Ch固定10% TRAIN51653中的64最长context+64最长target；稳定canonical index破同长；重叠49，唯一79trip。是工程压力组，不是另一个10%人口 |
| 视图/对齐 | 自己的100epoch10% E3-c模型、native编码、given_route语料及逐行终态+CPU预检6receipt；公开desc作prompt，不读旧answer；完整answer+EOS，不截断 |
| 特征/单位 | 原Qwen tokenizer，公开路线条件+本模型离散motion tokens；loss仅answer/EOS，prompt labels=-100但其hidden states梯度保留 |
| Encoder/backbone | 固定本地Qwen3-1.7B BF16 SDPA、tied embedding、nonreentrant gradient checkpoint；自身RQ冻结仅来源认证 |
| Token支持 | 自己的E3-c完整road occurrence RQ tuple+duration语法；原点/time不缩；工程两组并非整人口训练 |
| Quantizer | 上游自有10% RQ4×[32,64,128,256]，SFT不训练量化器 |
| Decoder/GPS | LM预测token；本次无VAL生成/GPS解码，无oracle替代LLM质量 |
| 初始化/冻结 | freshseed42本地1.7B、added token mean resize；LoRA r16 alpha32 dropout.05在q/k/v/o/gate/up/down，FP32 LoRA及新增token行训练，其他base冻结；未来完整两轮须重新freshseed42 |
| Loss | 整逻辑update的answer+EOS CE总和/真实监督token总数；非逐micro均值；无RQ重构loss |
| 新增loss/工程差异 | 无新loss；dense与answer-only eval损失首2样本比对；两逻辑更新后重建模型恢复step1并回放step2，不改变正式训练协议 |
| 超参数/账目 | micro2/有效64；AdamW5e-4 wd1e-4 betas.9/.999 eps1e-8 clip1、5%warmup linear；总1616仅未来两轮调度预算。工程两update监督36873/37337、lr0/6.1728395e-6，第三次是回放 |
| 评价/接受标准 | dense/sparse rtol/atol2e-4已过；adapter/token回放rtol2e-4 atol2e-6失败，loss回放检查尚未到达。无passed工程不得启动两轮SFT。未定位具体失配tensor/最大误差；不放宽阈值冒充通过，无已验证resume |

## 实际命令、配置与产物

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-c --task given_route --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1 --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1 --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --mode engineering --gpu 6 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1
```

配置解析保留在 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1/run.json`，Git保存源码及uv.lock；JSON报告 `reports/stage234_pilot10_gpu_transition_20261114_2105.json` 记录完整launch（包括shell门闩/environment）、模型配置/归一化/来源SHA、真实proc及checkpoint证据。原始GPS、权重、token及parquet仅留远端。

```json
{
  "launch_utc": "2026-11-14T12:48:38.019919+00:00",
  "worker_started_utc": "2026-11-14T12:48:43.393180+00:00",
  "run_sha256_at_snapshot": "8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8",
  "launch_sha256": "95f78dba6a9b1bca387aa26ff3f9d973da351a1c1414b410fe0a5f0cc82b1a13",
  "source_count": 48,
  "source_sha_all_equal": true,
  "actual_processes": [],
  "initial_idle": [
    1,
    0
  ],
  "launch_idle_recheck": [
    1,
    0
  ],
  "all_output_sha256": {
    "artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1/run.json": "8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8",
    "artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1/checkpoints/update_000001/checkpoint.json": "6103bc57256eaffeb05f33450510be8fa649da3fa2786a792062d9137a7b84d4",
    "artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1/checkpoints/update_000001/state.pt": "90af626d1b4337377a6c73d3bdfa025cb00f1bf0d30f0f3c3b5b7518cdd0c2dc"
  },
  "worker_log_sha256": "2647b4ce6d9f669523f056a7e4fffa816f1a8cf8d270590b93304ad7d6cb42c1",
  "physical_update_evidence": "run.steps contains two completed train_update calls; traceback at post-replay comparison means the third train_update returned. Success-only counters absent; no successful replay or final adapter.",
  "steps": [
    {
      "loss": 20.720826983451843,
      "supervised_tokens": 36873,
      "samples": 64,
      "microbatches": 32,
      "learning_rate": 0.0,
      "gradient_norm": 57.48448181152344
    },
    {
      "loss": 20.66938054561615,
      "supervised_tokens": 37337,
      "samples": 64,
      "microbatches": 32,
      "learning_rate": 6.172839506172839e-06,
      "gradient_norm": 57.619319915771484
    }
  ],
  "real_gpu_loss_equivalence": {
    "dense": 20.401302337646484,
    "answer_only": 20.401302337646484,
    "absolute_difference": 0.0,
    "tolerance": {
      "rtol": 0.0002,
      "atol": 0.0002
    },
    "evaluation_mode": true,
    "all_gradient_equivalence": "Tiny CPU Qwen tests only; not claimed for full1.7B GPU here"
  },
  "finished_utc": "2026-11-14T12:55:09.271392+00:00",
  "error": "Traceback (most recent call last):\n  File \"/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/stage2_pilot10_sft_run.py\", line 280, in main\n    with claim_gpus([args.gpu]):execute(args,record)\n                                ^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/stage2_pilot10_sft_run.py\", line 223, in execute\n    raise ValueError('pilot10 GPU checkpoint replay changed adapter/token parameters')\nValueError: pilot10 GPU checkpoint replay changed adapter/token parameters\n"
}
```

## 局限与下一步

保留step1 state.pt、run/launch/log和停止队列state原样；第三次replay指标及失配tensor未写入，根因未定，不能宣称只是容差或随机噪声。后续只读诊断模型/optimizer/scheduler/RNG和新增token初始化；若需修复，新增独立模块、先提交并测试，审阅明确新attempt后才可运行。禁止恢复原队列或重试attempt1。 无实际token/compute公平gate、阶段二赢家、VAL raw或GPS质量；TEST封存。
