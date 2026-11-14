## 独立消费已通过

2026-11-14 18:04 +08 完成，303.689630秒。TRAIN51653/VAL2605完整canonical ID、原GPS指纹/点数/路由/时间支持、codes/text语法、逐层统计和SHA核验通过；实际uv1632539/python1632542退出，既有CPU队列exit0同源receipt通过。terminal SHA `699760364859df8c38fd477de4f50db1111d876eddd0348425b95c0d6fc1076e`，receipt SHA `14d927751ef7154e44cea5bbd762319cf283ddd9c0b324ca7058ff9a8f681ecf`。

这是实际10%编码的数据终态，不是encoder/RQ独立数值重放、重构或LLM质量结果，无resume证明。原队列随后自动启动given_route任务语料；未手动派发。

2026-11-14 18:05 +08 已自动启动 [10% given_route任务语料](https://app.notion.com/p/418c24a261be81f29b98eccca52cd022)：Git4b0ae68，uv1636921/python1636924，实际argv/cwd/ppid/start_ticks与running run.json通过。固定TRAIN51653/VAL2605；只读旧公共desc、不读旧answer，答案来自自己的10%编码，原Qwen tokenizer构建文本/token，未加载1.7B权重或进行SFT。

原CPU队列4launch/3receipt，新下游仍0launch。更新后的看板18组+34运行=52唯一ID：27工程/数据完成、4工程失败、1政策取消、2运行（Porto训练、Ch任务语料）。无生产SFT/VAL/LLM/GPS质量结论，TEST封存。

## 编码完成证据

## 10% native编码完成，独立消费已启动

2026-11-14 17:59 +08 完成，CPU耗时2329.352秒（38.823分钟），GPU小时0。TRAIN51653/VAL2605全部编码，失败/缺匹配0；TRAIN26片（尾453）、VAL2片（尾557）。TRAIN原点2,971,708、RQ tuple1,030,270；VAL原点148,462、RQ tuple51,674。逐层使用码数TRAIN29/58/127/256、VAL22/53/121/255；完整perplexity/max share见事件JSON，只是编码分布诊断，不是质量或防坍缩结论。

编码uv1599462/python1599465已退出；28分片SHA、245来源SHA、34源码SHA及child exit0完成凭据另实核通过。run SHA `87a6cced8075145c08bf07e53ecadc74df66986359d74dbf74eeaacbdba3bbec`；receipt SHA `5f94e047e4ab4274ad38759f5caff26d4086b01185a60b8e8fd3585eb65d49ad`。既有CPU队列已自动启动 [同人口编码独立终态](https://app.notion.com/p/418c24a261be818680c8e280e2cede04)，生产Git4b0ae68，uv1632539/python1632542，当前running，尚未passed。无手动重复派发或自动重试。

这是真实自己100epoch10%模型的native编码，full_native不表示全数据；未执行SFT/LLM生成/GPS解码或质量评估。源模型/训练native-cache历史未单独pin、没有encoder/RQ数值重放或full resume等局限保留。完整方法及12项差异沿原页和 `docs/stage2_pilot10_encoding_protocol.md`；本次证据 `reports/stage234_pilot10_encoding_transition_20261114_1800.json/md`。

### 可复现方法与限制

固定Chengdu seed42整trip10%：TRAIN51653、VAL2605，共54258行；先选ID再构建native视图，每条GPS点保留，原TRAIN/VAL用户隔离，TEST封存。这里只做数据消费核验，不重新训练、不执行GPS解码或LLM推理。

来源是自己的E3-c 100epoch/2600update模型和passed CPU模型终态；编码CPU1线程、FP32、batch1、eval冻结，不加载旧全量RQ。MBR归一化GPS输入[1,N,2]，有效长度/逐点块ID；Stage2BlockRQVAE按road occurrence因果上下文与块汇聚，每个非空road一个4整数RQ tuple，4码本32/64/128/256、各64维。空road保留empty；duration使用incoming interval秒数，固定expm1(linspace(0,log1p(3600),17))分16桶。统计/归一化只来自选中TRAIN，未拟合VAL。当前native-cache及布局文件SHA固定，但原训练历史cache未单独pin的局限保留。

独立消费先再次认证自己的模型/人口/producer Git/source SHA，随后遍历TRAIN/VAL全部28个2048+尾JSONL分片（TRAIN尾453，VAL尾557），逐行对原GPS/time/route/occurrence重建指纹和support，核对canonical ID顺序、点数/路由/块点数与秒数、codes/text语法、失败状态及逐层直方图。重算counts/perplexity/max share，完成后复查来源SHA。任何缺行、重复、错SHA/来源或支持不一致失败并保留产物；无自动重试。它不是独立encoder/RQ数值重放，也不是checkpoint恢复证明。

| 方法组成 | 编码producer | 此独立consumer | 差异 |
|---|---|---|---|
| 样本物理单元 | 固定10%整trip | 同一54258ID | 无 |
| 视图构造与覆盖 | 原native完整GPS | 从选中原行重新构建 | 无新视图 |
| 输入特征与单位 | MBR经纬度，time秒 | 原GPS/time/route指纹 | 不新增特征 |
| encoder/downsampling | E3-c块因果encoder | 认证加载，不重跑encoder | 核验职责变化 |
| token支持 | 每非空road occurrence | 重算点/秒support | 无 |
| quantizer/codebook | RQ4层32/64/128/256×64 | codes语法与全部直方图 | 不重放RQ数值 |
| decoder与时间锚点 | 未解码 | 未解码 | 不适用 |
| 初始化与冻结 | 自己10%模型FP32冻结 | 同模型认证，无更新 | 无 |
| reconstruction/VQ loss | 编码无训练loss | 无loss | 不适用 |
| 新增loss与权重 | 无 | 无 | 不适用 |
| 训练数据与超参数 | CPU1 FP32 batch1编码 | CPU1遍历2048+尾 | 消费工序 |
| 评估对齐与指标 | ID/失败/support/码本账目 | 独立逐行复核 | 只工程/数据验证 |

原方案 [Notion来源](https://app.notion.com/p/416c24a261be813ca2b2d65a55087051)；执行记录 [Notion来源](https://app.notion.com/p/416c24a261be81eb8db1d3ff0bfde406)。完整来源方法 `docs/stage2_pilot10_encoding_protocol.md`；本次事件证据 `reports/stage234_pilot10_encoding_transition_20261114_1800.json/md`。相同epoch/cap不等于实际token预算匹配；无SFT/VAL生成质量或正式假设结论。

## 任务语料方法

### 可复现方法

固定同城seed42整trip10% TRAIN51653/VAL2605，canonical traj_id升序，原用户隔离，TEST封存。每trip完整GPS保持不变；使用自己100epoch/2600update E3-c模型和已完成native编码/独立消费。再次认证所有来源Git/SHA、自己的模型及编码全部两split。

given_route仅从旧父corpus读取traj_id/desc两列，核查父ID唯一并只保留固定所选ID；不读取旧answer/token数组或TEST文件。公开描述包括road序列、静态路名/长度、原给定起始时间和时长、城市名义cadence；此任务是给定route/time条件的生成，不是无条件预测。描述road必须等于自己的native编码route；只将最终请求替换为“Generate the trajectory tokens for this trip using the trained representation.”，答案来自自己10% E3-c编码input_text。

使用原Qwen3-1.7B tokenizer（默认base `/workspace/guozuyu/htp_models/Qwen3-1.7B`）和共享有序新增词表，验证相邻特殊符号原子性。共享system/user/assistant/think模板；单独分词prefix和answer+im_end并核对拼接等于全文分词，未来prefix mask=-100、仅answer+EOS监督。长度不截断、失败不丢弃，超原context上限失败。CPU1线程、1024行parquet分片+全部尾片（TRAIN尾453、VAL尾557），保存ID/prompt/answer/input_ids/prefix_tokens/target_tokens/match_status、统计、全部SHA和tokenizer。没有Qwen权重加载/forward或训练，没有GPS解码。父描述列可能物理读取多于10%行，但仅固定ID进入输出。

| 方法组成 | 已认证native编码 | given_route语料 | 差异 |
|---|---|---|---|
| 样本物理单元 | 固定10%整trip | 同54258ID | 无 |
| 视图构造与覆盖 | native完整原点 | 不重新构造视图 | 无 |
| 输入特征与单位 | MBR GPS与秒support | 公共route/time描述+本模型codes文本 | 任务表示 |
| encoder/downsampling | E3-c块因果encoder | 本工序不执行encoder | 消费编码 |
| token支持 | 每非空road occurrence | 4层tuple+duration/empty原样 | 无 |
| quantizer/codebook | RQ32/64/128/256×64 | 相同10%模型来源 | 不训练 |
| decoder与时间锚点 | 未解码 | 未解码 | 不适用 |
| 初始化与冻结模块 | 自己100epoch模型冻结 | 认证来源，加载原Qwen tokenizer非权重 | 无warmstart |
| reconstruction/VQ loss | 不计算 | 不计算 | 不适用 |
| 新增loss与权重 | 无 | 无；仅记录未来监督边界 | 不适用 |
| 训练数据与超参数 | CPU1 FP32 batch1编码 | CPU1 1024+尾文本构建，无训练 | 工序变化 |
| 评估对齐与指标 | 输入/语法/统计核验 | 全ID、token边界/长度/SHA；另需独立终态 | 无质量结论 |

上游native-cache历史未单独pin等局限保留；不重跑RQ/FMM，不提供恢复证明。相同人口/epochs/cap不等于实际token预算相同。完成后仍需现有CPU队列独立重建全部文本/分词/ID/统计终态，再预检；SFT/VAL仅由独立下游队列接管，不能提前训练或使用旧全量权重。完整方法 `docs/stage2_pilot10_task_corpus_protocol.md`；事件证据 `reports/stage234_pilot10_encoding_transition_20261114_1800.json/md`。

## 分布统计与完整命令

```json
{
  "train": {
    "samples": 51653,
    "encoded": 51653,
    "missing_match_input": 0,
    "selected_points": 2971708,
    "rq_tuples": 1030270,
    "status_counts": {
      "encoded": 51653
    },
    "codebook_statistics": [
      {
        "tuples": 1030270,
        "used_codes": 29,
        "vocabulary_size": 32,
        "perplexity": 7.670930983491132,
        "maximum_code_share": 0.25171945218243763
      },
      {
        "tuples": 1030270,
        "used_codes": 58,
        "vocabulary_size": 64,
        "perplexity": 28.052780625023985,
        "maximum_code_share": 0.08416046279130714
      },
      {
        "tuples": 1030270,
        "used_codes": 127,
        "vocabulary_size": 128,
        "perplexity": 86.36353726962078,
        "maximum_code_share": 0.022780436196336882
      },
      {
        "tuples": 1030270,
        "used_codes": 256,
        "vocabulary_size": 256,
        "perplexity": 209.6261572833022,
        "maximum_code_share": 0.014513671173575859
      }
    ]
  },
  "validation": {
    "samples": 2605,
    "encoded": 2605,
    "missing_match_input": 0,
    "selected_points": 148462,
    "rq_tuples": 51674,
    "status_counts": {
      "encoded": 2605
    },
    "codebook_statistics": [
      {
        "tuples": 51674,
        "used_codes": 22,
        "vocabulary_size": 32,
        "perplexity": 7.724000503815891,
        "maximum_code_share": 0.2535704609668305
      },
      {
        "tuples": 51674,
        "used_codes": 53,
        "vocabulary_size": 64,
        "perplexity": 27.9407886318632,
        "maximum_code_share": 0.08278824940976119
      },
      {
        "tuples": 51674,
        "used_codes": 121,
        "vocabulary_size": 128,
        "perplexity": 86.34248615728308,
        "maximum_code_share": 0.02283546851414638
      },
      {
        "tuples": 51674,
        "used_codes": 255,
        "vocabulary_size": 256,
        "perplexity": 209.47456340167687,
        "maximum_code_share": 0.013836745752215815
      }
    ]
  }
}
```

### 编码

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1
```

### 独立消费

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

### 任务语料

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1
```

本轮未修改源码，未新增组件测试或人工派发。首次报告准备时终态由running转passed，写入前状态断言停止；随后按新事实更新，未产生生产失败/重试。编码分布是诊断，不是重构/LLM/GPS质量或正式科学结论。


## 18:14+08 追加：任务语料完成、独立任务终态接管

## 实际启动与来源
<date start="2026-11-14" start-time="18:14" time-zone="Asia/Shanghai" />
既有CPU恢复队列attempt2自动启动，uv1644248/python1644251，父1578424/1644248，cwd `/workspace/guozuyu/HTP-full-reproduction-20261113`，真实argv与running终态JSON已核验。Git `e132b232898b20323ff41289bf8d25e66ad31991`；CPU1/空CUDA，共享CPU槽，无新人工派发。
自己的Chengdu E3-c 100epoch/2600updates的10%模型、passed模型终态、native编码及passed独立编码消费，来源语料producer `4b0ae68062bdad56bc26ffd7017a91a19f93fe57`，语料run SHA `63ff564210dceed2e708ab3887cc05f18bf60ddbf30a134c1f85bf71f3b62d83`。语料498.638344秒完成，TRAIN51653/VAL2605，51/3片，尾453/557，54片SHA另实核。工程核验不是额外模型实验，不改数据分母。

## 精确方法与12项差异

| 项目 | 本次具体方法 | 相对旧全量来源 |
|---|---|---|
| 样本单元 | seed42固定10%整trip，TRAIN51653/VAL2605；同城固定ID | 数量与模型来源变化 |
| 视图与对齐 | 先选trip，full_native全点；canonical traj_id；1024+尾全保留 | native语义不变；无TEST |
| 输入与单位 | 自己10%codes+旧公开desc；道路名/长度、起始时间/时长秒和城市cadence | 不读旧answer/token数组，不拟合全TRAIN统计 |
| encoder/downsampling | 本核验不执行；消费E3-c每road occurrence自己的100epoch模型编码 | 仅认证，不独立RQ数值重放 |
| token支持 | 每road occurrence四层tuple，empty保留，incoming interval固定log dur0..15 | 支持语义不变 |
| quantizer/codebooks | 32/64/128/256×64，自己10%FP32冻结来源 | 参数来源改为10% |
| decoder与GPS锚点 | 本核验不执行decoder/GPS重建 | 不适用，无坐标质量 |
| 初始化/冻结 | 从原Qwen3-1.7B base重建tokenizer语义，比较完整vocab/special/backend；无LLM权重训练 | 不加载旧全量训练权重 |
| 重建/VQ loss | 本工序无loss/optimizer/update | 不适用 |
| 新增loss/权重 | 无 | 不适用 |
| 数据/超参数/边界 | CPU1，seed42，重新逐行构造公共条件prompt和自身answer；prefix全mask，answer+EOS监督，无截断 | 仅固定TRAIN/VAL；不是token预算匹配 |
| 核验与指标 | 独立逐行重建text/token/边界/ID/长度统计/完整来源与产物SHA；失败不丢分母 | 通过前不可用于SFT；不是RQ/FMM/logits数值重放 |

## 命令与配置

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

显式base默认 `/workspace/guozuyu/htp_models/Qwen3-1.7B`；source context capacity40960/vocabulary191693。TRAIN最大prefix503/target712/context1171，VAL452/750/1144，均保留；统计为语料工程账目，不是训练或质量结论。

## 状态、标准与局限

当前运行中，尚无passed终态。须全部54258行完整重建一致、所有SHA/Git合同通过、child exit0与真实argv退出，队列receipt有效后才放行CPU预检。任一失败保留输出并停派发，无自动重试/resume。
原native-cache历史未单独pin局限保留；模型前99checkpoint仅SHA/metadata及CUDA RNG格式，不证明训练数值重放。给定route/time是条件生成语料；无生产SFT、VAL raw、LLM/GPS质量或阶段二赢家。方法源码协议 `docs/stage2_pilot10_task_corpus_protocol.md`；18组全部10%政策继续有效。


看板已分页核验18组+35运行=53唯一ID，28完成/4失败/1政策取消/2运行，has_more=false。固定10%语料完成是工程数据证据，不是生产SFT或LLM质量。此追加未修改源码或人工派发，CPU70与downstream89源码/配置pin一致。
