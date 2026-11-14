# 10%任务语料与独立终态：组件验证记录

实现Git `1a4db7ec21e36686ed88ef68fd7a9ed47b4c884d`。77项相关测试58.17秒通过，2条既有Transformer优化提示；两个CLI帮助通过。初次24通过/1夹具失败（共享expected proof引用被损坏测试原地修改）已修正，未产生生产失败或attempt。

实际生产任务语料/终态/SFT/VAL均0，无新队列/运行卡，正式结论0。13:56+08实查ChE3c pilot10完成34/100epoch、905更新，队列仍1launch；0/8空闲。epoch34 checkpoint SHA `ca488f4b69aa91977a5a162fb4861c3e7d453a8faa8169ea09e8af3883e016e1` 通过，仅文件哈希未重载tensor或验证resume。

测试命令：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage2_pilot10_task_corpus.py tests/test_stage2_pilot10_encoding.py tests/test_stage2_task_corpus.py tests/test_stage2_text.py
```

# 阶段二10%任务语料与独立终态协议

2026-11-14。新增独立工程组件，覆盖E3-a/b/c × given_route/destination；不是已完成的生产语料、SFT、生成或质量实验。所有后续实验只使用用户指定的固定10%人口，暂不做全量。不恢复HTP复现/Table1/H1前置。

## 来源、人口与对照

显式提供city、variant、task、自己的100epoch pilot tokenizer、population manifest、真实encoded artifact、Qwen tokenizer base。destination还须显式独立prefix matching和labels；given_route禁止这两项。`load_terminal_pilot10`认证自身100epoch/seed42/选中TRAIN归一化/最终模型与optimizer及源码Git/SHA，随后`Pilot10EncodedSource`认证并耗尽两split的完整真实编码。E3-a也必须使用自己的10%模型/编码，不能从旧全量answer继承。没有模型完成之前不会产生生产任务语料。

统一政策`stage234_pilot10_seed42_v1`：冻结原TRAIN/VAL内部按政策SHA256排序选择floor(N/10)整trip，seed42；Chengdu51653/2605、Porto51377/2422。同城所有实验/任务/视图共用同一ID，按traj_id升序输出。TRAIN/VAL用户隔离继承原split；不宣称路网互斥。无TEST参数、TEST数据消费或自动扩全量。10%只减少trip数，单trip点数不减；本组件不拟合统计，不新增归一化。

native是完整选中trip，prefix80是先选trip再裁原索引[0:floor(4N/5)]并独立FMM匹配；编码来源已重新forward开放尾块。消费层重建原输入fingerprint/ID/route/点数/时长和失败，不独立重跑RQ/FMM。原native cache历史pin局限仍继承，不声称补齐训练时证据。

## 两个任务的精确方法

`given_route`只读旧父corpus当前TRAIN/VAL文件的traj_id/desc两列，逐批检查全父ID唯一与选中ID存在，再只保留选中描述。旧answer列、旧token数组和TEST文件不加载。旧描述包含道路序列、静态road name/road length、该trip实际起始时间和时长、城市固定10s/15s名义cadence；这些是原给定条件，不是全TRAIN拟合的典型速度。它是给定route/time条件的生成任务，不代表无条件未来预测。核对描述道路序列与自身native编码route完全相同，保留公共条件，仅替换最终任务请求为共享的`Generate the trajectory tokens for this trip using the trained representation.`；answer取本variant自身pilot编码的完整input_text。

`destination`只用独立prefix的input_text构建全部当前chunk提示：`Predict the destination road from the observed trajectory prefix.\nObserved trajectory: ...\nOutput one road token.`。提示构建完成后才首次加载独立labels并按ID关联road标签。只打开当前TRAIN/VAL的labels NPZ中traj_ids和road_ids；不反序列化lonlat、不读取TEST label文件、不使用原全TRAIN class support。认证旧标签root、来源/源码SHA与producer Git、当前split NPZ SHA/ID/范围；只选择固定pilot ID。这些标签复用原opath[-1]，没有重跑原匹配，也无新预测质量。合法失败保留`<match_failed>`、原match_status和真实road监督；工程错误直接failed，不被包装为模型无效。所有失败保留同一分母。

父manifest/完整原始文件及原TEST索引会作为继承来源元数据被SHA校验，不构造TEST请求。父TRAIN/VAL描述列/标签数组会物理读取多于10%的行再按ID筛选；仅选中trip进入task输出。不会声称只读取10%的磁盘字节。

## 表示、模型与监督

三variant均用原Qwen3-1.7B tokenizer及相同顺序共享词表，验证所有新增符号及整个相邻符号串的原子性/ID顺序；save tokenizer和shared_vocabulary。无Qwen权重加载/forward，无LLM训练。

编码来源的结构不改：a原encoder三次stride2、ceil(N/8)完整四层RQ tuple和3奇偶bits，非预切8点；b每road occurrence内≤8点块、每非空块tuple、真实n_1..n_8；c每road occurrence一个tuple、empty保留、incoming interval秒数按固定log边界dur_0..15。四级RQ码本32/64/128/256，每码64维，自己的选中TRAIN100epoch模型FP32冻结。此任务组件不执行encoder或decoder，未执行GPS解码，没有输出坐标时间锚点。prefix无法用全程终点/时长/点数补足。

共享system/user/assistant/think前缀沿既有`assistant_prefix`，独立分词prefix与answer+`<|im_end|>`，再验证拼接与完整文本分词精确相同。prefix全部mask=-100，仅answer和EOS监督；destination恰好road+EOS两个token。真实prefix/target/context长度记录，无截断/丢行，超过原max_position_embeddings直接失败。padding在未来SFT collator中处理且须mask；本组件无padding。CE/VQ/reconstruction等loss均未计算，新增loss/权重不适用。相同epochs/cap/人口不构成相同实际token/算力预算。

## 输出、消费与终态

CPU1线程；每split canonical ID顺序1024行parquet分片，尾分片全部保留。Arrow schema保存traj_id/prompt/answer/input_ids/prefix_tokens/target_tokens/match_status，唯一ID完整覆盖、逐失败计数、长度min/max/mean/quantiles，来源/源码/输出全部SHA。生产run记录Git/完整argv/解析配置/路径/seed/开始结束和耗时。新目录/新terminal文件exclusive创建，不覆盖成功或失败；没有队列和自动重试。

`Pilot10TaskCorpus`要求调用者显式city(经source)/variant/task/自身model provenance/manifest/encoded/modelbase/matching/labels，检查producer Git/source inventory/SHA、两split完整布局、输出inventory、canonical行序/尾分片、token范围/监督边界、全部统计。

`verify_stage2_pilot10_task_corpus`重新认证相同模型与编码，用显式原base重新创建tokenizer，核对全部vocab、special_tokens_map、backend语义和context capacity；逐行从独立code输入+公共条件/标签重建prompt/answer，重新分词并与parquet每个字段精确比较。再核对canonical IDs、分母、边界、长度统计和全部SHA。消费检查不是独立训练、RQ数值重放、GPS数值重放或FMM重跑，不放行科学结论。未来SFT需自己的passed终态及10%入口适配，不接旧全量SFT队列。

## 命令模板（本次未执行生产）

在4090s权威工作区，先Git提交并保持clean。所有变量必须是真实同城同variant来源，新输出必须独立pilot10 ID：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-c --task destination --tokenizer "$PILOT_MODEL" --manifest "$PILOT_POPULATION" --encoded "$PILOT_PREFIX_CODES" --matching "$PREFIX_MATCHING" --labels "$INDEPENDENT_LABELS" --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output "$NEW_TASK_OUTPUT"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-c --task destination --tokenizer "$PILOT_MODEL" --manifest "$PILOT_POPULATION" --encoded "$PILOT_PREFIX_CODES" --matching "$PREFIX_MATCHING" --labels "$INDEPENDENT_LABELS" --model /workspace/guozuyu/htp_models/Qwen3-1.7B --corpus "$NEW_TASK_OUTPUT" --output "$NEW_TERMINAL_JSON"
```

given_route传自己的native编码，省略matching/labels。a/b和Porto用各自来源，不更改算法和seed。无实际启动，本次只运行明确合成夹具的组件测试和CLI帮助。

## 12项方法差异表

| 方法组成 | 旧全量E3任务语料 | 本组件10%任务语料 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整trip | 固定10%整trip | 数量变化 |
| 视图构造与覆盖范围 | native或独立prefix80 | 同视图，先选固定ID | 人口变化 |
| 输入特征与单位 | 公共描述/编码text、秒 | 相同；仅选中ID | 不变 |
| encoder/downsampling | a三次stride2，b/c块encoder | 本阶段不执行，消费各自同架构10%编码 | 来源变化 |
| token时间/空间支持 | a近8点、b≤8点、c road occurrence | 同各variant，完整tuple/support | 不变 |
| quantizer/codebook | 四级32/64/128/256×64 | 相同结构，自身pilot参数来源 | 参数来源变化 |
| decoder与输出时间锚点 | 未解码 | 未执行解码，不推断GPS | 不适用、无变化 |
| 初始化与冻结模块 | 完整训练来源，a可复用旧answer | 各自100epoch10%冻结来源；a也只取新codes | 来源变化 |
| reconstruction/VQ loss | 无 | 无 | 不适用、无变化 |
| 新增loss与权重 | 无 | 无 | 不适用、无变化 |
| 训练数据与超参数 | 三split任务构建，无训练 | 选中TRAIN/VAL，CPU1线程，1024+尾，无训练 | 人口/布局变化 |
| 评估对齐与指标 | 完整text/token核验 | 固定canonical ID、重新分词、边界/失败/长度/SHA/Git | 核验范围变化，无质量结论 |

## 测试与局限

测试使用真实随机原尺寸RQ CPU编码三variant、真实Qwen tokenizer和parquet writer/reader；两split共3条合成trip，生产100epoch模型/城市计数/native cache或FMM及集成Git来源认证由夹具替代。实际encoded consumer仍从合成GPS重建input_contract。独立源码inventory/producer Git字节验证另测。1025行尾分片测试是合成任务，不是生产实验。坏prompt/answer/token/boundary/order/summary/vocabulary/model/额外TEST/显式来源不符必须拒绝；label坐标故意不可反序列化证明未读取。旧answer污染不能进入输出，label变化不能进入prompt，缺ID/超context直接失败。

没有真实10%生产语料或terminal、真实1.7B forward/SFT/VAL、阶段二赢家或阶段三/四结果，不新增运行卡。10% SFT、VAL及其余阶段三/四仍需适配；科学主指标和公平配对协议仍须在对应正式实验前冻结。

记录脚本最后的统计打印把整数unique_ids用于len()而报TypeError；之前5个报告均已写入。读回确认46唯一ID及全部报告有效，无生产attempt变化。
