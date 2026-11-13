# 完整 VAL 调度上线与 Porto 目的地 CPU 预检完成

代码Git 3aeb03c7f311de4652aec0947ba7b92e7eb3e4b9；58项测试通过（6.25秒），uv冻结环境。队列uv739057/worker739061真实argv/state已核验；7队列源SHA均未变，0/8空闲GPU。完整VAL限定30阶段/12任务组合，尚无新推理派发。

Porto全量597771条目的地语料独立逐行核验passed，541.709451秒，939文件SHA复核。随后完整TRAIN513770条CPU SFT预检查完成，18.667632秒、1004分片边界、两轮完整索引、940来源/代码SHA复核；没有加载模型或执行未来16056次优化更新。新看板18组+19运行=37唯一ID（16工程/数据完成、1工程失败、2运行），正式H2结论0。预检卡 https://app.notion.com/p/417c24a261be81dcb25eebe1b47d7eb2 。

9/100 epoch 的Chengdu E3-c和Chengdu CPU前缀编码继续运行。保持完整冻结数据/seed42；原阶段三/四仍未完成，正式同预算协议需要完整VAL实测后预声明。队列和单测不是新增实验。

# 阶段二完整 VAL 推理、解码与评价队列

此队列覆盖 Chengdu/Porto × E3-a/b/c × given_route/destination，共12个任务组合。6个生成任务各有原始LLM推理、GPS解码、质量评价3阶段；6个目的地任务各有原始road排序、CPU指标2阶段，共30个独立输出。复用既有runner，不改模型、推理、解码或指标定义，不恢复独立HTP复现。

**这里只调度完整 VAL，没有 TEST 派发入口。** `jobs`固定split=validation，readiness和command再次拒绝test，队列CLI不提供split参数。初次完整VAL用于查看模型行为和实际token/耗时成本；不能称为同预算H2确认。正式TEST须随后以完整VAL实测预先固定公平比较协议，不能因相同epoch、1024cap或padding而宣称预算匹配，也不能依据TEST调协议。

## 依赖与完整分母

每组只读取自己的完整2epoch/full TRAIN/seed42 SFT；对应终态必须passed，确切run路径、ID、Git、SHA、city/variant/task匹配，final adapter=epoch2和真实1.7B CPU加载检查通过。独立工程检查、旧HTP SFT、中间checkpoint、运行中/失败/部分模型不释放推理。每worker继续认证全部具体来源/产物/代码SHA；轻量调度门不是深度认证结论。

GPU推理完成全部 Chengdu VAL26058 或 Porto VAL24223 唯一trip后，才能下游处理。CPU阶段也核对自己raw来源的SFT/终态文件及SHA；完整decode必须指向同一raw run/SHA/ID/Git，才能生成质量报告。不接受TEST、局部样本、跨任务/模型/城市的产物。任何格式失败或达到生成上限的行仍占完整分母，全部无效生成也必须进入评价以报告coverage和null空间指标；不设质量门来隐藏失败、不重采样、不自动重试。

## 固定推理与评价方法

每样本是一条冻结trip，按trip ID升序；单seed42、batch16、保留尾批。Qwen3-1.7B BF16 base +精确FP32 LoRA/TrainableTokens，全冻结eval，不做BF16合并；只从已验证的assistant边界取prefix，左padding/mask/position_ids，原answer/目标/GPS均不进LLM。生成公共条件和目的地prefix构造保持既有协议，细节见 `stage2_inference_protocol.md`。

given_route：temperature0.7/top-k20/top-p0.95/beam1/单次采样，固定1024上限由六组完整TRAIN目标最大值预先导出；EOS151645/151643。全部真实emitted token IDs、文本、EOS/cap标志、prefix/生成token量和GPU实际耗时保留。该cap是本轮共同控制，不是原HTP256不变复现，也不是公平预算证明。目的地：一次next-token分布，对完整静态road词表排序，稳定小road ID解tie，保留top5、概率质量和完整词表诊断，不用目标过滤候选。

GPS解码：真实raw IDs/文本/源SHA认证后，严格语法，冻结对应最终RQ模型FP32，逐trip batch1；只用生成code、生成长度/时长token和公开道路/cadence。a/b使用城市公开cadence、c使用既定16个log1p时长桶代表值，时间从相对0开始，不能用真实点数或时间修复。MAX_POINTS65536是公开操作上限，超限失败不裁短。坏语法、cap无EOS或无效输出记录null GPS及原因。细节见 `stage2_generated_gps_protocol.md`。

生成质量：认证完整decoded→raw→SFT链后才读完整VAL参考GPS/opath/time；HTP八指标原函数/生成round6/原km JSD与top100公式保持，PR-Wasserstein另报米。空间分布为完整参考vs可用生成，显式报告成功覆盖/失败；全失败空间指标null，单点无segment的S_Dist=null。扩展每trip等权速度/最长停留/点数分布含生成失败、非正时间、无interval类别；另报正时间interval加权速度诊断及分母，不用epsilon或真值时间掩盖异常。见 `stage2_generation_evaluation_protocol.md`。目的地指标用完整VAL所有trip的Acc@1/5、静态道路中点到原最后GPS的Haversine米距离；包含前缀匹配失败和TRAIN未见road，不能筛选成功子集。

本队列不新训练任何模块、无loss/optimizer/LR变更。GPU推理、CPU加载/解码/评价耗时分开记录；token和实际模型时间来自raw输出，不用理论占位长度替代。每个正式假设对照的最终公平协议和TEST结论尚未完成。

## 资源和不可变性

单例flock，每30秒检测；GPU仅显存≤100MiB且利用率≤1%，共享逐GPU锁、启动前idle复查、worker持锁并在CUDA分配前再次复查。真实 `/proc` 模块/cwd/argv中正在启动但未占显存的本项目GPU也预留；未知GPU参数阻止调度。可在多张实际空卡上逐次并行，不杀他人任务。

每队列最多1个CPU解码/评价worker，CPU线程1、CUDA不可见；看到任何同工作区这三类CPU worker就等待。GPU推理线程2。使用真实argv和自有Popen句柄，不依旧PID或锁推断任务存亡；观察超时不代表失败。已有输出、launch目录和任意同逻辑ID的历史attempt都禁止自动再跑，失败保留并人工检查来源后独立attempt。固定所有worker与调度依赖SHA；改变则停止派发，不修改已在运行的源码。启动前Git必须干净；首次启动后确认真实argv/runtime状态再写报告，防止导入窗口中写报告导致clean Git保护拒绝启动。

## 命名和命令

stem=`stage2_<city>_<e3a/e3b/e3c>_<given_route/destination>_full_validation`：

- raw：`artifacts/stage2_inference/<stem>_inference_seed42_attempt1`
- 仅given_route decode：`artifacts/stage2_decoded/<stem>_decode_seed42_attempt1`
- 对应task评价：`artifacts/stage2_evaluation/<stem>_evaluation_seed42_attempt1`

各阶段有同ID `artifacts/queues/<id>/launch.json`、`worker.log`，完整实际命令/环境/Git/依赖/产物来源随run保留。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage2_validation --output artifacts/queues/queue_stage2_validation_20261114_attempt1/runtime
```

队列和代码测试不新增实验卡。真实推理、解码或评价启动/完成/失败时按唯一ID同步远端JSON/Markdown、本地小报告、Notion；代码/工程/数据/oracle/LLM/正式hypothesis结果明确区分。GPS、token数组、parquet和模型只留4090s。

## 方法差异表

| 方法组成 | 既有完整单任务runner手动调用 | 本次完整VAL调度 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 冻结trip | 相同 | 否 |
| 视图构造与覆盖范围 | 生成full_native条件；目的地独立prefix80 | 相同；仅完整VAL | 仅调度split限制 |
| 输入特征与单位 | 真实离散token/文本，GPS不进LLM | 相同 | 否 |
| encoder/downsampling | 对应冻结tokenizer与已训练LLM | 相同 | 否 |
| token 时间/空间支持 | a原stride、b路内块、c道路occurrence | 相同 | 否 |
| quantizer/codebook | 对应已训练四层RQ | 相同 | 否 |
| decoder 与输出时间锚点 | 自身生成支持、相对时间，禁止真值修复 | 相同 | 否 |
| 初始化与冻结模块 | 精确加载自身完整SFT/最终RQ，全部冻结 | 相同 | 否 |
| reconstruction/VQ loss | 推理评价阶段无loss | 相同 | 否 |
| 新增 loss 与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 不训练；固定完整VAL/seed42/batch16生成 | 相同 | 否 |
| 评估对齐与指标 | 全ID/失败覆盖/既有生成与目的地指标 | 相同；自动完整依赖核验 | 仅执行方式 |
