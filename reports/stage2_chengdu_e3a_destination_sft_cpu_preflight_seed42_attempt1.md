# stage2_chengdu_e3a_destination_sft_cpu_preflight_seed42_attempt1

状态 completed；生产 Git `648502fb077f7fdbfc595657d1915990cf64e9f1`，CPU预检实现 `d4ef641bb3350295a73e80aa1882fa12e63e2c12`。既有CPU队列自动启动，uv855634已正常退出。耗时 27.868112 秒，GPU小时0。完整Chengdu TRAIN516534/VAL26058/TEST60288，单seed42。

本次仅CPU来源/读取器/采样器预检，不加载1.7B模型、不执行forward/backward、真实GPU两步或完整SFT。全602880条目的地语料已独立逐行核验passed（562.558548秒）；随后本次检查完整TRAIN516534条，1010处分片边界，紧凑Arrow缓存299039192 bytes。两轮完整索引分别覆盖516534条、8071个更新组、尾54条，16142更新仅为未来正式训练预算。

未来真实GPU工程组是全TRAIN中最长context64条（最大356，target2）和最长target64条（最大context247，target2）；这里只确定索引，没有用64条进行pilot训练。414条匹配失败样本保留；所有952个唯一来源/代码指纹重新核验通过。无准确率、生成或H2结论。

## 完整具体方法

每样本为原始完整trip对应的destination任务。输入只来自先裁floor(4N/5)原GPS、独立FMM和重新编码的E3-a前缀；目标独立取原末road ID，先构造prompt再join标签。原始GPS经纬度/秒及MBR归一化、原三层stride2/RQ32,64,128,256×64维编码在上游执行，此处仅读取已认证实际文本/int32 token IDs。全局encoder只看到前缀，不从完整编码切片；匹配失败输入保留公共失败marker。终点GPS、未来道路、完整desc不进入prompt。没有视图重采样、数据丢弃、GPS或时间锚点解码。

共享Qwen3 tokenizer和新增符号顺序保持（基础151669、新增40024、共191693）。输入按显式prefix_tokens分界，完整assistant prefix labels=-100，仅单road答案+EOS共2token监督；右padding attention0/labels-100。原三split文件/分区/码本/语料/终态/基础模型文件SHA认证；VAL/TEST只作不可变来源，不作loss/训练/调参/工程组选择。检查TaskDataset随机读取、所有分片首尾/边界与TaskCollator，不能用边界检查替代已完成的602880行独立核验。两个完整epoch通过CPU torch.randperm(seed42+epoch)得到唯一索引，保留尾组。

本次没有模型初始化、冻结模块、优化器、LR、训练loss或训练epoch（均不适用）。未来正式计划为Qwen3-1.7B BF16基础冻结、FP32 LoRA r16/alpha32/dropout0.05及全部新增TrainableTokens可训练；q/k/v/o/gate/up/down，mean_resizing=True，nonreentrant checkpointing；原RQ模型冻结且此阶段不执行。完整TRAIN两轮，micro2/梯度累积32/有效64；AdamW lr5e-4、wd1e-4、beta0.9/0.999、eps1e-8、clip1、线性warm5%。L=真实答案+EOS的CE之和/整个update实际监督token数，无额外loss、不另除累积步数。真实工程两步+checkpoint回放通过后才从seed42全新初始化正式训练。上述GPU操作尚未发生。

当前评估只有完整源/ID/token边界与采样覆盖、边界读取计数、组最大长度和缓存大小。没有正式质量指标和同预算效果；后续由remaining_sft队列等显存≤100MiB/util≤1%的空闲卡，逐GPU锁/复查后启动工程检查，不手动重复。

## 命令与产物

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_sft_run --city chengdu --variant E3-a --task destination --mode preflight --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_destination_full_corpus_seed42_attempt1 --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_destination_task_corpus_terminal_verification_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_destination_sft_cpu_preflight_seed42_attempt1
```

输出 `artifacts/checks/stage2_chengdu_e3a_destination_sft_cpu_preflight_seed42_attempt1`；日志 `artifacts/queues/stage2_chengdu_e3a_destination_sft_cpu_preflight_seed42_attempt1/worker.log`。原始tokens/Arrow只留4090s；run SHA `7b6430fccaf4feb36d9a56fb0e03186613aec21d1f2eb2e1abed8fdd4c00109e`。源语料 SHA `c5c9eb7940f3a812e5e5d9873dd7bba753e2382dc7cd52367bd9f22ea40ed5e1`；独立终态 SHA `3e1d2e5fd9a410157a4888088ec8a8d6589044c81b299f61c150a8308e78fb76`。解析配置、完整索引SHA见 `reports/results/stage2_chengdu_e3a_destination_sft_cpu_preflight_seed42_attempt1.json`。

## 方法差异表

| 方法组成 | Porto E3-a destination CPU预检 | 本次Chengdu预检 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整trip任务 | 相同 | 否 |
| 视图构造与覆盖 | 先截80%原GPS独立匹配编码 | 相同；全部414失败保留 | 城市数据不同 |
| 输入特征与单位 | 已认证文本/int32 IDs | 相同 | 否 |
| encoder/downsampling | 源E3-a stride2×3 | 同构源，此步骤不运行 | 不适用 |
| token支持 | 原RQ tuple/长度语义 | 同构，目标road+EOS | 否 |
| quantizer/codebook | 源RQ4 | 同构，此步骤不量化 | 不适用 |
| decoder/时间锚点 | 未执行GPS解码 | 相同 | 不适用 |
| 初始化/冻结模块 | CPU无模型加载 | 相同 | 不适用 |
| reconstruction/VQ loss | 无 | 无 | 不适用 |
| 新增loss与权重 | 仅验证未来answer CE边界 | 相同，不执行loss | 否 |
| 训练数据/超参数 | TRAIN513770，未来两轮16056步 | TRAIN516534，未来两轮16142步 | 城市规模 |
| 评估对齐与指标 | 全源/全采样及边界读取 | 相同口径，1010边界/952源SHA | 规模不同 |

局限：CPU预检不证明GPU容量、数值等价或模型质量；正式前缀任务仍承受原路网/匹配标签噪声和冻结split已有共享道路/部分用户限制。不声称新道路/车辆/时段泛化。
