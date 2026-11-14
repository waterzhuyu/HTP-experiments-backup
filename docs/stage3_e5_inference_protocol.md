# E5 完整 VAL 生成、来源验证与目的地评测

新增独立 E5 入口 `stage3_e5_inference_run`、来源门槛 `stage3_e5_inference_source`、完整预测读取器 `stage3_e5_prediction_source` 与 CPU 目的地评价 `stage3_e5_destination_evaluate`。当前无实际 E5 完整模型/SFT/生产终态，因此没有真实生产推理或指标。本组件测试不另建实验卡，原表 `E5 切分` 仍未检验。

## 真实来源与数据

调用者显式指定 city/task、自己的完整 E5 RQ run、rule、rules config、paired protocol。先经 `E5SftSource` 独立重建完整两轮SFT、全量语料/模型/工程来源，再要求该精确run的独立终态passed：真实完整更新数、两轮唯一行程、轨迹ID顺序、final adapter=epoch2、optimizer真实布局及模型加载/cache probe通过；所有输入/代码SHA与本次读取一致。工程模型、其他切分规则、其他任务或旧E3终态均不可代替。

本阶段先进行完整冻结VAL：Chengdu26058、Porto24223，每条请求恰好一次；canonical traj_id升序、batch16，尾批保留。CLI暂只放行validation；完整TEST60288/59778的正式配对调度仍需预先固定科学预算和判据，后续必须接入，不能把VAL当最终目标完成。

同一 Qwen3-1.7B BF16 base、精确FP32 LoRA/added-token行，全冻结/eval，不merge。先CPU完整来源/模型认证，再在共享逐GPU锁内复查显存≤100MiB、利用率≤1%；只有对应物理GPU可见，正式推理GPU BF16 autocast、首batch前seed42。没有多seed、多候选、过滤、截断、失败自动重试或resume。

## 共同输出上限与输入隔离

生成保留阶段二采样：temperature0.7、top_k20、top_p0.95、sample=True、beam1、返回1条、repetition_penalty1、min_new_tokens0、KV cache开启。EOS/Pad/BOS来自已认证基础模型和任务tokenizer（实际Qwen EOS151645/151643、Pad151645），保存有效完整GenerationConfig。

共同cap只用完整TRAIN证据：六个E3工作点已有审计的共同cap1024，以及两城E5五种工作点（road_only及gap0/15/30/60）目标最大值；取最大后向上取256倍数。读取各自完整成本producer和passed终态，重新检查所有来源/产物SHA、完整冻结TRAIN ID和保存数组/统计；不重新运行逐点切分或训练。实际审计最大值如下：

| 城市 | road_only | gap0 | gap15 | gap30 | gap60 |
| --- | --- | --- | --- | --- | --- |
| Chengdu | 816 | 866 | 866 | 856 | 831 |
| Porto | 751 | 828 | 828 | 828 | 761 |

因此当前规则仍得到1024，与阶段二相同。**同cap不是同平均token数、同GPU时间或同实际推理预算。** 未使用VAL/TEST答案长度调cap；实际成本必须在完整VAL测量后按科学协议配对。

Arrow语料虽保存完整训练文本，但模型只收到显式prefix边界之前的IDs、attention mask，以及目的地前向所需position IDs；不会收到答案、目标长度、标签或真实GPS。左padding不改变每条真实prefix的位置。给定路线从公开prompt提取原road序列，仅用于保存输出与后续路线核对；目的地仅用独立匹配/编码的观察80%前缀，失败marker不删除。

## 生成产物与真实成本

给定路线只调用一次generate；记录首个EOS及以前所有新生成token，剔除EOS后的batch padding，不剔除语义不合法的答案；未EOS到cap的输出保留、单列，不能修补/重新生成。answer_text从新生成IDs独立decode，不截取或复制已存真值答案。

每1024条一个Parquet，最后不足1024条保留。生成schema保存traj_id/prefix长度/匹配状态/公开given_route、新answer_text、生成IDs/数量、EOS与cap标志；目的地schema保存top5道路、道路内条件log-prob、全词表道路概率质量及全词表top1是否道路。两者均不保存原始GPS。

每batch日志保存真实IDs SHA、请求数/累计数、prefix token总数、左padding槽数、生成token数、CUDA同步模型耗时。耗时包括模型和结果转CPU，排除文本decode/写盘/模型加载，冷首batch保留；另记模型加载时间、GPU占用时长及峰值显存。无人为延时或删样本来“匹配”预算。

## 独立预测读取与目的地评价

`E5PredictionSource` 再次认证自己的完整SFT/终态和精确规则/协议/cap；验证固定采样或分类配置、完整文件列表/分片数/路径/SHA。逐条与完整任务population核对ID、prefix长度、失败状态及公开路线；从生成IDs重新derive stop flags和answer_text。目的地验证全部静态road范围/唯一top5与有限概率诊断，包含TRAIN未见道路。

耗尽全部分片后，独立重放每个batch的ID/样本/token/padding/耗时账目，核对汇总与完整分母；重写SHA不能绕过语义/账目检查。该读取器不重跑模型logits或随机采样，不把文件一致性说成独立数值复现。

目的地CPU评价只在完整推理完成后加载独立标签。原 `opath[-1]` 为真值road、原最后GPS为评价位置；预测位置使用静态道路投影半弧长中点，Haversine半径6371008.8m，不进行端点拟合、真值辅助snap或真值输入。主结果是完整静态道路分类空间的Acc@1/5、平均距离误差；匹配成功/失败分组、未约束全词表top1为road比例/正确率、道路概率质量与真实road中点参考误差分别报告。所有失败和TRAIN未见道路保留，标签仍继承原匹配误差。

## 记录标准

| 字段 | 本组件的具体实现 |
| --- | --- |
| 样本物理单位 | 一条完整冻结VAL请求一次；Ch26058/Po24223，完整尾批/尾分片 |
| 视图与对齐 | own E5 native→given_route；先裁80%GPS再独立匹配/重编码→destination；全部canonical ID升序、固定16批 |
| 特征/单位 | 共享离散road/code/duration token；duration秒/原MBR/percent/dxy语义不变；模型无直接GPS输入 |
| encoder/downsampling | own完成RQ和完整两轮SFT；推理不重新采样/量化，不截断输入 |
| token support | 同路段多个duration+四码tuple、空路段和前缀失败标记均保留 |
| quantizer/codebooks | 4级RQ32/64/128/256、dim64，只认证、不更新 |
| decoder/GPS重构 | 本入口仅raw输出/road排序，无GPS重构；E5 emitted-duration解码与GPS指标需下一步整合 |
| 初始化/冻结 | 精确最终FP32 adapter加载BF16 Qwen，全部冻结/eval/cache；split单seed42，不训练 |
| reconstruction/VQ loss | 不适用，无loss/optimizer更新 |
| 新loss/权重 | 不适用，无新增目标，目的地一次下一token全road top5 |
| 推理超参数/同时变化 | 共享阶段二固定采样、batch16和当前1024cap；实际E5表示/答案长度改变，不能当同成本；共同cap证据扩展到E5全TRAIN |
| 评价/判据 | 完整ID/输出/成本账目和真实目的地全分母指标；科学率失真/生成GPS、公平预算及E5数值判据尚未完成 |

## 命令模板与测试边界

模板不是已执行生产命令，所有占位符必须替换真实、已完成并通过独立核验的自有路径；使用干净已提交Git、uv frozen和全新唯一attempt。

```sh
CUDA_VISIBLE_DEVICES=<idle-physical-GPU> OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --frozen python -m htp_reproduction.stage3_e5_inference_run \
  --city chengdu --task given_route --sft-run <own-completed-E5-SFT> \
  --verification <own-passed-E5-SFT-terminal.json> --tokenizer <own-completed-E5-RQ> \
  --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --paired-protocol <paired-protocol.json> \
  --split validation --gpu <idle-physical-GPU> --output <new-remote-artifacts-run>

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage3_e5_destination_evaluate \
  --city chengdu --inference-run <completed-E5-destination-VAL-inference> \
  --tokenizer <own-completed-E5-RQ> --rule rule_gap30s \
  --rules-config configs/stage3_e5_rules.json --paired-protocol <paired-protocol.json> \
  --output <new-remote-artifacts-evaluation>
```

测试使用真实tiny-Qwen BF16/FP32 adapter的生成/下一token前向和真实Arrow产物；17条生成包含16+1 batch尾，1025条目的地包含1024+1分片尾、147条失败输入，并实际走预测读取器/独立目的地评分。改变隐藏答案不改变真实生成。拒绝重写SHA后的错误ID、route、文本、prefix和日志。完整SFT/上游认证、城市数量、tokenizer decode词表和标签由显式夹具替代；成本容量单测隔离已有成本核验，配套运行独立成本核验器测试。不是实际1.7B GPU/全量VAL或科学结论，不新增运行卡。

下一步必须将E5 raw生成接到自己的duration驱动GPS decoder及完整质量评价；实际完整模型/数据/SFT/推理仍待运行。正式TEST放行、公平预算/数值判据以及其他阶段三/四实验继续待完成。本组件不启动额外队列、不修改已固定来源的七个现有队列。
