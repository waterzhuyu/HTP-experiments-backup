# 完整推理与目的地评价组件

2026-11-13T20:46:02.265581+00:00。Git `335bd85f95de0f3840e68012b292b654b6cca91b`；26测试通过（6.14秒）。完整VAL/TEST入口、精确已验证adapter加载、前缀隔离、batch16/seed42、1024共同生成上限、逐条原始输出与真实耗时记录、独立CPU目的地指标已实现；没有真实1.7B推理run，无新增实验卡。

Porto匹配TRAIN513770/VAL24223完成，251+12个chunk/1315个文件SHA与产物行数核验一致；匹配失败2868/133条保留，TEST仍运行。GPU0/8空闲。四队列与三个活动实验真实argv和固定源码均已核验。当前实际推理预算不匹配，H2未检验。

# 完整新 SFT 的推理与目的地评价

本协议接续 `stage2_sft_protocol.md` 与 `stage2_sft_verification_protocol.md`。实现支持完整 VAL/TEST 的给定路线生成与前缀目的地预测，目的地评价为独立CPU入口。当前没有完成的新完整SFT，因此尚无真实1.7B推理或评价结果；小Qwen测试不是正式模型实验。生成到GPS的运行入口与质量评测仍需接入现有decoder。

## 固定数据与模型

每次只处理一个完整冻结 split，不提供limit/subsample。Chengdu VAL26058/TEST60288；Porto24223/59778。来源必须是完整两轮seed42新任务SFT，同时通过独立SFT终态/1.7B合成加载检查。认证完整训练/任务语料/基础模型/代码/adapter SHA；拒绝工程两步、旧复现、中间checkpoint和不对应来源的passed报告。

保存的Arrow任务表按traj_id升序排序，固定batch16，保留尾batch，跨variant相同身份顺序。只将显式prefix边界之前的token IDs、mask与位置传给模型，不传答案/标签/真实GPS。给定路线仅从公开条件prompt提取原road序列并保存在输出；目的地输入只有先截原GPS、独立匹配并重编码的80%前缀，匹配失败marker保持原样。没有重采样、多视图或隐藏过滤。

模型为同一个固定Qwen3-1.7B base BF16与精确FP32 LoRA/新增token adapter；模型加载后全部冻结/eval，关闭gradient checkpointing，GPU BF16 autocast。禁止BF16权重合并、随机重新训练、将工程adapter用于正式推理。set_seed(42)在加载后、首个推理batch之前执行；每个split单独seed42初始化，不追加seed或多候选抽样。GPU执行需显存≤100MiB/利用率≤1%、逐GPU锁和CPU认证/加载后的再次空闲复查。

## 给定路线生成

固定采样参数：do_sample=True、temperature0.7、top_k20、top_p0.95、num_beams1、num_return_sequences1、repetition_penalty1、min_new_tokens0、KV cache开启。temperature沿用原HTP调用的0.7，top_k/top_p与采样开关明确固定为已认证Qwen3配置，不依赖未来库默认值。EOS沿用该基础模型的151645/151643；padding用任务tokenizer保存的151645。保存完整有效GenerationConfig。

共同max_new_tokens设为1024，来源只含已完成的两城全TRAIN成本审计及其passed终态：Chengdu a/b/c最大答案加EOS为204/821/816，Porto204/751/751；规则为`256 * ceil(六组最大值 / 256)`。旧HTP生成上限是256，本轮把全部a/b/c共同上限改为1024，以容纳新格式TRAIN中的完整合法答案。这一共同修改必须明确报告；不称原始默认生成复现。实际生成仍可能达上限，超限输出保存且不修补，不用TEST长度调上限。

Transformer保留完整prefix，LM head仅保留最后位置logits（Transformers4.57.6 Qwen3支持logits_to_keep=1，generate本身亦默认此优化），不改变采样分布。只生成一次；记录每条首个EOS及其之前的token，剔除的只有EOS之后的batch padding，若出现非padding尾部则失败。回答文本从新生成的token单独解码，保留轨迹特殊token、去掉实际停止EOS，不从完整prompt+answer抽取。未EOS而达到1024的输出单独计数，不重新生成，不认定为成功GPS解码。

输出Parquet每1024条一shard，保存traj_id、prefix长度、match_status、公开given_route、新answer_text、生成token IDs/数量、EOS/达到上限标记；完整冻结身份必须全部写出。原始GPS不写入推理输出。每batch记真实身份hash、输入/填充量、生成token数与同步CUDA耗时；time包括模型推理和结果token传回CPU，排除文本解码、parquet写盘与模型加载。另记整个GPU占用时长、加载时间、峰值allocated/reserved。冷首batch包含在总耗时，不人为减慢或丢样本匹配成本。

**共同输出上限不是共同平均token数或实际推理预算。** 当前完整TRAIN token成本已知不同；先用完成的真实模型测完整VAL成本，预先固定原方案允许的公平预算比较，再运行正式TEST对比。CLI支持完整TEST，但当前不自动调度TEST，不以未匹配的结果判定H2。

## 目的地预测与独立评价

对完整prefix仅做一次下一token前向，不采样，不生成完整解释，预留1个输出位置；左padding下显式position_ids令每个真实prefix的位置从0开始。分类空间为该城全部静态road IDs，包括TRAIN未见道路。按道路token logits降序取top5，严格并列按road ID升序；保存道路内条件log-prob、整个词表的道路概率质量，以及未约束整个词表top1是否道路。

CPU评价只在完整预测产物结束后加载独立标签。`DestinationMetrics`以traj_id连接每一个冻结样本，缺行、重复、越界或非法预测均报错，匹配失败不能删除。主指标Acc@1/5和距离使用完整道路分类空间；同时报告未约束top1为道路比例、未约束top1正确率、平均道路概率质量，以及匹配成功/失败分组诊断。无NLL/生成质量推断。

标签为原opath最后观察点road ID；位置为原最后GPS。预测坐标用预测道路的静态投影半弧长中点，没有端点拟合或真值辅助snap；Haversine半径6371008.8m。参考真实道路中点误差单列，它不是模型成绩。原标签继承数据map matching误差。TRAIN未见目标道路保留并记录数量。该任务的完整真实模型结果与工程检查明确区别，但单组结果不等于H2配对结论。

## 执行顺序与输出

既有SFT GPU队列先真实工程→完整两轮；既有CPU终态队列自动检查完整产物。随后监控确认passed精确来源及独立空卡，按下列入口运行完整VAL；当前没有部署额外推理队列或实际推理worker。每次启动生成唯一ID，已有输出不能覆盖，失败不自动重试；本轮推理resume CLI尚未实现。

模板中CITY替换chengdu/porto，GPU替换经检查的物理GPU；正式启动run.json记录全部展开后的真实命令。E3-b/c与destination须各自真实完整SFT及对应终态，不得复用E3-a given_route权重冒充。

```sh
CUDA_VISIBLE_DEVICES=GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_inference_run --sft-run artifacts/stage2_sft/stage2_CITY_e3a_given_route_full_sft_seed42_attempt1 --verification artifacts/checks/stage2_CITY_e3a_given_route_full_sft_seed42_attempt1_terminal_verification_attempt1.json --split validation --gpu GPU --output artifacts/stage2_inference/stage2_CITY_e3a_given_route_full_validation_inference_seed42_attempt1
```

完整目的地推理完成后的独立CPU评价入口：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_destination_evaluate --inference-run artifacts/stage2_inference/ACTUAL_COMPLETE_DESTINATION_RUN --output artifacts/stage2_evaluation/UNIQUE_EVALUATION_ID
```

## 方法差异表

| 方法组成 | 已固定新 SFT/原生成参考 | 本轮推理组件 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 每条冻结任务轨迹 | 每条完整VAL/TEST请求一次 | 训练→推理 |
| 视图与覆盖 | given_route完整；destination先截GPS80% | 同真实语料，完整split，无过滤 | 无 |
| 特征/单位 | 共享词表token IDs | 同prefix IDs，显式左pad/位置 | batch padding改变；有效prefix相同 |
| encoder/downsampling | 对应E3真实RQ与Qwen3 | 同来源，冻结 | 无 |
| token支持 | a全局stride8；b按road≤8；c按road时长 | 不更改token语义 | 无 |
| quantizer/codebook | 完整真实对应RQ | 只认证，不重新量化 | 无 |
| decoder/GPS锚点 | 后续decoder独立 | 本入口未执行GPS解码 | 不适用 |
| 初始化/冻结 | BF16 base/FP32 LoRA与新词训练 | 精确最终adapter，全部冻结/eval/cache | 仅推理模式 |
| reconstruction/VQ loss | SFT不适用 | 未计算 | 不适用 |
| 新loss/权重 | 答案+EOS CE训练 | 未计算/无优化 | 无新增 |
| 数据/超参 | 全TRAIN2epoch；原生成cap256 | 完整VAL/TEST，batch16/seed42，统一cap1024，原采样温度等显式固定 | cap共同变化；不声称原默认复现 |
| 评价对齐/指标 | 正式H2待配对 | 完整身份/真实生成成本；目的地全样本Acc/距离和未约束诊断 | 单组实测不等于H2通过 |


Notion同步完成：2026-11-13T20:48:46.972319+00:00。E3-a、执行页、原方案摘要和Porto原匹配卡已更新；没有新增运行卡。15分钟监控保存完整VAL入口及先真实预算协议后正式TEST的执行顺序。
