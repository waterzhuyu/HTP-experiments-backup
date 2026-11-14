# pilot10 CPU 下游队列已接管等待

实现 `24b50963fc74ef9fefe7d61337703989ce5fce21`；179项测试79.74秒通过，7条既有Transformer提示；CLI帮助通过。

队列 `queue_stage2_pilot10_cpu_20261114_attempt1`，真实uv 1426536/python 1426539，argv/cwd/ppid及69源码SHA通过；66阶段、CPU1线程/单worker/30秒，当前0派发，等待自身100epoch模型。没有生产下游完成，不新增实验卡。

2026-11-14T07:21:45.774557+00:00 实查ChE3c pilot10 63/100epoch、1645updates，GPU0真实运行、0/8空闲。epoch63 SHA `251e9c83296968eee7ceca5eca015c4cf19f7f95a403ba3413cbc8762c9c71d0`通过（仅SHA，无tensor重载/resume）。

首轮源码依赖清单测试失败及后续合成SHA夹具问题已修正；未造成生产失败或重试。测试边界详见JSON；固定10% seed42、TEST/full关闭。

# 阶段二 pilot10 CPU 下游调度

本队列仅调度已有的10%模型终态、编码、编码独立消费、任务语料、逐行任务终态和CPU SFT预检。它不训练RQ或LLM，不派发GPU工程/SFT/VAL推理/GPS评价/TEST/全量。旧全量队列和旧失败attempt不恢复。组件通过不等于生产实验完成，更不放行阶段二赢家或阶段三科学gate。

## 固定66阶段与来源

六个模型为两城×E3-a/b/c，各自必须先完成100epoch、2600真实更新、seed42和自己的10% TRAIN。明确绑定E3-c tokenizer attempt2、E3-a/b attempt1；不能改用旧失败attempt1、工程模型、其他变体或全量模型。

每个模型依次：

1. 自身100epoch CPU终态：`verify_stage2_pilot10_tokenizer`。
2. full_native和prefix80各自独立导出：`stage2_pilot10_encode_run`。
3. 每个导出的独立全ID/输入指纹/语法/SHA消费：`stage2_pilot10_encoded_source`。
4. native→given_route、prefix80→destination任务：`stage2_pilot10_task_corpus`。
5. 独立从原Qwen tokenizer逐行重建文本/token/答案边界：`verify_stage2_pilot10_task_corpus`。
6. 各任务CPU SFT预检：`stage2_pilot10_sft_run --mode preflight`。

共6×(1+2×5)=66阶段；均新独立pilot10 attempt1输出。`jobs()`返回全部绝对路径、依赖ID；`command()`完整保存实际CLI参数，launch.json和state.json保存命令、Git、环境和来源。终态JSON放artifacts/checks，编码放artifacts/stage2_encoded，任务放artifacts/stage2_tasks，CPU预检放artifacts/checks。每个worker都有独立artifacts/queues/<ID>/launch.json/worker.log/completion_receipt.json。名称含full_native只表示所选整条轨迹的native视图；不表示全量人口。

模型终态成功后才可导出；导出退出且通过完整产物合同、独立消费passed后才可建任务；任务独立终态passed后才预检。调度器轻量检查city/variant/task/view、100epoch/2600steps、manifest SHA、完整所选人口/覆盖、own model provenance、路径/命令/Git及前驱终态SHA；每个worker仍执行原组件的深度模型/数据/Git/SHA认证，不能由queue receipt替代。

完成receipt必须同时有本队列Popen子进程exit0、真实/proc中同output的进程消失、passed/completed产物及自身完整合同，记录manifest SHA和worker Git。每次消费receipt重新核对SHA/合同。进程仍存活时，即使JSON已completed也不放行。进程消失但run仍running、失败/取消/未知状态、其他历史attempt/部分输出、无receipt残留或非零退出，均停止整个新队列派发，保留现场，不自动重试。观察超时不作为终止证据。

## 人口、视图和方法

固定`stage234_pilot10_seed42_v1`：冻结TRAIN/VAL各自按SHA256(policy|city|split|traj_id)排序取floor(N/10)，canonical升序ID。Chengdu51653/2605，Porto51377/2422。全实验共享同城ID；原用户分区隔离保留，不宣称道路隔离。只缩trip数，不缩每条GPS；统计和归一化仅选中TRAIN。TEST没有任务入口。

full_native读取选中整trip，prefix80先取floor(4N/5)GPS再使用已完成独立FMM，开放尾块重新forward；匹配失败保留。静态路网/Node2Vec、原匹配和目的地独立labels按SHA复用；不复用全量训练RQ/code或旧任务answer。given_route只读旧公开desc；destination先完成prefix prompt再关联road标签，不读取endpoint坐标/全TRAIN类别支持。编码CPU1/FP32/batch1，2048行分片+尾；任务1024+尾，两split全部ID唯一覆盖。完整具体方法分别见`stage2_pilot10_model_source_protocol.md`、`stage2_pilot10_encoding_protocol.md`、`stage2_pilot10_task_corpus_protocol.md`、`stage2_pilot10_sft_protocol.md`。

E3-a仍原三层stride2点序列；E3-b为原8点块/n；E3-c按road occurrence分块/duration。RQ四层32/64/128/256、dim64，使用自己的10%模型冻结FP32；不把结构和token支持同时改变误称单一变量。编码和语料不执行GPS解码、不训练、不新增loss。归一化及输入percent-distance/dx/dy保持原模型语义，来源只选中TRAIN。CPU预检读取canonical选中TRAIN、两轮seed42+epoch完整排列/64有效batch尾批、真实监督token和全部shard边界；Ch1616/Po1606仅未来SFT更新预算。读取/校验固定Qwen3-1.7B文件SHA和tokenizer，不做1.7B forward或optimizer更新。

## 资源和不可变性

队列stdlib等待，不导入Torch、不申请CUDA。显式CUDA_VISIBLE_DEVICES=''，OMP/MKL/OPENBLAS/RAYON=1、TOKENIZERS_PARALLELISM=false，30秒轮询、最多1 CPU worker。独立singleton flock防同时开两队列；共享`artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock`在worker存活期间由父队列持有。启动前实际扫描/proc cwd/argv/ppid/start_ticks，未识别CPU进程保守阻塞；已声明物理GPU的已知pilot worker可与CPU工序并行。锁不能证明进程已停止。队列崩溃后实际子进程/历史attempt仍阻止重启派发；本实现不提供自动接管孤儿或恢复。共享CPU锁只对遵循协议的launcher原子生效，不声称能够限制旧独立verifier或人工启动。

启动前再检查clean Git、真实进程、依赖、所有attempt和共享CPU槽。先写不可变launch意图再Popen；spawn失败也保留，不重复。子进程启动后runtime/run或终态JSON已出现且真实argv确认前，不写tracked报告，避免Torch导入窗口clean-Git失败。运行中的现有训练/下游认证源码不修改。本队列锁定worker递归相对导入与源码清单引用的模块、vendor Python、pyproject.toml和uv.lock SHA；检测变化即停止派发。新增独立模块不改变这些来源。

没有已验证full resume。前99checkpoint只SHA/metadata、最终CPU状态tensor认证的边界不变；CUDA RNG只是字节格式。原训练未独立pin native-cache manifest的历史局限保留。独立编码消费不重新算encoder/RQ数值；任务终态是文本/token重建，不是FMM重算。相同epoch、cap或padding不代表同实际token/FLOPs/时间预算，公平协议和科学数值门槛仍待冻结。

## 12项差异表

| 方法组成 | 已实现pilot10 worker | 本次队列 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 固定10%整trip | 相同，不额外抽样 | 无 |
| 视图构造/覆盖 | 所选native；独立匹配prefix80/失败保留 | 同一显式视图依赖 | 无 |
| 输入特征/单位 | 原GPS/road语义；所选TRAIN归一化 | 不改变数值输入 | 无 |
| encoder/downsampling | 自己100epoch E3-a/b/c | 原worker冻结CPU前向 | 无 |
| token时间/空间支持 | A stride2×3；B8点/n；Croad/dur | 相同 | 无 |
| quantizer/codebook | RQ4层32/64/128/256、dim64 | 同一个自有10%模型 | 无 |
| decoder/时间锚点 | 编码/语料未执行解码 | 未执行GPS解码 | 无 |
| 初始化/冻结 | 原seed42训练终态、全冻结FP32 | 不训练/不warmstart；认证来源 | 无 |
| reconstruction/VQ loss | 此CPU阶段无训练loss | 不适用 | 无 |
| 新loss/权重 | 无 | 无 | 无 |
| 训练数据/超参数 | 所选TRAIN/VAL，CPU1，预检两轮/64 | 固定66工序单槽/30秒调度 | 仅编排 |
| 评估对齐/指标 | 全ID/SHA/语法/文本token终态 | 退出证据+严格合同+receipt | 加编排认证，无质量指标 |

## 命令与测试

提交后，在权威4090s运行（output必须不存在）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
uv run --frozen python -m htp_reproduction.queue_stage2_pilot10_cpu \
 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt1/runtime
```

组件测试验证66唯一DAG/路径、所有worker真实argparse、无Torch等待import及源码清单闭包；合成完整合同与篡改/早期/错误人口拒绝；真实临时/proc格式、flock竞争与短子进程生命周期、实际argv消失后receipt、失败/spawn残留/dirty Git阻塞；两task真实随机原RQ+Qwen tokenizer的3合成trip writer/独立终态被队列合同消费。上游100epoch模型/城市人口/FMM/Git认证由显式夹具替代；合成manifest不是实际生产终态。首轮发现源码清单引用未直接导入的E5 I/O模块缺漏，已扩大锁定清单后重测；没有生产attempt因此改变。

队列启动仅意味着等待已接管。实际66个worker均须各自满足依赖后才记录启动；组件和空等待队列不新增实验卡。后续GPU工程/完整两轮10% SFT/CPU SFT终态/VAL raw和GPS调度仍需独立实现，不以本队列覆盖阶段三四或原7任务/固定总步数混合。
