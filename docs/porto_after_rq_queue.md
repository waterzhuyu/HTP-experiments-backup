# Porto完整RQ后的自动链路

queue_porto_after_rq是独立等待进程；不重启现有queue_porto或活跃RQ。只在run与launcher均成功、Porto完整TRAIN513770、100epoch、25100更新、world4/global2048、seed42通过后继续。CPU verify_stage1核对最终权重、来源SHA、优化器及恢复文件；已有检查必须passed且checkpoint SHA匹配。恢复执行仍未实测。

后续顺序：一张空闲卡FP32/batch512完整语料（513770/24223/59778）→CPU全TRAIN文本长度逐ID检查，与既有max876审计一致→CPU原样复制各分区前64个trip的工程文本→一张空闲卡真实Qwen3-1.7B两步工程SFT（micro2/accum32/global64、pad876）→一张空闲卡完整513770TRAIN、2epoch/16056更新SFT（动态padding、每500步checkpoint、最多3份）→CPU合并→一张空闲卡完整59778TEST生成→CPU FP32/batch64 GPS解码→CPU原8指标和Table1/覆盖率检查。全部seed42，不降正式预算。

Porto工程语料使用已完成100epoch RQ，和Chengdu已有两步RQ工程语料的来源不同。切片精确定义及12项差异表见corpus_subset_method.md；SFT、merge、generation、decode/evaluate的全部结构/输入/损失/初始化/采样/单位/对齐规则和方法差异表沿用downstream_method.md。Porto相关差异是city数据/词表/cadence15秒、完整TRAIN513770/TEST59778及maxcontext876；模型、目标和global64/2epoch不变。SFT仍是BF16 frozenbase+LoRA16/alpha32/drop.05+newtoken行，CE权重1，无新方法loss。生成batch16/maxnew256/temperature.7、继承do_sample/topk20/topp.95；不修复、不重采样，不以TEST调参。GPS解码与原指标保留官方语义。队列完成与数值/覆盖gate分开，不提前认定复现或H1–H4通过。

状态artifacts/queues/porto_after_rq.json；下游调用同一进程内queue_chengdu_downstream.main('porto')，额外状态porto_downstream.json，不需要第二个Porto下游进程。Chengdu默认路径/预算不变，活跃Chengdu队列无需重启。SFT工程/正式端口29693/29694，生成29695。精确命令和Git逐阶段记录，CPU命令使用uv run --frozen、CUDA_VISIBLE_DEVICES空、OMP/MKL4；context tokenizer RAYON4，其余TOKENIZERS_PARALLELISM false。

每30秒检测依赖和空闲条件；mem≤100MiB/util≤1%，GPU launcher逐卡flock及启动前复查。瞬时空闲不代表机器级独占。本队列不分配忙卡、不终止其他任务。已有running/failed/未知目录或残留launch/log需要人工证据核验，自动流程停止、不覆盖；仅未产生任何attempt文件的资源preflight允许重试。新工程失败必须保留原产物、修改Git提交后新ID/attempt重试。

工程gate：2steps/world1/global64、finite positive loss、抽查新词参数确实更新、两项token归一化标志true、最大上下文876、seed42、TRAIN64、launcher0及六项SFT来源SHA保持。正式gate额外检查完整行数、2epoch/16056updates/max_steps−1及非smoke语料。CPU/GPU子程序异常保留日志和launch记录供heartbeat审计。无自动Notion凭空标记，终态须由agent核验真实产物、去重后入看板。
