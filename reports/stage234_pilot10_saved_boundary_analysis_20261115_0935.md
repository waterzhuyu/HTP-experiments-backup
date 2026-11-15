# pilot10 已保存边界CPU方程分析：实际启动与完成

## 单次分析已完成并退出
<date start="2026-11-15" start-time="09:35" time-zone="Asia/Shanghai" /> 终态覆盖下方启动快照：worker实际09:31:32.137782—09:32:53.350563+08，81.21279472485185秒，analysis_completed/exit0；四个wrapper/worker进程均已退出。独立复核86来源SHA、4源码current+producerGit与3结果SHA通过，CPU槽已释放。run SHA `be509563e11b5063e4cde9a1d9dbebeb8868fa46aadc3f6c6bbd2d10403a340a`，completion receipt SHA `48b3c18b2fbeca02e35637f9bcb6bbdeeb228be1be2a13bd1d763eb4bce9f43d`。仅8边界PT被分析，0模型构建/forward/optimizer.step/GPU小时，无新训练样本。

每路径393个张量、99,401,728元素。用已保存CUDA norm作CPU FP32缩放，两路径均与实际postclip逐值exact。CPU float64 norm分别57.618327727369845/57.62022597163675；记录CUDA norm减去CPU参考为−3.447584688842653e-6/+1.842083953818019e-6。float64 norm缩放的postclip最大残差7.079603042692284e-9/1.1572526659175963e-8，均0超描述阈值。

| 方程参考残差maxabs | continuous | restored |
| --- | --- | --- |
| AdamW参数p | 3.743453713678235e-9 | 3.768663242587067e-9 |
| 一阶矩m | 1.1175870923141318e-9 | 1.1175870853752379e-9 |
| 二阶矩v | 4.9106096250937925e-12 | 1.100860553973973e-11 |

两条before_optimizer全exact；各自postclip梯度代入共同初态，预测restored−continuous差与实际差的残差maxabs：参数7.301266466419598e-9，m 2.2351741776893697e-9，v 6.097995914645937e-12；参数差残差maxratio .003650633178700687。所有方程/配对393张量均0超描述阈值，但多数FP64参考非bitwise exact；详尽元素数/L2/非exact计数保存在远端三JSON，汇总在 `reports/stage234_pilot10_saved_boundary_analysis_20261115_0935.json/md`。

结论限定：给定保存的共同初态和各自postclip梯度，独立方程所得更新差与实际更新差非常接近；结合既有首micro_backward:0梯度差异，下一步优先检查clip之前的activation/forward/backward路径。没有重跑CUDA归约或AdamW，不证明其独立数值等价、第一因果算子或原失败根因。配对差值容差不替代adapter gate；原26张量9632元素失配事实不变，rootcause/release/SFT=false。该ID已完成禁止重跑；旧microtrace/诊断/CPU审计和失败SFT队列均不恢复。

## 09:31启动观测（历史，已被上方终态覆盖）
<date start="2026-11-15" start-time="09:31" time-zone="Asia/Shanghai" /> worker开始09:31:32.137782+08，当前running，尚无分析结果。唯一ID `stage2_chengdu_e3c_pilot10_saved_boundary_cpu_analysis_seed42_attempt1`。先提交独立review，再执行；producer Git `5b7c813774092d8604ac196f6322899a6efd0541`，实现 `a6c71430004dd6b5a096aa02baa1d39b52a383eb`；review SHA `5e0dfa78216c2aa1a345b212e21d71631208cb42884efc431612cd09fd6ccde1`。

CPU88在0launch/0receipt、全部88历史为空，八E5训练健康且源模型未完成时交接。共享CPUslot非阻塞复核、可见完整argv的pipe子进程，释放启动锁后才导入worker；worker公开持有同一CPUslot。ROOTcwd，空CUDA，OMP/MKL/OPENBLAS/torch=1。真实wrapper uv2614440/python2614443及worker uv2614444/python2614447、父进程/startticks/实际--output已核。机械证据在 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3c_pilot10_saved_boundary_cpu_analysis_seed42_attempt1`，worker.log/exit.json保留原/tmp symlink。没有新自动queue，不能复跑此ID。

## 只读对象与计算
来源是已完成的 <mention url="https://app.notion.com/p/418c24a261be813b8f76f942c3c070eb"/>。源run SHA `5351f371ebbc0b8501c9125fb861eebf007c9930c8e32ffe6590000308dd25be`，exit0 receipt SHA `a8ffb4305b2289865aaee1d61162d89c070aaa42c5f163b6073081c89552bb3f`。完整52producer源码current+Git、22证据SHA、原failed3来源和停止审计冻结文件、实际producer退出均绑定；worker重新认证。仅两个step2各4边界共8PT以CPU weights_only+mmap加载，其他checkpoint/state仅SHA。未重新读取GPS/任务人口，不构造Qwen/RQ，不forward或optimizer.step；原数据/大张量仅远端。

CPU float64分块65536元素计算全局norm、min(1,1/(norm+1e-6))缩放；另用已保存CUDA norm作CPU FP32缩放。按实际name→group/position/slot映射计算AdamW m/v/p独立方程，β=.9/.999、eps1e-8、wd1e-4、step1→2及保存lr；要求两个before_optimizer exact，再比较各自postclip梯度代入共同初态所得的预测restored−continuous差与实际差。

指标：元素数、非exact数、超阈值数、maxabs、float64误差L2、maxratio；系数rtol2e-4/atol2e-6不改。用于差值的阈值仅描述性，不替代原adapter gate。CPU FP64/FP32计算顺序不同于CUDA；残差大小都不证明kernel错误、独立CUDA等价、首个因果算子或原根因。所有release/rootcause=false，无resume、SFT/VAL释放、正式质量或公平预算结论。

## 十二项方法差异

| 方法组成 | 已完成microtrace | 本独立分析 | 变化 |
|---|---|---|---|
| 样本物理单元 | 固定10% Ch TRAIN51653中最长context64/target64，重叠49、唯一79trip | 不重新读取样本；只读两条step2各64trip的已保存边界，ID与监督分母认证 | 无新人口或采样 |
| 视图覆盖 | 自己100epoch10%E3-c native/given_route来源、原完整点 | 不构建新view、不重编码；保持来源SHA链 | 仅读边界 |
| 输入特征/单位 | 原Qwen token/labels、FP32梯度及参数/槽 | 已保存FP32梯度/参数/槽、step/lr、原CUDA norm；无坐标/时间新统计 | CPU数值参考 |
| encoder/downsampling | 原Qwen1.7B/LoRA反向；RQ只作为任务来源 | 不构造或forward encoder/Qwen/RQ | 无新模型执行 |
| token支持 | 原duration/codes语法、answer+EOS、整update监督token归一化 | 仅绑定已存ID/token分母；不声称原人口重新认证 | 无token预算比较 |
| quantizer/codebook | 原E3-c 4RQ32/64/128/256 | 不加载或更新量化器 | 不适用 |
| decoder/GPS锚点 | 仅监督工程，无GPS生成 | 无LLM/GPS解码或VAL评价 | 不适用 |
| 初始化/冻结 | freshseed42，本诊断自己的step1恢复，BF16 base/FP32可训练参数 | 不初始化或restore模型/RNG；只读本已完成microtrace边界 | 无resume |
| reconstruction/VQ loss | 不优化RQ，原SFT answer-only CE | 不计算loss/反向 | 不适用 |
| 新增loss/权重 | 无新增loss | 独立clip/AdamW方程仅分析，不写回参数 | 非训练目标 |
| 数据/超参数 | 两逻辑三物理更新，原clip1/AdamW/warmup，threads2 GPU | 空CUDA CPU1，块65536，0模型/forward/optimizer.step；β/eps/wd/lr由完整边界校验 | 精度/计算顺序改变须明确 |
| 对齐/指标 | 逐micro摘要及4个边界比较、原adapter/loss gate | 同name/slot/element配对；CPU方程残差与配对差值残差、原系数描述性统计 | 不替代原gate/因果定位 |




## 命令与验证边界
```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.analyze_pilot10_sft_saved_boundaries --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_saved_boundary_analysis_review_20261115.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_saved_boundary_cpu_analysis_seed42_attempt1
```
配置 `/workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_saved_boundary_analysis_review_20261115.json`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_saved_boundary_cpu_analysis_seed42_attempt1`；方法 `docs/stage2_pilot10_saved_boundary_analysis_protocol.md`。组件此前128项CPU测试22.25秒通过，无warnings；真实tinyQwen/小AdamW和合成来源测试不是本次生产分析结果。本次为独立工程取证，不是重跑已完成microtrace/旧GPU诊断/CPU checkpoint审计或原失败SFT。原失败队列仍停止1launch0receipt；TEST封存。

## 运行环境与监控

八E5训练继续，GPU0–7真实预留、0idle；source30 current/producerGit与最新checkpointSHA均通过，仅SHA无tensor重载/resume。CPU88真实waiting0launch0receipt、94pin与88空history通过。六E3与CPU66均完成退出，旧SFT下游失败停止1/0不恢复。

- chengdu road_only：epoch48/100，updates1255/2600，GPU0，snapshot 2026-11-15T01:34:13.337339+00:00。
- porto road_only：epoch45/100，updates1190/2600，GPU1，snapshot 2026-11-15T01:34:13.337339+00:00。
- chengdu rule_gap0s：epoch40/100，updates1045/2600，GPU2，snapshot 2026-11-15T01:34:13.337339+00:00。
- porto rule_gap0s：epoch42/100，updates1105/2600，GPU3，snapshot 2026-11-15T01:34:13.337339+00:00。
- chengdu rule_gap15s：epoch36/100，updates936/2600，GPU4，snapshot 2026-11-15T01:34:13.337339+00:00。
- porto rule_gap15s：epoch38/100，updates995/2600，GPU5，snapshot 2026-11-15T01:34:13.337339+00:00。
- chengdu rule_gap30s：epoch31/100，updates806/2600，GPU6，snapshot 2026-11-15T01:34:13.337339+00:00。
- porto rule_gap30s：epoch31/100，updates806/2600，GPU7，snapshot 2026-11-15T01:34:13.337339+00:00。

看板分页100+16运行、18组，134唯一ID，102完成/5失败/1政策取消/8运行；engineering106/pilot10运行93，has_more=false。来源86SHA/4源码/3结果独立复核见receipt；原输入和张量仅远端。报告记录Git基础5b7c813774092d8604ac196f6322899a6efd0541，实际报告提交另记Git历史。
