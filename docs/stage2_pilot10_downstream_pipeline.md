# Pilot10 SFT / selected VAL 下游调度

仅为已有worker新增独立调度，不修改运行中CPU队列、训练/编码/来源认证或任何已pin模块。固定2城×3变体×2任务：given_route每组6阶段（GPU工程→GPU两轮SFT→CPU SFT终态→GPU VAL raw→CPU GPS解码→CPU质量评价），destination每组5阶段（相同前4步→CPU目的地评价），总66新ID：36GPU、30CPU。原CPU66阶段继续独立拥有模型终态/两个view编码/独立消费/task/任务终态/SFT预检。没有重复入口、TEST、全数据、自动重试或resume。

## 方法和前置认证

按城市共享原TRAIN/VAL内部固定seed42整trip10%ID，Ch51653/2605、Po51377/2422，原用户隔离；每trip所有GPS保持不变。每个模型都必须自己的100epoch10%权重，Ch/PoE3-c tokenizer attempt2、a/b attempt1，ChE3-c模型终态attempt2由原CPU恢复队列所有，其余按原ID。

工程阶段仅在原CPU队列对应模型终态、编码、编码消费、task、任务终态和预检六个成功receipt全部存在且实际worker退出后就绪，任何失败/孤儿/部分或其他attempt停止。不能将completed JSON直接升级为receipt。所有真实worker保持cwd=权威ROOT；此控制器及其uv父进程从其独立artifacts/queues/queueID目录启动，python随后cwd=runtime。控制器仅stdlib，不加载Torch；运行中原CPU队列无需改源码，仍能看见所有ROOT实际worker。新监控扫描两个控制器cwd，记录argv/cwd/ppid/start_ticks。此布局与共享锁配合，不声称锁能原子管制未使用协议的旧人工进程。

SFT沿已有协议：canonical选中ID排序后torch CPU randperm(seed42+epoch)两轮全排列；micro2/有效64/累积32、尾批5或49保留；未来Ch1616/Po1606更新。Qwen3-1.7B冻结BF16基座，LoRA与新增token行FP32，r16/alpha32/dropout.05，q/k/v/o/gate/up/down proj，非重入梯度检查点。AdamW lr5e-4、wd1e-4、betas(.9,.999)、eps1e-8、clip1、5%warmup、linear。L=sum(answer+EOS token cross entropy)/该整update实际监督token数；无额外loss。工程取64最长context和64最长target两逻辑更新，step1回放形成3物理更新；通过后两轮SFT重新seed42初始化，不继承工程权重。

CPU终态使用原独立worker重读实际canonicalID日志/监督token分母/LR/尾批/checkpoint SHA、final adapter=epoch2，真实CPU1.7B固定架构、optimizer、完整tokenizer语义、FP32adapter和合成forward/cache；通过receipt后才放行推理。前期checkpoint只SHA/metadata、CUDA RNG仅字节结构；无full resume。

VAL raw只用固定2605或2422请求，batch16/尾批保留/seed42原采样参数。generation cap由两城×三变体选中TRAIN真实tokenizer长度统一256取整，生产尚未审计时不预设1024；相同cap和epoch不等于相同实际token预算。destination为原next-token分类。原始1024+尾分片和错误/cap全部保留。GPS解码CPU1 FP32batch1只用自己10%RQ与选中TRAIN归一化，时间/点数仅来自emitted stride/n/dur与公开cadence，不用参考修复。decode实际消费独立raw reader；两个评分worker实际消费raw/decoded独立reader并保留完整请求分母。仅评分读取选中VAL标签/参考；目的地未见road支持只算选中TRAIN。HTP8/PR-W米/物理时间类别、全失败空间null等沿既有worker。reader不独立重放logits/decoder数值，结果只能用于小样本探索，公平预算/正式科学gate另做。

## 调度资源和停止语义

每30秒检查，最多本队列1GPU worker与1CPU worker并发。CPU与原CPU队列共享artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock，保持至child退出并真实argv消失；实际未知CPU进程阻止CPU派发。GPU只用mem≤100MiB且util≤1%，真实argv声明GPU即预留，共享逐GPUflock；持锁复查idle与argv后才记launch intent。shell管道门闩在持锁期间启动且argv明确最终--gpu/--output，只有父进程释放启动锁后才发送GO，随后exec uv。已有worker再次获取相同锁、加载前和CUDA前复查idle，避免worker与启动器争抢同一锁。门闩不是GPU数值验证。

所有历史attempt或残留禁止自动派发；唯一例外仅由原恢复CPU队列持有的5SHA审阅失败，并未扩大给新队列。每步成功receipt同时要求child exit0、argv消失、完整同源终态合同、worker Git与launch一致、源码hash等于队列pin；record是队列合同核验，深度模型/数据认证仍在worker。任一新失败、未知终态、损坏或缺失已认证文件、源码变更停止派发。已经启动的其他worker不被擅自杀死，退出后需人工证据审阅，不可直接重开队列“续跑”。

## 命令

先Git提交；只创建独立queue父目录，runtime必须不存在。启动cwd为queue父目录：

    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --project /workspace/guozuyu/HTP-full-reproduction-20261113 --frozen python -m htp_reproduction.queue_stage2_pilot10_downstream --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/queue_stage2_pilot10_downstream_20261114_attempt1/runtime

任务清单、每个完整worker命令（包括任务终态与SFT终态的独立参数）、Git、配置、环境和pid持久化在runtime/state.json及每个新ID/launch.json；不允许用户任意job或缩水预算CLI。

## 12项差异（相对现有10% worker）

|方法组成|原worker|本次调度|变化|
|---|---|---|---|
|样本物理单元|同城固定10%整trip|相同|无|
|视图构造与覆盖范围|native/prefix80与canonicalID|相同|无|
|输入特征与单位|原token/GPS/秒、选中TRAIN统计|相同|无|
|encoder/downsampling|各自100epoch E3-a/b/c|相同|无|
|token时间/空间支持|原各变体支持|相同|无|
|quantizer/codebook|原4层RQ32/64/128/256 dim64|相同|无|
|decoder与时间锚点|emitted支持与公开cadence|相同|无|
|初始化与冻结|freshseed42 base/LoRA/token行，RQ冻结|相同；工程权重不warmstart|无|
|reconstruction/VQ loss|RQ已完成；SFT监督CE|相同|无|
|新增loss与权重|无|无|不适用|
|训练数据与超参数|选中TRAIN两轮，2/64等|相同|无|
|评估对齐与指标|完整selectedVAL保留失败，原reader/scorer|成功receipt依赖/共享资源/启动门闩|仅工程调度|

## 验证范围

tests/test_queue_stage2_pilot10_downstream.py验证66唯一新ID/36GPU30CPU、所有真实worker CLI解析、来源闭包且等待不importTorch、全部66合成终态合同及篡改拒绝、错误来源/旧full来源/不完整人口拒绝、真实/proc结构、CPU共享flock、GPU门闩真实短子进程获取释放后的锁、GPU阈值/实际argv预留、失败spawn持久化intent、脏Git等待、缺失receipt引用文件停止。tiny-Qwen65行两轮64+1真实保存与CPUterminal、17行两任务真实预测writer/reader被队列合同消费；生产RQ/城市计数/上游1.7B/Git认证仍为明确fixture，无CUDA生产训练/VAL结果。监控同时修复“--tokenizer引用误当训练--output存活”定位，训练liveness不再包含编码消费者。

验证命令（空CUDA可见性、OMP/MKL/OPENBLAS=1）：`uv run --frozen pytest -q tests/test_queue_stage2_pilot10_downstream.py tests/test_queue_stage2_pilot10_cpu_recovery.py tests/test_stage2_pilot10_sft.py tests/test_stage2_pilot10_sft_source.py tests/test_stage2_pilot10_inference.py tests/test_stage2_pilot10_generation.py`。最终166通过/36.56秒，14条既有Transformer优化提示；CLI `--help` 通过。首轮165通过后新增缺失凭据引用文件拒绝测试；此前开发夹具与语法问题均在生产启动前处理，无生产attempt变化。
