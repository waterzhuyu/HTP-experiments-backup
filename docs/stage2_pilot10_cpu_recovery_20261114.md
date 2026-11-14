# Pilot10 CPU终态路径修复与显式接管

原CPU队列 attempt1 已因 Chengdu E3-c tokenizer terminal attempt1 的 exit1 停止，真实进程已退出；其输出、launch、日志与停机state全部保留，5文件SHA冻结在 configs/stage2_pilot10_cpu_recovery_20261114.json。失败为工程来源路径比较错误，不是模型无效或训练失败。

训练生产记录的 Evidence.check 使用 Path.resolve() 作为来源key；population manifest则保留 artifacts/data_v2/chengdu/traj.parquet 的软链接写法，其目标是 /workspace/guozuyu/htp_data/traj_data/chengdu/traj.parquet。实际目标SHA与训练保存一致，完整producer data_source inventory和当前Evidence也完全相等。只在model source的population子集检查中用同样Path.resolve()进行key查询，未删除任何检查。错误目标、缺失key、错误SHA仍拒绝；不改原population、训练记录/checkpoint或正在运行的训练源码。该checker修改时没有存活下游worker或passed生产下游来源。

新增独立 queue_stage2_pilot10_cpu_recovery 模块，旧queue文件保持不变。固定66阶段不变；仅Chengdu E3-c model terminal指定attempt2，依赖显式指向新ID。历史排除只允许被review config逐字SHA冻结的旧失败输出与worker目录，任何其他历史、修改旧证据、老进程真实argv残留、新失败均停止派发；没有通用自动重试或resume。与旧队列使用相同singleton和CPU slot flock，真实cwd/argv/父进程/start ticks复查，CPU1线程/空CUDA，每30秒调度；只有通过自己的完整100epoch终态后才能编码。GPU工程/SFT/VAL调度仍不在此队列范围。

命令（修复Git提交后实际运行；worker由队列派发）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage2_pilot10_cpu_recovery --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt2/runtime
```

模型terminal读取固定ChTRAIN51653/VAL2605 manifest，重放ID与选中TRAIN归一化；完整100checkpoint SHA/epoch唯一覆盖/各层hit分母，最终model=epoch100，原seed42构造、CPU FP32精确加载/optimizer/LR/RNG验证。无训练更新、无GPS生成、无VAL/LLM质量评价；前99checkpoint只SHA/metadata，CUDA RNG仅字节结构，不能证明resume。历史native-cache manifest未单独pin的局限保留。

|方法组成|原核验/CPU队列|本次|是否变化|
|---|---|---|---|
|样本物理单元|固定10%整trip|相同|否|
|视图构造与覆盖范围|TRAIN/VAL共用ID，native/prefix80|相同|否|
|输入特征与单位|原GPS/秒/进度增量，选中TRAIN normalization|相同|否|
|encoder/downsampling|各自E3-a/b/c原架构|相同|否|
|token时间/空间支持|对应各自变体|相同|否|
|quantizer/codebook|4层32/64/128/256，dim64|相同|否|
|decoder与时间锚点|本核验不生成GPS|相同|否|
|初始化与冻结|加载自己100epoch模型，返回冻结FP32 CPU|相同|否|
|reconstruction/VQ loss|本核验不优化loss|不适用；不改变训练loss|否|
|新增loss与权重|无|无|否|
|训练数据与超参数|100epoch/2600updates/seed42|相同；不重训|否|
|评估对齐与指标|全部SHA/终态合同|仅路径key canonicalize；显式失败历史接管|工程修复|

测试使用3条合成人口与真实原架构CPU单更新，100epoch metadata为夹具；新增实际symlink成功/错误目标/错误SHA拒绝，旧checkpoint损坏检查仍在；调度测试验证仅一个新attempt/精确历史排除/未知历史及真实旧argv拒绝。不能把组件测试当生产终态或科学结论。全部生产终态和后续事件另记 reports/stage234_pilot10_transition_20261114_1711.json/md。

验证命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage2_pilot10_model_source.py tests/test_queue_stage2_pilot10_cpu_recovery.py tests/test_queue_stage2_pilot10_cpu.py tests/test_stage2_pilot10_encoding.py tests/test_stage2_pilot10_task_corpus.py tests/test_stage2_pilot10_sft.py`。182passed/82.54秒/7条原Transformer提示；新queue CLI帮助通过。首轮79passed/3failed26.02秒为新增fixture局部变量original与模型输出同名冲突，已改为raw_target；未发生新生产attempt。提交前实际/proc核验旧CPU队列和旧verifier均退出，只有原tokenizer队列和Porto训练；原训练14项pin全部未变，新队列66目标未出现任何非审阅历史。
