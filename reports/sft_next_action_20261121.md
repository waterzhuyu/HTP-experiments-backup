# SFT 后续执行条件与入口

本轮没有启动或恢复GPU训练。4090s八张GPU均有其他用户进程；E5 CPU评价持有共享CPU槽。原Chengdu E3-c pilot10 SFT工程失败是保存/恢复后的adapter/token参数回放差异，不是已经完成的SFT质量结果。原队列和失败checkpoint保留。

已检查既有激活诊断review的55个源码SHA，全部一致；review SHA为c917a40d190021211842743a051c751931b41a36ff2b88d0eabe016be431e9a7。指定诊断输出仍不存在，未派发。当前模型与训练依赖不变；新增E5评价模块不在该55文件闭包中。

下一步是在一张GPU真正空闲且CPU槽释放后，按既有review仅启动一次独立激活诊断。以下GPU编号仅为占位，必须替换为现场确认空闲的编号；入口自身还会重新检查GPU占用、共享锁、干净Git、源SHA、前序证据与输出唯一性。

```sh
ssh 4090s
cd /workspace/guozuyu/HTP-full-reproduction-20261113
uv sync --frozen
git status --short
nvidia-smi
CUDA_VISIBLE_DEVICES=GPU_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_activation \
  --review configs/stage2_pilot10_sft_activation_review_20261115.json \
  --failed-run artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 \
  --gpu GPU_ID \
  --output artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_activation_diagnostic_seed42_attempt1
```

诊断定位第一处forward/backward分歧；完成诊断不等于自动放行SFT。先解决数值问题，再完成E3-a/b/c两城SFT与VAL生成/目的地评价，确定阶段二结论；之后按Notion方案推进其余阶段三模块与阶段四统一多任务。所有后续实验继续固定10%整trip TRAIN/VAL、seed42，TEST封存。

本轮E5只评价各自既有100epoch模型的oracle支持原点重建与target token率，没有正式LLM生成、理解任务、TEST、跨seed显著性或全量数据结论。未创建GPU自动重试/自动放行任务。
