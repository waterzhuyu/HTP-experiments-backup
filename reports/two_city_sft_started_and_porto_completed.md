# Porto四项完成与两城全量SFT启动

核验时间：2026-11-13T15:17:21.694175+00:00（UTC）。本页是已发生的阶段变化记录，不是新的假设实验。

Porto完整RQ已完成100epoch/25100更新，TRAIN513770，seed42，Git f158318273cb2add6c187bb2765ca314930c9138。loss0.6310827692，recon0.5434277430，quant0.0876550261，15.827179GPU小时。620有限tensor/15冻结SHA/完整epoch历史与恢复副本已核验；未执行恢复训练。

完整语料513770/24223/59778，6项token/parquet SHA及全分区ID相等；TRAIN PPL30.0661/61.9387/122.3399/232.5349，全部码字命中。全部TRAIN上下文及答案长度0/0差异，max876。CPU前64行切片逐列恒等；真实1.7B单卡2步检查loss19.579319、peak7620.5835MiB、新词抽查更新，11adapter文件/396有限tensor通过。后3项Git87415f7f5b778d6816873b15a83b51865d79cf14。工程检查不是生成质量或正式假设结论。

四个终态实验已按唯一ID加入Notion，看板180条/180个唯一ID。详细方法、12项变化表、实际命令/配置、split/seed、输出与SHA在各run报告。

- `htp_porto_full_seed42`：[Notion](https://app.notion.com/p/417c24a261be81888649f77adf2f45ff)；`reports/htp_porto_full_seed42.md`；`reports/results/htp_porto_full_seed42.json`。
- `htp_porto_full_corpus_seed42`：[Notion](https://app.notion.com/p/417c24a261be81bfaa91cac692f78ee7)；`reports/htp_porto_full_corpus_seed42.md`；`reports/results/htp_porto_full_corpus_seed42.json`。
- `htp_porto_corpus64_fullrq_cpu_seed42`：[Notion](https://app.notion.com/p/417c24a261be81f98a85d82c5c250aaa)；`reports/htp_porto_corpus64_fullrq_cpu_seed42.md`；`reports/results/htp_porto_corpus64_fullrq_cpu_seed42.json`。
- `htp_porto_sft_smoke64_1gpu_seed42`：[Notion](https://app.notion.com/p/417c24a261be81b18da4e0862da47fb1)；`reports/htp_porto_sft_smoke64_1gpu_seed42.md`；`reports/results/htp_porto_sft_smoke64_1gpu_seed42.json`。

## 两城正式SFT

chengdu：running，GPU0，worker[152125]；516534条TRAIN，2epoch，micro2×accum32/global64，seed42。快照240/16142步，last_log={'loss': 2.2974, 'grad_norm': 0.44901737570762634, 'learning_rate': 0.0001478960396039604, 'epoch': 0.029736667866974875}。开始UTC2026-11-13T14:09:51.367811+00:00，实际Git87415f7f5b778d6816873b15a83b51865d79cf14。启动前该卡1MiB/0util，6个源码SHA仍一致。

```sh
uv run --frozen torchrun --nnodes 1 --nproc_per_node 1 --master_addr 127.0.0.1 --master_port 29684 -m htp_reproduction.train_stage2 --experiment-id htp_chengdu_full_sft_1gpu_seed42 --tokenizer-run artifacts/runs/chengdu/htp_chengdu_full_seed42 --corpus artifacts/corpus/htp_chengdu_full_corpus_seed42 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --microbatch 2 --smoke-steps 0 --checkpoint-steps 500 --seed 42 --expected-world-size 1
```

配置`/workspace/guozuyu/HTP-full-reproduction-20261113/configs/sft_chengdu_full_1gpu_seed42.json`，SHA`70922a5019a6ca9013f9ade72c9e8d825a2bfe5199a8a5de3423eebbf2be7e92`；run/output `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/sft/htp_chengdu_full_sft_1gpu_seed42`；日志`/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_chengdu_full_sft_1gpu_seed42__initial1gpu.log`。

porto：running，GPU2，worker[167450]；513770条TRAIN，2epoch，micro2×accum32/global64，seed42。快照170/16056步，last_log={'loss': 2.8597, 'grad_norm': 0.46399933099746704, 'learning_rate': 0.00010523038605230386, 'epoch': 0.02117679117114662}。开始UTC2026-11-13T14:27:01.136691+00:00，实际Git87415f7f5b778d6816873b15a83b51865d79cf14。启动前该卡1MiB/0util，6个源码SHA仍一致。

```sh
uv run --frozen torchrun --nnodes 1 --nproc_per_node 1 --master_addr 127.0.0.1 --master_port 29694 -m htp_reproduction.train_stage2 --experiment-id htp_porto_full_sft_1gpu_seed42 --tokenizer-run artifacts/runs/porto/htp_porto_full_seed42 --corpus artifacts/corpus/htp_porto_full_corpus_seed42 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --microbatch 2 --smoke-steps 0 --checkpoint-steps 500 --seed 42 --expected-world-size 1
```

配置`/workspace/guozuyu/HTP-full-reproduction-20261113/configs/sft_porto_full_1gpu_seed42.json`，SHA`f10ccff957beed93857211ca02b04189b5ba9bc8ea614b2377d901553b98f68e`；run/output `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/sft/htp_porto_full_sft_1gpu_seed42`；日志`/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_porto_full_sft_1gpu_seed42__initial1gpu.log`。

完整SFT具体方法沿用 `docs/downstream_method.md`：native整trip文本，无新视图；冻结100epoch RQ的四层tuple及长度bits；Qwen3-1.7B BF16冻结基座，LoRA16/alpha32/dropout.05七类投影及新token行训练，输入/输出绑定。答案CE权重1，prompt/padding mask=-100；无RQ/VQ/额外loss。AdamW lr5e-4/wd1e-4/betas.9/.999/eps1e-8，linear/warmup.05/clip1，非reentrant gradient checkpoint、ZeRO2 CPUoffload。动态padding，不截断，最后不足累积组按实际监督token归一化；每500步保存、保留3份，无TEST选模或earlystop。完整方法变化表见同方法文档；本观察不改变任何模型、loss、超参或数据。原4卡16×1改为1卡2×32维持global64，但RNG/归约不逐位等价。

## 资源和队列解释

snapshot显示0/8空闲。PortoGPU2在本任务通过空闲检查启动后被外部PID169662加入（22:29:01 Asia/Shanghai）；本任务未终止任何外部作业，未在忙卡启动新实验。双方仍活跃，SFT日志持续推进。共享服务器实测每步约13–15秒，粗估两城还需约59–64小时，负载变化会影响，非独占吞吐承诺。

`queue_porto`完成exit0后正常退出，不应修复或重启；`queue_single_sft`和`queue_porto_after_rq`等待已启动训练子进程返回，状态launching不表示卡死；`queue_chengdu_downstream`等待完整Chengdu SFT成功。共3个队列进程仍在，Porto后续下游将在afterRQ同进程运行，不另启重复队列。现有队列接管后续CPU合并、等待单张空闲GPU完整TEST生成（Ch60288/Po59778）、CPU解码/评测。15分钟heartbeat保持ACTIVE。

全量SFT和Table1尚未完成；已完成的是RQ训练、语料与工程前置。正式H1–H4尚未开始，H1合成组件检查不能代替正式假设证据。前缀/奇偶点接口准备本次让位于实际阶段归档，未新写或运行视图实验。
