# Porto全量RQ运行中

快照UTC 2026-11-13T11:50:17.208413+00:00。实际训练Git f158318273cb2add6c187bb2765ca314930c9138；上游66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75。seed42；TRAIN513770/VAL24223/TEST59778；4卡每rank512，有效batch2048，100epoch/25100次更新。

已完成41/100epoch、10291/25100更新。训练worker4167399–4167402现场核实存活，日志推进中；未重启。当前last_epoch：

```json
{
  "epoch": 41,
  "optimizer_steps": 10291,
  "loss": 0.7112163885299903,
  "recon_loss": 0.6440571214692051,
  "quant_loss": 0.06715926678992244,
  "percent_loss": 0.13465875513347023,
  "dxy_loss": 0.5093983670332992,
  "samples_with_ddp_tail_padding": 514048,
  "epoch_seconds": 140.65462871827185,
  "lr": 6.890576474687264e-05
}
```

这只是训练日志，不是生成质量或Table1结果。具体方法沿用docs/protocol.md，无模型/损失/预算变化；完整来源SHA、配置与命令见同名JSON。正式训练未完成，不提前加入终态看板（当前175条）。

启动：

```bash
uv run --frozen accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision bf16 --main_process_port 29672 --num_cpu_threads_per_process 4 -m htp_reproduction.train_stage1 --city porto --exp-name htp_porto_full_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2
```

输出/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42；日志/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_porto_full_seed42.log；恢复目录/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42/recovery/epoch_041，恢复执行未实测。

GPU0–3运行Porto；Chengdu单卡SFT和后续链仍等待空闲卡。每15分钟监控保持ACTIVE。首次SSH超时后原host限定重试恢复，未修改VPN或任何作业。
