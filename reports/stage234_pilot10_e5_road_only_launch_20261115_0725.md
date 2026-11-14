### 两城E5 road_only独立10%训练已显式单次启动

<date start="2026-11-15" start-time="07:25" time-zone="Asia/Shanghai" />

CPU66链和microtrace已完成退出；实时/proc核验后已解除旧CPU控制器兼容阻塞。本次先提交两ID登记c08de90ae4ef631d199e080f022a1a57633ea5f4，再依次显式启动Chengdu GPU0和Porto GPU1，无新自动队列。各自自己的固定10%人口/成本/终态，freshseed42、100epoch2600update预算，不加载旧全量或E3-c权重。Porto在Chengdu已进入GPU更新并释放CPU来源slot后才启动。全部实际argv/ROOTcwd/父进程/startticks和running run.json已核验。

只按路段road_only基线先启动；每城gap0/15/30/60四布局本次未登记/未派发。固定E3-c是探索架构，不是阶段二赢家；成本相同/同epoch不等于实际tokencompute公平。原SFT工程与下游保持失败停止，已完成microtrace不可复跑，rootcause/release_gate=false。当前无完整两轮SFT、VALraw、LLM/GPS质量或TEST/full派发。

### Chengdu实际启动凭据

ID `stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1`；producerGit `c08de90ae4ef631d199e080f022a1a57633ea5f4`；upstream `66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75`；登记SHA `01e553bb65e83f9243937f502f8140375fce23d5827f60753b8bdb66a5a09fa3`。

Chengdu worker started=2026-11-14T23:20:02.369149+00:00；GPU0；snapshot=2026-11-14T23:26:13.961050+00:00；status=running，已完成epoch=1，optimizer_steps=35，CUDA前idle已记录=True。这是当时进度，后续必须重新/proc核验。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1`；机械launch/launch_observation/worker.log/最终exit.json位于 `artifacts/queues/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1`。真实进程证据：

```json
[
  {
    "pid": 2491877,
    "ppid": 1,
    "start_ticks": 1128708916,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/bin/bash",
      "-c",
      "read -r dispatch_gate <&5 || exit 90\n[ \"$dispatch_gate\" = go ] || exit 91\n\"$@\"\nrc=$?\nprintf '{\"exit_code\": %d, \"finished_utc\": \"%s\"}\\n' \"$rc\" \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\" > /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1/exit.json\nexit \"$rc\"\n",
      "--",
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "chengdu",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "0",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "0",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2491878,
    "ppid": 2491877,
    "start_ticks": 1128708917,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "chengdu",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "0",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "0",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2491881,
    "ppid": 2491878,
    "start_ticks": 1128708919,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "chengdu",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "0",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "0",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2494013,
    "ppid": 2491881,
    "start_ticks": 1128723894,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "chengdu",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "0",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "0",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2494014,
    "ppid": 2491881,
    "start_ticks": 1128723902,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "chengdu",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "0",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "0",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  }
]
```

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city chengdu --layout road_only --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1
```

以上为已执行命令，禁止同ID再次执行。launcher真实shell wrapper argv和pipe门闩环境完整见launch.json；不是新的自动队列。启动前idle={'index': 0, 'memory_mib': 1, 'utilization_percent': 0}，CPUslot free=True；worker initial_idle=[1, 0]，CUDA前复查=[1, 0]。

人口/成本/成本终态/原NPZ及receipt SHA：

```json
{
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1/run.json": "f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1/run.json": "9ae971a5074860d79c9a2e80c7cc6f14bd6df508a2db38c110bda4252009354d",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1/run.json": "5369797e406be86df21af821f59846503d8fc201dc2db436e37520eafd71cd9e",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1/train_layout_costs.npz": "d5e98245d41b11c94a84c30ff7ecf045e6749d5ead29ca2a2b509d5de1035f7f",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1/completion_receipt.json": "fcf38e4bb3beb142c2fcf3e48428c459fb75633f93b2373d9c90a6baf3028b2f",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1/completion_receipt.json": "a7531a9d19f480b111f3f66807714eb1de9ef8ffec6b52dccb7e21b94a982f09"
}
```
### Porto实际启动凭据

ID `stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1`；producerGit `c08de90ae4ef631d199e080f022a1a57633ea5f4`；upstream `66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75`；登记SHA `01e553bb65e83f9243937f502f8140375fce23d5827f60753b8bdb66a5a09fa3`。

Porto worker started=2026-11-14T23:23:51.735038+00:00；GPU1；snapshot=2026-11-14T23:26:13.961050+00:00；status=running，已完成epoch=0，optimizer_steps=2，CUDA前idle已记录=True。这是当时进度，后续必须重新/proc核验。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1`；机械launch/launch_observation/worker.log/最终exit.json位于 `artifacts/queues/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1`。真实进程证据：

```json
[
  {
    "pid": 2495165,
    "ppid": 1,
    "start_ticks": 1128731811,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/bin/bash",
      "-c",
      "read -r dispatch_gate <&5 || exit 90\n[ \"$dispatch_gate\" = go ] || exit 91\n\"$@\"\nrc=$?\nprintf '{\"exit_code\": %d, \"finished_utc\": \"%s\"}\\n' \"$rc\" \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\" > /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1/exit.json\nexit \"$rc\"\n",
      "--",
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "porto",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "1",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "1",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2495166,
    "ppid": 2495165,
    "start_ticks": 1128731811,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "porto",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "1",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "1",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2495169,
    "ppid": 2495166,
    "start_ticks": 1128731814,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "porto",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "1",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "1",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2497146,
    "ppid": 2495169,
    "start_ticks": 1128744973,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "porto",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "1",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "1",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  },
  {
    "pid": 2497148,
    "ppid": 2495169,
    "start_ticks": 1128744980,
    "cwd": "/workspace/guozuyu/HTP-full-reproduction-20261113",
    "argv": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/bin/python3",
      "-m",
      "htp_reproduction.stage3_e5_pilot10_training",
      "--city",
      "porto",
      "--layout",
      "road_only",
      "--manifest",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1",
      "--cost-run",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1",
      "--cost-terminal",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1",
      "--gpu",
      "1",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "1",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1"
    }
  }
]
```

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city porto --layout road_only --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1
```

以上为已执行命令，禁止同ID再次执行。launcher真实shell wrapper argv和pipe门闩环境完整见launch.json；不是新的自动队列。启动前idle={'index': 1, 'memory_mib': 1, 'utilization_percent': 0}，CPUslot free=True；worker initial_idle=[1, 0]，CUDA前复查=[1, 0]。

人口/成本/成本终态/原NPZ及receipt SHA：

```json
{
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1/run.json": "48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1/run.json": "37c90e30bf5c14ed872b7fc9ab60bf577abb71ba6df545d90d47c286805df815",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1/run.json": "4053ae2887ce2c4d153febe9fb9facd8742ec0070887ce179733e4f0e473721e",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1/train_layout_costs.npz": "82de2a7a77b3a0c2f0c340b27349c265b7fcb030ef3a806d980cfc9a7047d56c",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage3_porto_e5_pilot10_train_cost_seed42_attempt1/completion_receipt.json": "e0a9ee451898044996f08899f25c3ec1b0aa13ec7f98d74cce1959c86080d2ba",
  "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1/completion_receipt.json": "b4a491394b821bde5ace56de72923b0e0328e9875c3773cb91bdb70c33dc6c5c"
}
```

### 可复现方法与12项差异表

本次是E5切分实验的两城独立road_only基线，研究后续固定规则切分相对只按路段的率失真、码本利用与token数量变化。E3-c仅为固定探索架构，不是阶段二选出的赢家。此时只启动基线，没有规则布局质量比较，也没有正式假设结论。与同城E3-c pilot10保持架构、目标、人口和100epoch协议；新增自己的成本/终态来源绑定与训练开始时native-cache SHA，而非加载E3-c或旧全量RQ权重。

| 方法组成 | Baseline：同城E3-c pilot10 | 本次E5 road_only pilot10 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 冻结TRAIN内seed42选floor(N/10)整trip | 同城固定canonical ID；Ch51653、Po51377；保留所有原GPS点、空road occurrence和zero-dt语义 | 人口与点数不变，独立E5来源链 |
| 视图构造与覆盖范围 | native全原点 | 与baseline相同；没有删点/插值/2×/3×或prefix训练，road_only不附加speed-gap切分 | 无 |
| 输入特征与单位 | lon/lat度按原城市MBR归一化，B×N×2加真实长度；padding/mask | 与baseline相同；timestamp秒保留于来源，速度仅服务规则；本布局无速度阈值；dxy和percent目标统计只选中TRAIN拟合 | 无；不得把dxy说成encoder输入 |
| encoder/downsampling | hidden64、ch[1,2,2,4]、每层2ResBlocks、3次kernel3/stride2；block causal | 与baseline相同：road occurrence前块可见、块内双向、masked pooling；原点到块及latent归属不改 | 无；固定E3-c非科学胜出 |
| token时间/空间支持 | 每个非空road occurrence块一个64维完整RQ tuple | 同road_only规则；变长点数/秒/米支持、非固定8点，重复road按occurrence区分；空块不伪造tuple | 无；各gap布局尚未启动 |
| quantizer/codebook | 原4级残差RQ，base256整除[8,4,2,1] | 与baseline相同：32/64/128/256、dim64、Euclidean、straight-through、beta.25、EMA decay.99 | 无；报告完整4级tuple |
| decoder与输出时间锚点 | 原128维road Node2Vec/几何条件，percent和dxy重构 | 与baseline相同；训练按真实块点数展开，progress/dxy跨块不重置；本次未执行生成GPS解码；未来需emitted点数/时长及选中TRAIN反归一化，不可用参考轨迹修复 | 无；只训练重构目标非LLM输出 |
| 初始化与冻结模块 | 原构造器freshseed42、原Node2Vec初始化、无RQ warmstart | 每个城市独立seed42初始化encoder/decoder/RQ；road embedding freeze=False可训练，EMA码本按原规则更新；不载旧E3/full模型权重 | 独立新初始化；来源文件hash不等于加载权重 |
| reconstruction/VQ loss | point-mean percent MSE+dxy MSE，block-mean RQ | 与baseline相同：对每实际rank r和micro m，sum[(P_m/P_r)*(L_percent+L_dxy)+(B_m/B_r)*L_RQ]/K；K为本update实际rank数；全部权重1，RQ内部beta.25 | 无；尾rank/micro按实际分母 |
| 新增loss与权重 | 无额外一致性/对比/语义loss | 与baseline相同，无新增loss，不用LLM/VAL label监督；没有多视图对齐或probe | 无/不适用 |
| 训练数据与超参数 | 选中TRAIN100epoch，seed42+epoch全排列 | 同城51653/51377，每epoch26update、总2600；logical512×4有效2048，micro≤64及原容量限制，尾批保留；FP32参数/BF16 autocast，AdamW lr1e-4/wd.01/betas.9,.999/eps1e-8，cos100epoch/warm10/初始1e-6/min1e-5，无clip/earlystop；CPU1和2loader | 同协议；新训练pin当前cache，仍非token/算力公平 |
| 评估对齐与指标 | TRAIN loss、coverage、4级RQ hit/利用/perplexity诊断 | 每epoch同完整ID及原点、RQ支持Ch1030270/Po1288862；未做VAL重构/LLM/GPS质量、oracle或7任务/比例比较。100epoch退出后需自己的CPU终态；科学数值门槛/实际tokencompute预算未放行 | 本次暂无质量比较，单seed不报跨seed统计 |

样本先按冻结TRAIN/VAL内部固定整trip抽样，保留原用户隔离；VAL Ch2605/Po2422仅保留同人口来源，本训练无VAL优化或TEST派发。旧独立匹配、静态路网及原始存档可带SHA复用，选中TRAIN输入原点重放成本，不重新构建旧全TRAIN成本/语料。source inventory含旧基线文件和TEST split索引SHA，仅来源认证，不表示加载旧权重或扫描TEST样本。完整配置、train_normalization、capacity_preflight、initial encoder/codebook SHA及source inventory在各run.json。

工程接受条件：启动前和CUDA前卡≤100MiB且≤1%，共享逐GPU锁，真实argv公开预留GPU；CPU来源认证共享slot；唯一output、已提交来源、同population/cost/layout合同；所有100epoch/2600更新和每轮覆盖完成、退出后独立CPU模型终态passed才允许编码。任何新失败或未知终态停止继续派发，保留输出，不自动重试/resume。当前无完成receipt、无E5编码/SFT/VAL自动队列；同epochs/steps不等于同实际token或算力。

训练实现856a2a144dd5f024152b24e9d9e97cbc81015488未改，已有147相关测试40.53秒通过、8条既有Transformer优化提示与两CLI help通过；测试含五layout各3条合成trip真实CPU单更新，生产规模/百轮metadata由夹具替代，不能当本次真实训练完成。本次只新增登记配置并提交，30训练源码/配置闭包current与producerGit核验；旧14/70/89来源pin保留。协议 `docs/stage3_e5_pilot10_training_protocol.md`，配置 `configs/stage3_e5_pilot10_training.json`。原SFT工程仍失败，microtrace已完成replay_difference且rootcause/release_gate=false，未恢复失败队列或复跑诊断。


Notion原方案/执行页/E5组及两张新运行卡已同步；分页100+9运行，18组+109运行=127唯一ID、has_more=false；101完成5失败1政策取消2运行，工程105/pilot10运行86。30源码与旧14/70/89pin一致；报告写入前2026-11-14T23:28:50.172374+00:00真实/proc及running run再次核验。
