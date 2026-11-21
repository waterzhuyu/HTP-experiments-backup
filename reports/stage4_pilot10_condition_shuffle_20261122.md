# 阶段四条件文本打乱对照

固定两城的 10% 整 trip VAL，seed42，TEST 封存。覆盖给定路线和起终点两个生成任务。每个城市内，按给定路线、起终点顺序，从 NumPy PCG64（SeedSequence([42,城市索引])）抽取置换。接收方保持原 trip ID 与原目标，供体提供完整同任务公开条件。三个变体共用同一次置换；无自配对，且每个变体的每条 prompt 指纹都变化。

CPU 预检用原左填充、attention mask 和 position ID 重放两臂，批 16，每项仍为 768 输出上限。全部 60,324 次输入张量边界通过检查。给定路线置换改变了批次填充槽位，总有效输入 token 数保持一致。起终点填充和有效 token 数均相同。输入和预算的固化由提交 `dfdd188efaa8da4d4251c448827b498e044a4847` 完成。

| 城市 | 每任务每臂请求数 | 给定路线置换尝试 | 起终点置换尝试 | 预检 run.json SHA256 |
| --- | ---: | ---: | ---: | --- |
| Chengdu | 2605 | 1 | 6 | `6b62d7c2ddedeee386ac2bfb2af84e28b7ed7fed288e64250e90c59123b55ad0` |
| Porto | 2422 | 13 | 4 | `a0a31632964a4450db7e0fe913b42c9586a528db35ddbcd54acb51b110fe848a` |

## 执行与评分

两臂从同一个独立核验完成的 H4 训练适配器前向。采样的均匀随机数由接收方 trip ID、城市、任务和 seed42 派生，不因供体变化或其它请求提前结束而改变。temperature .7、top-k 20、top-p .95，BF16 + Math SDPA，固定 EOS 协议。给定路线的 GPS 解码以实际给模型的原路线或供体路线为锚点，起终点任务按实际输出的路线解码。两臂只用原接收方的 GPS、道路和起终点条件评分，报告 HTP8、物理分布、有效覆盖、端点 GPS 误差，OD 另报合法与条件满足率。按指标方向报告绝对和相对退化，分母为原条件指标的绝对值，零分母时相对值记空。

入口提交分别为 `6365969b612ff1f0dfd9670dda96b349b691e6d9`（推理）与 `ee55f3e539b5fa6ad13feaf1c43fdacee28b1f1e`（评分）。CPU 已检查两城两任务三变体的实际输入绑定、种子配对及供体路线锚点。正式评分需要真实 GPU 产物。以下在 4090s 权威工作目录使用各城真实计划、同一个适配器终态和唯一输出目录运行。

```sh
gen="artifacts/inference/$run_name"
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_infer --task "$task" --variant "$variant" --plan "$plan" --plan-sha256 "$plan_sha" --train-packet "$train_packet" --terminal "$terminal" --terminal-sha256 "$terminal_sha" --gpu "$gpu" --output "$gen"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_score --inference "$gen" --inference-sha256 "$(sha256sum "$gen/run.json" | cut -d' ' -f1)" --output "$score"
```

[Notion 输入验收](https://app.notion.com/p/41fc24a261be813788ecf047fbdbec39)

## 生产入口升级后的可用置换清单

H4 推理增加随机骨干恢复路径后，用同一冻结公众提示重新执行置换预检。两个城市、两项任务的供体文件与首次运行逐字节一致，预算和输入验收结果一致。正式配对推理读取以下 attempt2 清单。更新后的入口也支持经独立核验的随机和预训练骨干。

| 城市 | 当前计划相对目录 | run.json SHA256 |
| --- | --- | --- |
| Chengdu | `artifacts/checks/stage4_chengdu_pilot10_condition_shuffle_seed42_20261122_attempt2` | `888b1f83476bcc32c95feb48226b27418b693c5a1f20bad367428b26b7c8c63e` |
| Porto | `artifacts/checks/stage4_porto_pilot10_condition_shuffle_seed42_20261122_attempt2` | `4d5583ad6694fb5e295cf3c1780f697268a277e74dcb60d59450897fe8df69b2` |

H4 接入连续输入后更新到 attempt3。双城的四份供体文件、输入预算与 attempt2 一致。当前可用 `run.json` SHA256 为 Chengdu `991542d44cf4174d2d68b1821bdbb8a9accc67f8911b93880e52cadae2cb5cec` 和 Porto `aa30de0f57bcb3e1ffa7422b15c78f4ca7b93378a37d8aaac475306eb7330a94`。
