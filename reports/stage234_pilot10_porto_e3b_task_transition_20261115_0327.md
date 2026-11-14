### Porto E3-b 10%语料完成，独立任务终态接管

<date start="2026-11-15" start-time="03:27" time-zone="Asia/Shanghai" />

Porto E3-b given_route语料03:17:19.888747—03:25:05.272076+08 completed，465.38379742205143秒；原uv2291521/python2291524已退出。固定TRAIN51377/VAL2422，54parquet片51/3尾177/374 SHA另实核，41源码current/producerGit一致。TRAIN target平均236.68717519512623/max703、contextmax1335；VAL target平均230.8918249380677/max660、contextmax1210，无截断。actual_budget_matched=false，无1.7B权重/forward/optimizer。

原CPU自动03:25:26.547437+08启动Porto E3-b given_route任务独立终态，producerGit26e0b9f5e25b3ae7965ffd5c7572c202afb1508c。实际uv2298042/python2298045、父1578424/2298042、startticks1127301313/1127301315，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1核验；43源码current/producerGit一致。全53799行原Qwen text/token/ID/边界/统计逐行重建；当前running，无passed/receipt。非encoder/RQ/FMM数值重放或LLM质量。

原CPU恢复队列43launch42成功receipt仍活；六tokenizer全完成退出，tokenizercontroller6launch正常退出、原SFT下游失败退出1/0，14/70/89pin相同。8/8GPU闲置但CPUslot为任务终态持有；microtrace已登记未执行，reviewSHA/52pins/原stop未改，同ID无output/launch；不抢占/绕锁/恢复失败队列，rootcause/release_gate=false。没有完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

### 语料完成与独立任务终态交接

Porto E3-b given_route语料03:17:19.888747—03:25:05.272076+08 completed，465.38379742205143秒；原uv2291521/python2291524已退出。固定TRAIN51377/VAL2422，54parquet片51/3尾177/374 SHA另实核，41源码current/producerGit一致。TRAIN target平均236.68717519512623/max703、contextmax1335；VAL target平均230.8918249380677/max660、contextmax1210，无截断。actual_budget_matched=false，无1.7B权重/forward/optimizer。

Git `eadba1e108a51f93730f23131cab1e68349f9058`；runSHA `82200dbeda87f99e346da167e8610321d934da8152826094df90c9ea065c8199`；exit0真实argv消失receiptSHA `4a4efb8659189a3ba2fc60f27b80c2e053bfc1502f062c51ebf6685292abb8f7`。完整方法/命令不变；原CPU自动终态尚running，不能提前放行SFT。

### Porto E3-b 10% given_route任务独立终态启动

原CPU自动03:25:26.547437+08启动Porto E3-b given_route任务独立终态，producerGit26e0b9f5e25b3ae7965ffd5c7572c202afb1508c。实际uv2298042/python2298045、父1578424/2298042、startticks1127301313/1127301315，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1核验；43源码current/producerGit一致。全53799行原Qwen text/token/ID/边界/统计逐行重建；当前running，无passed/receipt。非encoder/RQ/FMM数值重放或LLM质量。

ID `stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1`；output `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；running snapshotSHA `57d8798f689552e45b13ac481b20f5dc1ddc84850f56618dcba0cea06482c6a3`；来源语料runSHA `82200dbeda87f99e346da167e8610321d934da8152826094df90c9ea065c8199`、receiptSHA `4a4efb8659189a3ba2fc60f27b80c2e053bfc1502f062c51ebf6685292abb8f7`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

| 项 | 本次任务独立终态方法与差异 |
|---|---|
| 1 样本单位/分母 | 同城seed42固定10%整trip TRAIN51377/VAL2422，canonical ID/原用户隔离；TEST封存，不缩每条原GPS点数。 |
| 2 视图/对齐 | 自己E3-b native全点编码/通过的编码终态/已完成given_route语料，逐行ID对齐共享population；51/3片1024+尾177/374，全部失败保留。 |
| 3 输入/单位 | 重新读取公开route desc而非旧answer，以自己的10%codes重建目标；原Qwen tokenizer逐行重建prompt/answer+EOS、input IDs/labels、边界及统计，无截断。 |
| 4 Encoder/downsampling | 来源E3-b各road occurrence切≤8原点块且保留尾；hidden64、channels[1,2,2,4]、2ResBlock/级、3层stride2，块间因果/块内双向，每非空块一tuple；此工序不forward RQ。 |
| 5 Token support | 校验road/stride/n/dur/四级RQ语法与原Qwen新增词表完整语义/原子邻接；逐行text/token/answer边界与canonical ID重新比对。 |
| 6 Quantizer/codebooks | 来源4层RQ32/64/128/256×64，beta.25/EMA.99已冻结；这里仅认证codes与来源，不独立重放encoder/RQ/FMM数值。 |
| 7 Decoder/GPS语义 | 本工序不解码GPS/不参考修复/不读目的地坐标；来源按真实N parity及selectedTRAIN zscore逆变换，此处没有LLM输出或GPS质量。 |
| 8 初始化/冻结 | 自己freshseed42的100epoch2600updates10%模型及passed模型/编码终态；仅原Qwen tokenizer，不加载1.7B权重/LoRA/optimizer。 |
| 9 Loss/权重 | 本工序无训练loss；认证原语料监督边界和token分母，来源训练point-mean progress²+normalized dxdy²与四级平均RQ损失不变。 |
| 10 超参数/预算 | CPU1、空CUDA/sharedCPUslot，完整逐行重建；无optimizer步数，actual_budget_matched=false，长度统计不能当实际算力公平。 |
| 11 评价/放行 | 全53799行text/token/ID/边界/统计、来源Git/SHA、终态passed与exit0且真实producer退出receipt后才放行原CPU预检；当前未passed。 |
| 12 同时变化/局限 | 真实10%文本工程独立消费，不是RQ/FMM或LLM数值重放/生成质量。旧nativecache历史未单独pin局限保留；原SFT失败根因未定，release_gate=false，无resume/TEST/full派发。 |


Notion原方案/执行页/E3-b/原编码完成卡与新增编码消费、任务语料卡同步。分页18组+83运行=101唯一ID，has_more=false；{'已完成': 76, '失败': 5, '已取消': 1, '运行中': 1}；工程80，pilot10运行60。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
