### Chengdu E3-b 10%语料完成，独立任务终态接管

<date start="2026-11-15" start-time="01:30" time-zone="Asia/Shanghai" /> Ch E3-b given_route语料01:19:36.425735—01:27:26.591210+08完成，470.16596166975796秒，uv2159911/python2159914已退出。固定TRAIN51653/VAL2605，51/3共54parquet片、尾453/557，54片SHA另实核；41源码current/producerGit一致。TRAIN target均值163.5871101388109/max717、contextmax1176；VAL target均值162.93320537428022/max755、contextmax1144，无截断，actual_budget_matched=false。只公开desc+自己的10%codes目标，无1.7B权重/forward/optimizer。

原CPU自动01:27:46.199914+08启动Ch E3-b given_route任务独立终态。01:30:12snapshot真实uv2167280/python2167283，父1578424/2167280，startticks1126595261/1126595263，ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS1已核，43源码current/producerGit一致。将原Qwen tokenizer逐行重建全54258条text/token/ID/边界/长度/统计及来源SHA；当前running、无passed或receipt。非encoder/RQ/FMM数值重放或LLM质量。

原CPU recovery活32launch31成功receipt；六个tokenizer均100epoch2600updates完成退出，原tokenizercontroller6launch正常退出、旧SFTdownstream失败退出1/0，14/70/89pin一致。GPU0/4/5/6/7空闲，共享CPU槽由任务终态持有。

新microtrace唯一ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1` 已登记但仍未执行；final review a46677ac5a13738224035aee4218a99b4fe2e3c3/SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码pin与原stopSHA实核不变，同ID历史输出为空。CPU槽非阻塞检查被占用，不抢占；待当前worker真实退出且receipt落盘、无CPU预留及CPU/GPU均闲置再显式单次执行。旧diagnostic attempt1已完成，不复跑。根因和release_gate仍false，无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。


### 10% given_route语料已完成

Ch E3-b given_route语料01:19:36.425735—01:27:26.591210+08完成，470.16596166975796秒，uv2159911/python2159914已退出。固定TRAIN51653/VAL2605，51/3共54parquet片、尾453/557，54片SHA另实核；41源码current/producerGit一致。TRAIN target均值163.5871101388109/max717、contextmax1176；VAL target均值162.93320537428022/max755、contextmax1144，无截断，actual_budget_matched=false。只公开desc+自己的10%codes目标，无1.7B权重/forward/optimizer。

Git `a46677ac5a13738224035aee4218a99b4fe2e3c3`；runSHA `5db71608cf99120de4275e87e9e6edcd8d34b5262d6f2bb412e9ac4fe7dcf24b`；exit0/实际argv消失receiptSHA `d2591d7c147131486f7ae2d169e7b92286c784ee5e6b618ec98ddb8b64abfa07`。原12项具体方法与命令不变。原CPU自动独立任务终态运行中，尚未passed，不提前放行SFT。

### 10% given_route任务独立终态启动

原CPU自动01:27:46.199914+08启动Ch E3-b given_route任务独立终态。01:30:12snapshot真实uv2167280/python2167283，父1578424/2167280，startticks1126595261/1126595263，ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS1已核，43源码current/producerGit一致。将原Qwen tokenizer逐行重建全54258条text/token/ID/边界/长度/统计及来源SHA；当前running、无passed或receipt。非encoder/RQ/FMM数值重放或LLM质量。

ID `stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1`；Git `4e710348a073118d9ba0c171efe2040c00382754`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；running快照SHA `83ebe74604199df0edea37166335d90e3ee7c5ecd3f65d4dccbc9584ef8063d1`；来源corpus runSHA `5db71608cf99120de4275e87e9e6edcd8d34b5262d6f2bb412e9ac4fe7dcf24b`/receiptSHA `d2591d7c147131486f7ae2d169e7b92286c784ee5e6b618ec98ddb8b64abfa07`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

| 项 | 本次任务独立终态方法与差异 |
|---|---|
| 1 样本单位/分母 | 同城seed42固定10%整trip TRAIN51653/VAL2605，canonical ID/原用户隔离；TEST封存，不缩每条原GPS点数。 |
| 2 视图/对齐 | 自己E3-b native全点编码/通过的编码终态/已完成given_route语料，逐行ID对齐共享population；51/3片1024+尾453/557，全部失败保留。 |
| 3 输入/单位 | 重新读取公开route desc而非旧answer，以自己的10%codes重建目标；原Qwen tokenizer逐行重建prompt/answer+EOS、input IDs/labels、边界及统计，无截断。 |
| 4 Encoder/downsampling | 来源E3-b各road occurrence切≤8原点块且保留尾；hidden64、channels[1,2,2,4]、2ResBlock/级、3层stride2，块间因果/块内双向，每非空块一tuple；此工序不forward RQ。 |
| 5 Token support | 校验road/stride/n/dur/四级RQ语法与原Qwen新增词表完整语义/原子邻接；逐行text/token/answer边界与canonical ID重新比对。 |
| 6 Quantizer/codebooks | 来源4层RQ32/64/128/256×64，beta.25/EMA.99已冻结；这里仅认证codes与来源，不独立重放encoder/RQ/FMM数值。 |
| 7 Decoder/GPS语义 | 本工序不解码GPS/不参考修复/不读目的地坐标；来源按真实N parity及selectedTRAIN zscore逆变换，此处没有LLM输出或GPS质量。 |
| 8 初始化/冻结 | 自己freshseed42的100epoch2600updates10%模型及passed模型/编码终态；仅原Qwen tokenizer，不加载1.7B权重/LoRA/optimizer。 |
| 9 Loss/权重 | 本工序无训练loss；认证原语料监督边界和token分母，来源训练point-mean progress²+normalized dxdy²与四级平均RQ损失不变。 |
| 10 超参数/预算 | CPU1、空CUDA/sharedCPUslot，完整逐行重建；无optimizer步数，actual_budget_matched=false，长度统计不能当实际算力公平。 |
| 11 评价/放行 | 全54258行text/token/ID/边界/统计、来源Git/SHA、终态passed与exit0且真实producer退出receipt后才放行原CPU预检；当前未passed。 |
| 12 同时变化/局限 | 真实10%文本工程独立消费，不是RQ/FMM或LLM数值重放/生成质量。旧nativecache历史未单独pin局限保留；原SFT失败根因未定，release_gate=false，无resume/TEST/full派发。 |


Notion原方案/执行页/E3b及语料完成卡、新任务终态运行卡同步。分页18组72运行=90唯一IDhas_more=false，65完成5失败1取消1运行，工程69/pilot10运行49。新诊断登记不变，无运行卡/派发。
