### Ch E3-b 10%编码与消费均完成，原CPU自动启动语料

<date start="2026-11-15" start-time="01:20" time-zone="Asia/Shanghai" /> Ch E3-b固定10% native编码于01:13:45.263908+08 completed，1845.2018134705722秒，原uv2126857/python2126860真实退出。TRAIN51653/VAL2605全部encoded，missing_match_input0；原点2971708/148462、RQtuples1075831/53928；28JSONL分片26/2尾453/557 SHA另实核，34源码current/producerGit一致。自己的100epoch10%模型，全原点CPU1 FP32 batch1；full_native是视图名。无LLM生成或质量结果。

Ch E3-b native编码独立终态01:14:22.783121—01:19:09.741997+08 passed，286.9617694467306秒并真实退出。完整固定TRAIN51653/VAL2605共54258条canonical ID/原GPS指纹/route/点数/时长/块支持/失败/grammar/码本统计与来源SHA核验；35源码current/producerGit一致。非encoder/RQ/FMM独立数值重放或LLM质量。

原CPU自动worker01:19:36.425735+08开始Ch E3-b given_route语料构建，01:19:58snapshot真实uv2159911/python2159914，父1578424/2159911、startticks1126546297/1126546299、ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；41源码current/producerGit一致。固定TRAIN51653/VAL2605，公开route desc不读旧answer，自己的10%codes→原Qwen tokenizer，1024+尾、失败保留。当前running，无完成receipt或独立任务终态；无1.7B权重/forward/optimizer。

原CPU recovery活31launch30成功receipt，六个tokenizer均100epoch2600updates完成退出；原tokenizercontroller6launch正常退出，原downstream失败退出1/0，14/70/89pin一致。无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

新逐micro诊断仅登记，尚未执行：`configs/stage2_pilot10_sft_microtrace_review_20261115.json`已审阅提交 `a46677ac5a13738224035aee4218a99b4fe2e3c3`，配置SHA `2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077`；唯一新ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`，输出 `artifacts/diagnostics/<ID>`。绑定当前52源码、原失败run/state/停止审计/原controller冻结文件及已完成旧诊断run/exit0receipt/3comparisonJSON/producerGit；metadata审阅未构建模型、未加载.pt数值、未forward/optimizer/CUDA初始化。登记初稿598bebd继承的旧命令/测试字段已在任何执行前更正，保留Git历史，未产生实验attempt。已有登记不得重建同ID；当前没有output/launch或GPU执行。

review明确允许在现CPUworker退出且receipt已落盘、无其他CPUworker/预留、sharedCPUslot和GPU闲置时显式单次执行；整个诊断公开ROOTcwd/argv并持CPUslot，会短暂延后原CPU后续派发，不能抢占、隐藏、绕锁或自动重试。原backend/dropout/dtype/容差不变，旧完成diagnostic attempt1不再执行，原SFT仍failed/原downstream stopped，rootcause/release_gate=false。GPU0/4/5/6/7空闲不能绕过当前CPU消费或E5兼容限制。

### 10% native编码完成并交接独立消费

Ch E3-b固定10% native编码于01:13:45.263908+08 completed，1845.2018134705722秒，原uv2126857/python2126860真实退出。TRAIN51653/VAL2605全部encoded，missing_match_input0；原点2971708/148462、RQtuples1075831/53928；28JSONL分片26/2尾453/557 SHA另实核，34源码current/producerGit一致。自己的100epoch10%模型，全原点CPU1 FP32 batch1；full_native是视图名。无LLM生成或质量结果。

Git `c0713516c4b73beccc6cfe5f16b8e5cb9a32c5b6`；runSHA `544fc4ecabcf6ab3fe6ff483b0c665b58464607669426d4c6b81d92cc7287440`；exit0真实argv消失receiptSHA `59f00caebe220db334d31dc545d0c3e6dac1ccd3ee8f4f9ee3fa784a2d1d0746`。输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1/run.json`。原12项具体方法/命令不变。原CPU队列自动接管编码终态，不人工重复/重试。

### 10% native编码独立终态已启动

原CPU自动01:14:22.783121+08启动Ch E3-b full_native编码独立终态，01:15:09snapshot真实uv2154912/python2154915、ROOTcwd/父1578424,2154912/startticks1126514928,1126514930，空CUDA/OMP MKL OPENBLAS1；35源码current/producerGit相同。将核完整54258原GPS/ID/route/时间/support/失败/grammar/码本统计/Git/SHA。当前running，尚无passed或receipt；不是encoder/RQ/FMM数值重放、LLM质量或SFT放行。

ID `stage2_chengdu_e3b_pilot10_full_native_encoding_terminal_seed42_attempt1`；Git `eb4dbd7978d60d12de3ba72214ef498c6065f4e1`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_full_native_encoding_terminal_seed42_attempt1.json`；running快照SHA `acbf96f5f8ea906e9e71ed79c300109c73a9b7f7956d6e7ff3638c6590155e27`。来源编码runSHA `544fc4ecabcf6ab3fe6ff483b0c665b58464607669426d4c6b81d92cc7287440`、modelSHA `ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0`、population runSHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

| 项 | 本次独立编码消费的具体方法与差异 |
|---|---|
| 1 样本单位/分母 | 固定seed42整trip10%人口：TRAIN51653/VAL2605共54258；不缩GPS点，原TRAIN/VAL用户隔离、TEST封存。全部canonical ID与源人口一致。 |
| 2 视图/对齐 | 先选整trip，再full_native全原点视图；full_native不是全量。逐ID重读selected原GPS，核原指纹/route/点数/时间与块支持；失败全保留。 |
| 3 输入/单位 | 原[progress,dx,dy]，dx/dy为角度增量，模型仅selectedTRAIN zscore；消费核原GPS指纹、时长、JSONL文本语法/账目，不以旧全量统计替代。 |
| 4 Encoder/downsampling | 来源E3-b按road occurrence切≤8原点块、尾保留；原conv hidden64/channels[1,2,2,4]/2ResBlock/3层stride2，块间因果注意、块内双向，每非空块一tuple。worker已CPU1 FP32 batch1重新forward；本消费不重跑encoder。 |
| 5 Token support | 每≤8原点road块，source stride/n/dur与原点支持完全对应，2048条一片，TRAIN26片尾453、VAL2片尾557。独立核4层codes语法与码本统计。 |
| 6 Quantizer/codebooks | 来源4层RQ32/64/128/256×64，beta.25/EMA.99；编码时eval全冻结。消费核计数/分母/SHA，不独立重做RQ数值或FMM。 |
| 7 Decoder/GPS语义 | 来源decoder按真实点数parity上采样，delta cumsum并用selectedTRAIN统计恢复GPS；本工序不执行decoder、不输出LLM生成轨迹，不进行参考修复。 |
| 8 初始化/冻结 | 来源自己的freshseed42 E3-b10%100epoch2600updates+passedCPU终态，非旧全量权重。编码/消费均无训练/optimizer；静态路网和既有匹配可带SHA复用。 |
| 9 Loss/权重 | 本消费无loss或更新。来源训练原point-mean progress²+normalized dxdy²，RQ为四级平均[MSE(sg(z),cumq)+.25MSE(z,sg(cumq))]、有效块均值。 |
| 10 超参数/预算 | 来源100epoch，512×4有效2048/micro≤64、FP32参数/BF16、AdamW1e-4→1e-5/10warmup从1e-6、betas.9,.999/eps1e-8/wd.01；本消费CPU1/空CUDA/sharedCPUslot，仅独立认证。 |
| 11 评价/通过标准 | 完整54258 ID/原GPS指纹/route/点数/时长/support/失败/grammar/码本统计/sourceGit/SHA；passed终态+exit0且真实argv退出receipt才放行后续task。非LLM/生成质量，非阶段二赢家。 |
| 12 同时变化/局限 | 独立消费重建结构/文本来源认证，不独立重跑encoder/RQ/FMM数值。旧nativecache训练时未单独pin局限保留；无resume，epoch/cap不等于实际token/compute公平。 |


后续工序由原CPU66队列自己的receipt接续；原SFTdownstream仍失败退出1launch0receipt，TEST封存。

### 编码独立终态已通过

Ch E3-b native编码独立终态01:14:22.783121—01:19:09.741997+08 passed，286.9617694467306秒并真实退出。完整固定TRAIN51653/VAL2605共54258条canonical ID/原GPS指纹/route/点数/时长/块支持/失败/grammar/码本统计与来源SHA核验；35源码current/producerGit一致。非encoder/RQ/FMM独立数值重放或LLM质量。

Git `eb4dbd7978d60d12de3ba72214ef498c6065f4e1`；terminalSHA `e015ac7fb12c41bf30a84c996a7af7462340b7c50d2552e85b1e40dbe3a1dec2`；exit0真实argv消失receiptSHA `103a055f159ed5e791d58fd3ae290a18e0b9c647318f60202061d9cf3bcb1f68`。原12项方法/命令不变。后续given_route语料已由原CPU队列自动接管，不人工重复。

### 10% given_route任务语料构建启动

原CPU自动worker01:19:36.425735+08开始Ch E3-b given_route语料构建，01:19:58snapshot真实uv2159911/python2159914，父1578424/2159911、startticks1126546297/1126546299、ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；41源码current/producerGit一致。固定TRAIN51653/VAL2605，公开route desc不读旧answer，自己的10%codes→原Qwen tokenizer，1024+尾、失败保留。当前running，无完成receipt或独立任务终态；无1.7B权重/forward/optimizer。

ID `stage2_chengdu_e3b_pilot10_given_route_corpus_seed42_attempt1`；Git `a46677ac5a13738224035aee4218a99b4fe2e3c3`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_given_route_corpus_seed42_attempt1/run.json`；running快照SHA `244a2a9592cb7f181d773423689664c72ff460e2478be1dc0765d5268b31078c`。源编码runSHA `544fc4ecabcf6ab3fe6ff483b0c665b58464607669426d4c6b81d92cc7287440`、passed编码终态SHA `e015ac7fb12c41bf30a84c996a7af7462340b7c50d2552e85b1e40dbe3a1dec2`、modelSHA `ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_given_route_corpus_seed42_attempt1
```

| 项 | 本次given_route语料构建的具体方法与差异 |
|---|---|
| 1 样本单位/分母 | 同城seed42固定10%整trip TRAIN51653/VAL2605，canonical顺序；先选trip再构建native视图，原GPS点数不缩，原用户隔离，TEST封存。 |
| 2 视图/对齐 | 消费自己的E3-b全点native编码与passed编码独立终态；每行traj_id对齐共享population，1024行一parquet，预期51/3片、尾453/557，失败保留。 |
| 3 输入/单位 | given_route只读既有公开route desc作为prompt，绝不读取旧answer；本次目标由自己10%codes语法重建，原Qwen tokenizer得到input/labels/answer+EOS边界，无截断。 |
| 4 Encoder/downsampling | 来源E3-b各road occurrence切≤8原点块/尾保留，conv hidden64/channels[1,2,2,4]/2ResBlock每级/3层stride2，块间因果注意与块内双向，每非空块一tuple。此工序不再forward RQ。 |
| 5 Token support | 自己编码的road/stride/n/dur/四级RQ文本目标；共享词表逐token与邻接原子性认证，prompt与answer边界保持因果对齐；不使用全量codes。 |
| 6 Quantizer/codebooks | 来源4层RQ32/64/128/256×64、beta.25/EMA.99，已冻结；语料只消费codes，不更新量化器，不独立重放RQ/FMM数值。 |
| 7 Decoder/GPS语义 | 无GPS解码/参考修复/目的地坐标读取；来源decoder按真实N parity/selectedTRAIN zscore逆变换，当前只构建语言监督文本，无LLM输出质量。 |
| 8 初始化/冻结 | 来源自己的freshseed42、100epoch2600updates10% E3-b及passedCPU模型终态/编码终态。仅加载原Qwen tokenizer，不加载1.7B权重、不做LoRA或optimizer更新。 |
| 9 Loss/权重 | 本工序无训练loss；记录目标token/context分母供后续SFT。来源训练是point-mean progress²+normalized dxdy²与四级平均RQ损失，非本工序新目标变更。 |
| 10 超参数/预算 | CPU1/空CUDA/sharedCPUslot、canonical1024+尾。来源100epoch有效batch2048/micro≤64、FP32/BF16、原AdamW/cosine。此处无训练步数，actual_budget_matched=false，不能以目标长度视作算力公平。 |
| 11 评价/放行 | 完整人口/词表/语法/文本token边界/来源Git/SHA与独立任务终态逐行重建+exit0receipt后，才可做其CPU预检；当前未completed，尚无token统计或SFT放行。 |
| 12 同时变化/局限 | 此为真实10%语料工程，不是RQ/FMM/LLM独立数值重放或生成质量。旧nativecache历史未pin限制保留；原SFT失败/rootcause未定/release_gate=false，无resume，TEST保持封存。 |


Notion原方案/执行页/E3b/E3c/原失败/旧诊断与ChE3b编码完成卡同步；新编码消费卡已完成，新任务卡运行中。分页18组71运行=89唯一IDhas_more=false，64完成5失败1取消1运行，工程68/pilot10运行48。新诊断仅review登记，无运行卡/派发。
