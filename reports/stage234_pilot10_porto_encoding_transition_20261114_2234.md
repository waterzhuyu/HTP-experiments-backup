## 2026-11-14 22:40+08追加｜given_route语料已完成，独立终态已接管

此段覆盖上文22:34语料仍running状态。`stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1` 于22:38:51+08 completed，耗时494.778237182647秒，原uv1981158/python1981161已真实退出；生产Git `0f7a8e1503af154093ec610aa67942cb72ad2814`。TRAIN51377/VAL2422完整canonical ID，51/3个parquet片共54片、尾177/374，分片SHA另实核通过，41源码对current及producer Git一致。run SHA `92aa90a4d92d12874f7a2a363e76bc7ffda7d2d6441da47112457e9bc5e2e750`；exit0 receipt SHA `846cb941a10010717205529b878d466392892d97bb94892da66a1d77c57d76e5`。TRAIN target平均235.66969655682504/max698、context max1335；VAL target平均229.88852188274154/max655、context max1205，未截断/未配平实际token预算；无1.7B权重/forward/optimizer。

原CPU恢复attempt2现16launch/15成功receipt，自动22:39:18+08派发 `stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1`，worker22:39:24.123036+08开始，生产Git `0f7a8e1503af154093ec610aa67942cb72ad2814`。真实uv1988734/python1988737、父1578424/1988734、startticks1125585054/1125585057、ROOT cwd/CPU1空CUDA，实际`--output`与该terminal文件一致。将用原Qwen tokenizer独立重建全部53799行prompt/answer/token/边界/ID/长度/统计及来源SHA。当前running，未passed/未receipt，不提前放行。

22:40完整snapshot：Cha59epoch1534更新、Chb48epoch1250、Poa58epoch1525、Pob48epoch1260，四训练进程及最新checkpoint SHA通过（仅SHA）。CPU原队列存活；tokenizer controller正常退出；SFT downstream仍stopped/退出。GPU0空闲、CPUslot被任务终态持有，已登记独立诊断未执行。所有原14/70/89源码pin一致。仍无两轮SFT/VAL raw/LLM/GPS质量，TEST封存。

实际终态命令（cwd/CPU环境同上）：

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

## 2026-11-14 22:34+08｜Porto 10% native编码完成、消费通过与任务交接

`stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1` 已于22:25:21+08 completed，耗时2042.2797443773597秒并真实退出，生产Git `45dcdc37802c93fc6ec3f1d48f967c792602d4db`。TRAIN51377/VAL2422全部encoded，missing_match_input=0；TRAIN/VAL原点2211241/101905、RQ tuples1288862/59306。26/2个JSONL片（共28片，尾177/374）SHA另实核全部通过；34源码对当前文件及producer Git一致。run SHA `1b84397f27163c0b4d3554a2ae8d9b32c7bc21adfadfa3cf962631bc317b55f4`，exit0 receipt SHA `675ac5dc208c8634e04f242f48f027be1c8d291097d53a280d68bf3563c85241`。full_native仍为固定10%整trip视图。

`stage2_porto_e3c_pilot10_full_native_encoding_terminal_seed42_attempt1` 于22:25:54至22:30:21+08 passed，耗时266.5554466750473秒并真实退出，Git `0f7a8e1503af154093ec610aa67942cb72ad2814`。逐行核验全部53799 canonical IDs、原GPS指纹/route/点数/时间/块支持/失败分母/codes语法/码本统计和来源SHA；35源码对current/producer Git一致。terminal SHA `5180d0b94bf1b4f242756354b80aa35094932e7d17f6c1fdd54cb110aad75680`，exit0 receipt SHA `d040cfae4560fbc5d95f69d4200f10ea8bc21dd2e8a7cdc604b99d0b3d1f7239`。这不是encoder/RQ/FMM数值重放或生成质量。

原CPU恢复attempt2已15launch/14成功receipt，22:30:30自动派发 `stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1`，worker22:30:36+08开始，Git `0f7a8e1503af154093ec610aa67942cb72ad2814`；实际uv1981158/python1981161、父1578424/1981158、startticks1125532250/1125532252，ROOT cwd、空CUDA/CPU1已核。固定TRAIN51377/VAL2422，canonical1024+尾；只读取旧公开desc而不读取旧answer，answer使用自己的10%真实编码，原Qwen tokenizer分词，不加载1.7B权重/forward。22:34 snapshot仍running，未完成或独立终态，不提前放行SFT。

四项10% tokenizer继续：Cha55epoch1440更新、Chb45epoch1180、Poa55epoch1435、Pob45epoch1185；最新checkpoint SHA均passed，仅SHA未tensor重载。tokenizer控制器6launch正常退出；CPU recovery存活；SFT downstream继续stopped_requires_review并退出，1launch0receipt。14/70/89源码pin不变，GPU0为1MiB/0%空闲，sharedCPUslot由语料worker占用。已登记独立GPU诊断仍无output/launch，不抢占CPU任务、不自动retry。两轮SFT/VAL raw/LLM/GPS质量仍0，TEST封存。

**方法记录更正**：21:55 Porto交接报告中RQ码本大小写错。权威`third_party/htp/model/rq_quant.py:70`按256整除[8,4,2,1]得到**32/64/128/256**，实际编码统计一致；先前2048/1024/512/256是文档乘除误读。更正远端历史小报告与相关Notion方法表，保留此说明；未改训练/编码源码、配置、产物或任何实际分母。

| 方法项 | 本次 Porto E3-c 固定10%编码、消费和given_route语料 | 与旧全量/训练的差异 |
|---|---|---|
| 1. 样本单位 | seed42固定整trip，TRAIN51377/VAL2422，canonical ID完整覆盖；原用户隔离，路网可共享；TEST封存 | 仅trip数10%，不缩单trip点数 |
| 2. 视图/对齐 | 先选trip再native全部原点，独立历史匹配按SHA复用；每road occurrence为一个块，空road保留 | full_native是视图名，不是全量；无重新抽样 |
| 3. 输入/单位 | GPS先FP32再按Porto MBR lon[-8.69,-8.55]、lat[41.13,41.19]归一化；encoder只接GPS、有效长度、块ID。原秒数仅用于support；given_route只读取旧公开desc的route/name/length/start/time/cadence，不读取旧answer | 不拟合新统计；物理读取父TRAIN/VAL文件后按ID选择，不声称只读10%磁盘字节 |
| 4. 编码器/downsampling | 自己100epoch模型：块内conv、当前及历史块causal attention，hidden64/ch_multi[1,2,2,4]、3次ceil/2、每级2resblocks、2头/2层attention；每非空块masked pool一向量。编码CPU1 FP32 batch1，autocast关 | 架构不改；消费/任务工序不重新执行encoder |
| 5. Token support | 非空road occurrence一个完整四级RQ tuple，空road显式empty；第0点incoming interval0秒，其他点拥有[t前,t当前]，块时长求和，以expm1(linspace(0,log1p(3600),17))固定分箱为dur_0..15；失败保留 | 不从参考轨迹补点/补时；native全部原点 |
| 6. Quantizer | RQ64维，4级码本32/64/128/256；base_n_embed256整除rq_multi[8,4,2,1]，beta.25/decay.99；编码后恢复codebook_hit，无参数更新 | 更正21:55报告误写2048/1024/512/256；实现和本次模型从未改变 |
| 7. Decoder/GPS语义 | 本次三工序均不执行decoder，不生成GPS，不用真实长度重建宣称LLM质量 | 不适用 |
| 8. 初始化/冻结 | 源模型为自己seed42独立10%训练100epoch/2600update并passed CPU终态；编码全冻结；消费/任务仅认证来源。任务仅加载原Qwen3-1.7B tokenizer、共享新增词表 | 不复用旧全量权重/codes/answer，不加载1.7B权重或forward |
| 9. Loss/边界 | 无reconstruction/VQ/CE损失计算、无optimizer；given_route answer取自己的native input_text，prefix全部mask，仅answer+im_end EOS为未来监督 | loss数值/权重不适用；prefix+answer分词边界精确核验、无截断 |
| 10. 工序参数 | seed42人口/模型；CPU1空CUDA，编码2048行JSONL+尾，任务1024行parquet+尾；canonical顺序，sharedCPUslot，独占新输出 | 不缩epoch/架构；本次无训练预算，actual_budget_matched=false |
| 11. 核验/评价 | 编码消费重读选中原GPS/ID/指纹/route/点数/秒数/块support/失败状态，检查codes文本语法、逐码本统计、Git/SHA；given_route公共route须与编码一致，最后请求统一为Generate the trajectory tokens for this trip using the trained representation. | 不独立重跑encoder/RQ/FMM；任务仍需自己的逐行原Qwen重新分词终态和CPU预检 |
| 12. 局限/结论 | 53799条完整选中人口；质量/正式结论0。历史native-cache未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG仅格式局限继承；SFT工程失败及下游停止保持 | 不宣称resume、同token/compute预算、阶段二赢家、VAL/LLM/GPS质量 |

## 实际命令与环境

权威cwd `/workspace/guozuyu/HTP-full-reproduction-20261113`，每项环境 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1
```

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1
```

Notion分页：18实验组+55运行=73唯一ID，has_more=false；44完成/5失败/1政策取消/5运行。新增3运行卡，无组件卡；所有GPU/CPU输出留远端。
