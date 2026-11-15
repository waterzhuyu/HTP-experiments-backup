# E5 pilot10 task terminal / CPU preflight: 2026-11-15 14:36+08

2026-11-15 14:36+08实核：Chengdu E5 road_only pilot10 given_route任务终态于14:33:07 passed，893.8560834806412秒，全TRAIN51653/VAL2605共54258条text/token/ID/边界/长度/统计重建；57完整源码current+producerGit一致，原uv2865858/python2865861退出，runSHA a3e718e4df1e4d4a66c5a8e34d0ce52ac38f3ba100ca2ff1b1166c7dfc46b75b、exit0receiptSHA ee61b9cb7a8d26c292f40a5356aadf59c451636c1c424255c338e77a336e4a97。恢复队列attempt2自动14:33:36启动自己的given_route SFT CPU预检，Git b512781588508b66c253d256837326b5af9893bb，uv2880196/python2880200，父2853959/2880196、startticks1131310206/1131310208、ROOTcwd/完整--output/空CUDA/线程1核验，63完整源码相等。14:36:13 snapshot仍running，无完成receipt；无1.7B权重forward/optimizer、无SFT或VAL质量。新队列3launch/2新receipt，另3已有工序由原2receipt+独立adoption接纳，82ID尚未派发；旧attempt1停止3/2且旧第三receipt仍缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a不变。旧14/70/89/94、八训练各30与新96pin未改。8GPU均1MiB0%，CPUslot由预检持有；activation已登记未执行，不抢占或与ready CPU88争抢。六E3/CPU66及八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，gap60仍未登记，TEST封存。



| 项 | 可复现定义与与既有流程关系 |
|---|---|
| 1 样本与隔离 | 冻结 TRAIN/VAL 内 seed42 抽 floor(N/10) 整 trip，Chengdu 51653/2605，Porto 51377/2422；全方法共享同城 canonical ID。只减少 trip 数，保留原点和失败；TEST 封存。预检只索引 TRAIN，VAL 仅来源/终态认证。 |
| 2 视图与对齐 | given_route 消费 own full_native；destination 消费同 trip 原点 [0:floor(4N/5)] prefix80。先抽 trip 后构建视图，前缀开放尾块由已有 E5 编码重算；本入口不重新构造或编码视图。 |
| 3 特征单位与切分 | 原 E5 encoder 输入 MBR 归一化 lon/lat 和长度；速度仅用于规则边界，dxy 仅 decoder 目标。road_only 或 gap0/15/30/60：incoming Haversine R6371008.8m、真实正 dt 秒，dt0 未知；每 road occurrence 从第三点起，两相邻已知 incoming 速度的停车状态 <=0.5m/s 改变或 abs 跳变 >=3m/s 触发 i 前候选；闭块>=2点且 t_i-t_start>=gap 接受，start=i，抑制不回填；road变化强制切、空块短尾保留。gap非重采样窗口。 |
| 4 Encoder/支持 | 各布局自己的原 E3-c 架构，只是探索固定架构，不是阶段二赢家。每非空规则块一64维 latent；布局同时影响 attention/latent 归属、decoder展开、RQ分母与容量micro划分。fixed8仅成本诊断，不接受为本入口布局。 |
| 5 Quantizer | 原4级 RQ 32/64/128/256码本、dim64，自己的100epoch10%训练模型；不复用其他布局/E3/full权重。预检的已有来源认证会CPU加载own RQ，非LLM forward或新RQ训练。 |
| 6 Decoder/GPS | 原 dxy 目标与选中TRAIN归一化；本组件不执行GPS解码/参考修复/评价，后续仍须独立own来源适配。 |
| 7 文本与监督 | given_route只消费公开route desc与own E5答案；destination先prefix prompt后独立road标签，失败prefix保留，目标road+EOS两token。已passed任务终态逐行重建原Qwen tokenizer的text/token/边界/ID/长度/统计；非RQ/FMM数值重放。Reader完整prompt屏蔽为-100，answer+EOS监督，无截断。 |
| 8 初始化/冻结 | 本预检不构建Qwen1.7B权重、不初始化LoRA/新增token、不更新参数。未来计划固定本地Qwen3-1.7B BF16 base冻结、FP32 LoRA/新增token可训练、seed42独立初始化，不能继承工程权重；该训练入口仍待适配。原RQ训练Node2Vec road embedding freeze=False可训练，预检不改变它。 |
| 9 损失 | 本入口不计算loss。记录原共享未来SFT协议：一个完整update的answer+EOS总CE / 实际监督token数；不新增loss或配权。CPU预检只计算每轮与两轮监督token账目、未padding context账目。 |
| 10 顺序与超参 | canonical ID后每轮seed42+epoch完整排列，计划TRAIN两轮、micro2/有效64，保留尾批；Ch每轮808组尾5、Po803组尾49，1616/1606仅未来更新预算。共享未来配置AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性调度，LoRA r16 alpha32 dropout.05 q/k/v/o/gate/up/down，nonreentrant checkpoint，新增embedding mean resize；无实际optimizer。 |
| 11 来源与预检 | 显式city/layout/task/population/cost+cost终态/own100epoch RQ+CPU终态/编码+编码终态/任务+任务终态；拒绝live producer、错来源、旧full及current/producerGit SHA差异。canonical Arrow索引校验全TRAIN ID/长度；读取各物理分片两侧+首尾并collate；重放两轮索引排列与尾批；最长context64和最长target64仅选择/记hash，不执行工程更新。given_route逐ID比对own已认证10%成本NPZ的同布局目标长度；destination只验证2token，不用生成成本替代。 |
| 12 评价、公平与准入 | 输出只是工程预检证据，非oracle/LLM输出/VAL质量。target语法长度相等不含prompt/padding/真实运行计算，不是actual-token/compute公平；同epoch/step也非公平预算。actual_budget_matched/stage2_winner_verified/formal_hypothesis_result均false。原SFT replay失配未定位根因，不放宽原阈值或恢复旧queue。 |



```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_sft_preflight --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --task given_route --encoded-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1 --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_tasks/stage3_chengdu_e5_road_only_pilot10_given_route_corpus_seed42_attempt1 --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_corpus_terminal_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```
