## 当前终态：完整TRAIN成本及独立核验通过

2026-11-13T22:38:34.046500+00:00，完整516534条，生产695.680813s，终态6.760741s；36文件SHA、唯一ID与全部数组/统计复算passed。原逐点边界与时长未独立重放；无E5模型效果结论。run SHA de6a22840b14b615805db677ff592c409b65696f4b17f07f11170f2578434e0d，终态SHA c2b7e802e5eadca7cb3a86b63de21e3da87cc8085f07d037b87c462c8065ab08。原生产/核验进程已退出，不重跑。

| layout | 平均RQ tuple | 平均target tokens | 相对road_only | tokens/km |
|---|---:|---:|---:|---:|
| road_only | 19.980299 | 159.455819 | 1.000000 | 33.580476 |
| fixed8_road | 20.860847 | 163.858559 | 1.027611 | 34.507668 |
| rule_gap0s | 26.989737 | 194.503009 | 1.219792 | 40.961212 |
| rule_gap15s | 26.957213 | 194.340386 | 1.218773 | 40.926965 |
| rule_gap30s | 24.194891 | 180.528778 | 1.132155 | 38.018320 |
| rule_gap60s | 21.379371 | 166.451176 | 1.043870 | 35.053658 |

每新增块多5target tokens；不等预算，不推断质量优势。无模型训练/生成/码本利用率结果，学习边界不放行。原NPZ仅远端，下方运行中为历史。

# stage3_chengdu_e5_full_train_rule_cost_seed42_attempt1

当前running快照 2026-11-13T22:27:02.336122+00:00，真实worker/proc已核验；Git d21086db888f02fe402ae1b6bdaddda40282e036，已处理114688条完整TRAIN。没有完成/质量结论。

命令：
```sh
uv run --frozen python -m htp_reproduction.stage3_e5_train_audit --city chengdu --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_preparation/stage3_chengdu_e5_full_train_rule_cost_seed42_attempt1
```
环境：{"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}

Notion https://app.notion.com/p/417c24a261be8141934cf2d1a12a2aa6

# 阶段三 E5：因果规则细切及完整 TRAIN 成本准备

原表实验名 **E5 切分**。原方案要求先比较停车/行驶切换与速度突变的路段内规则细切，再在规则方案明显优于“只按路段”后考虑学习式边界。本组件实现规则边界、复用原模型输入/目标的collator、多韵律tuple时长语法和完整TRAIN成本审计。**尚未选出阶段二最好模型，不启动正式E5 tokenizer训练；未执行真实RQ/LLM forward、重建评价或学习边界训练。** 单测中的合成CPU原模型forward/backward只验证接口。

来源：Notion实验方案 https://app.notion.com/p/416c24a261be813ca2b2d65a55087051 的阶段三表；设计决策4 https://app.notion.com/p/416c24a261be81dcb137feca4a2d1d78 。旧pilot负结果不迁移为本轮正式结果。用户覆盖为完整数据、seed42，不恢复多seed/独立HTP复现。

## 样本、视图与输入

每样本为一条冻结TRAIN trip，Chengdu516534、Porto513770。audit只扫描TRAIN；原数据、完整RQ语料和native缓存的VAL/TEST哈希仅用于不可变来源认证，不计算其统计、不调阈值。沿用独立分区、原始traj_id及native匹配earliest occurrence；重复道路以occurrence区别。原始GPS经纬度为度，实际time_seq为秒；不重新采样、不强加尾点、不删重复时间戳。匹配遍历但无GPS的空路段保留，短路段和最终单点块保留。

前缀任务必须先取floor(4N/5)原GPS再独立匹配；不能从full_native缓存裁已有匹配。此audit只full_native，边界单元测试验证的是**给定相同已观察匹配**的因果性，不能冒充端到端FMM前缀无泄露证明。

## 精确规则（结果前固定，不依据TEST）

配置 `configs/stage3_e5_rules.json`：stop_speed_mps=0.5，speed_jump_mps=3.0，min_closed_points=2。预声明refractory四个工作点min_block_seconds∈{0,15,30,60}秒；这是完整TRAIN成本曲线准备，未挑选“最好阈值”，不是小样本pilot。阈值是本次实现选择，原文没有这些数值，不声称原文指定。

对点i，incoming距离是相邻原观测lon/lat的Haversine（R=6371008.8m），速度v_i=distance/(t_i-t_{i-1})。i=0或dt=0为unknown/NaN；不填0、不加epsilon、不把unknown算停车。非有限GPS/时间、非法经纬度、负dt、点/occurrence错位导致整run失败，不筛掉坏trip。速度**仅决定切分**，不作为新encoder输入，不改变原重建目标，也不增加残差速度/物理辅助loss。

先按road occurrence切。对同一occurrence内i≥start+2，只有v_i和v_(i-1)都有效才检查：
- 停车状态[v≤0.5]发生变化，或|v_i-v_(i-1)|≥3 m/s；
- 当前已打开块[start,i)至少2点，且t_i-t_start≥min_block_seconds。
同时满足就在i之前切，新块从i开始。只看≤i观测，不读取未来，不回溯/缓冲被抑制的事件；road边界始终保留并重置规则，跨road入口的速度不触发内部切分。每点归属恰好一个块。点i拥有进入区间[t_(i-1),t_i]；块[a,b)时长t_(b-1)-t_max(0,a-1)，总和严格为t_last-t_first。首次点零时长，空road零时长。

## 模型接口与多tuple语法

collate_e5_native先调用原E3-c collator，保持x、lengths、road_seq、road_gps、road_gps_len、target_percent、target_dxy逐bit相同，仅替换block_ids/layout。原MBR归一化GPS[B,T,2]、原TRAIN z-score归一化完整路径进度**增量**与经纬偏移目标不改；不按块重置累计进度、不增加局部坐标目标。沿用Stage2BlockRQVAE的原三层stride2/块内编码、块间因果注意力、原四层RQ(32/64/128/256，64维)、每非空子块一个完整tuple；decoder仍按各块长度扩展、原进度/dxdy头。任何未来训练必须配对相同初始化/完整数据/预算，不能拿本次工程检查当模型结果。

序列仍是<traj><seg><road_r> (a,b,c,d,<dur_k>)* … <end>；同一road occurrence可以有多个tuple，各自带原16桶log1p秒级duration token，空road用<empty>。road不因细切重复写入，重新访问的road仍独立occurrence。没有新词表符号/新codebook；严格parse拒绝点数<n>替代时长、越界code、错误given_route、非语法字符。无细切时与E3-c序列完全一致。当前尚未把此新语法接入生产LLM生成/GPS评价runner，**未执行生成GPS解码**；不得将原E3-c单tuple parser直接用作E5。

## 本次完整TRAIN审计与预算边界

固定六种layout：road_only、fixed8_road、四种rule_gap。前两种分别是只按road、每road内最多8点；fixed8_road这里只比较**相同duration语法**的支撑数量，不是把E3-b点数token训练改成时长。固定完整RQ4字母表及全部shared Qwen额外token逐个/重复/全字母表邻接编码认证为atomic；每条target（含EOS）精确符号数：
`3 + 2*road_occurrences + empty_roads + 5*nonempty_blocks`。
这是观察语料目标序列长度，不是LLM实际生成token数或GPU推理时间。不用伪造code0语料训练，不保存假codes。

每trip保存ID、原点数、原距离、重复时间间隔数、六种tuple/target数量、各规则候选/接受事件数到远端NPZ。报告总量、均值/分位数、全语料token/公里（总tokens/总公里；零距离trip保留并单报）、对road_only比值、相同成本trip数、额外块数。全部TRAIN唯一ID与冻结ID集合一致；每个layout都守恒点数和总时长；所有来源/代码/输出SHA终态复查。

**必要的公平比较限制**：在不跨road合并、不改RQ容量/语法且不丢点的约束下，严格细切每多1块必多5token；因此不能把无细切的road_only单点和更高码率规则点直接称为同预算比较。也不能用padding、重复生成、丢GPS、改变码本或添加辅助目标假造公平。此审计用于显示实际可重叠码率范围；正式率失真配对及平均token/推理预算协议仍需在阶段二配置确定后、任何E5质量结果前冻结。不存在重叠的点只能报告不同成本，不支持同预算效果结论。规则明显优于基线且码本利用不降之前，学习式边界不放行。

本组件无优化器、无LR、无训练epoch、无loss（均不适用），CPU1线程、CUDA不可见、seed42、完整TRAIN、不采样。模型实际训练、s/l重建米误差、码本熵/利用率、率失真优势、生成/理解指标、正式E5 gate均未完成。未来各阶段三实验的定量门槛必须在正式实验前单独冻结；本准备不替代该要求。

命令（每城市独立ID、输出不可覆盖）：
```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage3_e5_train_audit --city chengdu --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output artifacts/stage3_preparation/stage3_chengdu_e5_full_train_rule_cost_seed42_attempt1
```
Porto替换city和ID。先Git提交，再运行；不覆盖失败/完成输出。不新增调度队列，不改动7个运行中队列已pin源码。

## 强制方法差异表

| 方法组成 | 只按路段E3-c | 本次E5准备 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 冻结整trip | 相同，完整TRAIN | 否 |
| 视图构造与覆盖范围 | full_native，prefix另匹配 | 相同；本次只full_native | 否 |
| 输入特征与单位 | MBR GPS度、原TRAIN归一化目标 | 相同；速度m/s仅决定边界 | 边界新增信号 |
| encoder/downsampling | 原三次stride2、块间因果 | 同一模型接口，audit不执行 | 否 |
| token 时间/空间支持 | 每非空road一个tuple | 规则细分，incoming区间守恒 | 是，核心变量 |
| quantizer/codebook | RQ32/64/128/256×64维 | 完全相同；audit不量化 | 否 |
| decoder 与输出时间锚点 | 原进度增量/dxdy、生成duration支持 | 同一目标接口；未执行生成解码 | 当前未执行 |
| 初始化与冻结模块 | 新tokenizer从头seed42 | 本次不加载/训练模型 | 不适用 |
| reconstruction/VQ loss | L_percent+L_dxy+L_RQ | 接口不改；audit无loss | 否 |
| 新增 loss 与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 完整TRAIN、单seed42 | 完整TRAIN CPU1成本扫描，不训练 | 执行阶段不同 |
| 评估对齐与指标 | 全ID/完整分母 | 完整TRAIN边界/成本，不报告质量 | 仅准备指标 |
