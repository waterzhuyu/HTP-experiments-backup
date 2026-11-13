# 阶段二：完整新生成产物的质量评测

本组件消费新的完整given_route生成→GPS解码结果；不是旧独立HTP复现、oracle重构或形式上的H2通过。完整冻结VAL/TEST：Chengdu26058/60288，Porto24223/59778；单seed42。不给模型新增参考信息、不重新生成、不重训、不选择成功样本交集、无limit参数。旧参考数据/原始road匹配和TEST与TRAIN可能共享用户/道路的限制保留。

## 认证与样本分母

入口只接受completed的`stage2_full_generated_gps_decode`，其完整请求数/输出数/唯一覆盖、对应新SFT与passed终态、完整原始推理、城市/变体/任务/split、所有源/代码/产物SHA、1024条分片路径和尾片数必须一致。逐片检查解码与原始预测完整ID升序、EOS/cap/真实生成token数，并从原始生成文本再次解析支持：GPS点数/时间戳/零时间间隔必须与生成的RQ长度位/n/dur完全一致。不能以参考点数/真实时长修复输出。格式错误必须维持原错误分类；合法语法后的非有限decoder或越界坐标失败有明确原因，其真实性由已认证解码生产链保证，不在评分时重复模型推理。

认证完成后才读取原始GPS/opath/time。扫描原始Parquet，逐batch核对traj_id顺序，只保留冻结分区的位置索引，最终按ID升序得到精确完整参考集。参考坐标为原lon/lat度，时间为原秒值，road是原0基逐点opath，不重做匹配、不拟合代表点、不插值。生成相对0秒不更换为真实起点，未生成的坐标没有填充值。每个参考trip必须有恰好一个预测行；缺失、重复、额外ID及不一致artifact均使工程运行失败。

无效生成行必须有原因且GPS/road/time/零间隔/segment-agreement全null。有效行要求有限合法地理坐标、对齐整数road、非空点集、相对0且非递减生成时间、精确重复时间计数。记录所有失败数、coverage=decoded/requested、EOS/cap数、所有请求的平均生成token数。CPU解码成本与LLM推理耗时分别报告，评分耗时另记，不宣称预算已经匹配。

## 空间指标：保留原HTP8语义并明确coverage

参考集始终是完整冻结split；生成分布由所有有效GPS构成，失败没有人为构造位置。因此HTP8是“完整参考分布 vs 可用生成几何分布”，coverage必须一起报告；有失败时不能宣称完整生成质量或只在成功ID的参考交集评估。每个值由原`stage4_evaluation.py`函数计算，只有生成GPS按原代码round到6位，参考GPS不round。

- T_Dist、S_Dist、Radius、PR_Dist：原自适应直方图JSD，单位保留原km；Sturges bin数限制5..50（原代码linspace边界数），原base2、加1e-10平滑。Radius沿用原平均径向距离，不擅改论文文字中的RMS。
- G_Den/R_Den：原密度cosine；G_Pat/R_Pat：原top100非标准F1公式与tie排序，不替换定义。grid100m、原城市开区间bounds与连续重复去除；road density也按原连续重复去除计数。
- PR-Wasserstein单独报告米单位；投影仍按原lon/lat折线的Shapely最近位置，再用原R6371km球面距离；不把PR-Wasserstein替换原PR_Dist JSD。另列真实/生成PR均值、样本数和点数。

所有生成均失败：八指标和PR-Wasserstein为null并写原因，coverage=0；不会制造0误差或调用空分布函数崩溃。若全生成均为单点，S_Dist因没有线段为null，其余有定义项继续计算。意外非有限值、程序/资源错误仍报工程失败，不捕获后伪造正常结果。未使用旧paper Table1 gate，不做平均相对下降或成对H2判定。

## 物理分布：生成时间不取真值

统一使用未round的GPS、原参考时间或实际生成时间；haversine R6371000m（与原空间指标球半径相同），数值圆整仅将h限制到[0,1]。速度为相邻地理距离/正秒差；停车阈值≤0.5m/s，最长停车为连续停车interval秒数之和的最大值。

固定边界保持既有协议，不从VAL/TEST拟合：速度m/s `[0,.1,.5,1,2,3,5,8,12,20,30,45,60,90,+inf]`，最长停留秒 `[0,1,10,30,60,120,300,600,1800,3600,+inf]`，点数 `[0,20,40,60,80,100,120,160,200,256,512,+inf]`。用原base2 JSD与1e-10平滑，保存全部直方图及分母。

新增三个明确命名的全trip扩展分布，目的是让每条请求都有1单位质量，不暗中丢失败；这些是额外共同评价控制，不冒充原HTP指标：

1. `speed_js_all_trips_extended`：每条有效有interval的轨迹将正秒差速度分箱计数除以该条全部interval数；非正秒差interval以相同分母加入invalid-time类别。单点轨迹向no-interval类别贡献1；生成失败向failure类别贡献1。两侧总质量都精确等于完整trip数，再计算JSD。原本长轨迹按interval占更多权重的统计作为单独diagnostic保留，不能混称同一指标。
2. `longest_stop_js_all_trips_extended`：全正秒差轨迹贡献一个最长停留值；含任何非正秒差的轨迹整体最长停留不可确定，进入invalid-time类别，不跨该段拼接停车；单点为no-interval；失败为failure。
3. `point_count_js_all_trips_extended`：每条有效轨迹贡献一个生成点数，失败进入独立failure类别；不把失败当0点或借用真实点数。

同时保留 `speed_js_fixed_positive_intervals`：原interval加权、仅正秒差速度的条件诊断，记录两侧interval分母；任一侧无可用interval时为null并写原因。这不是完整失败惩罚指标。报告零/负秒差数量、无interval轨迹数、含非正时间轨迹数、可定义最长停车的样本数与均值、正时间interval中速度>60m/s比例、全部有效生成点的城市bounds外比例。不会epsilon替代零时间、重采样、删除该trip或将其当合法无限速度。生成负时间在产物验证时已拒绝；参考异常时间仍按相同扩展类别透明记录。

## 方法边界、执行与验证

本步不运行encoder/RQ/decoder/LLM，也不更新任何模型、codebook或归一化；训练初始化、可训练参数、loss、optimizer、lr、batch梯度、epoch、early stopping均不适用。各生成来源的架构/初始化/完整训练配置见其原run与解码协议，不能因本评价相同就声称架构相同。CPU1、CUDA_VISIBLE_DEVICES空；所有GPS/token/大数组只留4090s，输出小metrics.json、run.json及SHA。独立attempt，禁止覆盖/自动重试。

测试包括与原八指标逐值相同、原正时间速度诊断一致、全部/部分失败保留完整分母、全单点与重复时间、等trip速度权重、参考完整索引读取、重复/缺失/错ID及伪造时间拒绝，以及a/b/c实际随机RQ解码→Parquet→新评分器的合成连通测试。合成测试不是正式城市子集、预训练效果、LLM生成或H2结论；真实完整新SFT/推理仍需就绪。

| 方法组成 | 原有对照/评价 | 本次评价 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 冻结trip | 同一完整split全部trip | 相同 |
| 视图构造与覆盖范围 | 完整轨迹分布 | 全参考与所有有效生成，所有失败另保留 | 显式覆盖 |
| 输入特征与单位 | lon/lat度、road、原秒 | 同；生成时间只取实际输出 | 时间来源按变体 |
| encoder/downsampling | 原生成来源 | 本步不执行 | 不适用 |
| token时间/空间支持 | a/b/c已定义支持 | 从emitted symbols校验点数/时间，不借真值 | 认证加强 |
| quantizer/codebook | 对应真实最终RQ | 本步不执行、不改变 | 不适用 |
| decoder与输出时间锚点 | 已认证生成GPS | 本步不重解码/warp；相对生成时间保留 | 相同产物 |
| 初始化与冻结模块 | 已完成对应SFT/RQ | 不加载训练模型 | 不适用 |
| reconstruction/VQ loss | 无 | 无 | 不适用 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 完整TRAIN seed42 | 本步完整VAL或TEST CPU1评价 | 非训练 |
| 评估对齐与指标 | HTP8/原时间诊断 | HTP8原函数、PR-W米；新增全trip失败/时间类别物理JSD | 明确共同评价扩展 |

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage2_generation_evaluate \
 --decode-run artifacts/stage2_decoded/stage2_CITY_VARIANT_given_route_full_validation_decode_seed42_attempt1 \
 --output artifacts/stage2_evaluation/stage2_CITY_VARIANT_given_route_full_validation_evaluation_seed42_attempt1
```

先完整VAL，测量实际token/LLM时间/解码CPU成本并预先固定公平比较方案，之后正式TEST。相同cap1024不等于相同预算。单份评价报告的formal_hypothesis_result=False、actual_budget_matched=False；阶段三/四不能将工程测试冒充已确认的阶段二结论。
