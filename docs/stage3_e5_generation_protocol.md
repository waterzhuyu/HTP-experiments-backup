# E5 生成 GPS 与完整 VAL 质量评价

新增 `stage3_e5_generation_decode_run`、`stage3_e5_decoded_source` 和 `stage3_e5_generation_evaluate`，将已实现的 E5 raw inference 接到自己的冻结 RQ decoder 和共享完整人口指标。当前没有实际 E5 完整 RQ/SFT/生产推理终态，因而没有实际 E5 解码或质量结果；这是组件实现，不增加实验运行卡。原表实验名 `E5 切分` 保持未检验。

## 输入来源、完整分母与输出

显式输入 city、已完成 raw inference、自己完整100epoch E5 RQ run、rule、rules config 和 paired protocol。`E5PredictionSource` 重新认证同一个 E5 完整两轮 SFT、独立passed终态、全量task语料、共同TRAIN-only cap、采样配置及源文件SHA。再通过 `load_terminal_e5` 装载自己的 epoch100 FP32冻结RQ模型，核对city、rule、model provenance和原数据corpus一致；禁止使用E3模型冒充已训练E5模型。

仅完整冻结VAL：Chengdu26058、Porto24223，单seed42，每个canonical traj_id恰好一次。1024条一个分片，保留尾分片和全部无效输出。`E5PredictionSource.chunks()`必须完全耗尽且batch账目核验通过才能完成解码。真实GPS、真值时间/点数/终点、存储的正确答案都不传给decoder；公开given_route来自原始条件。正式TEST放行、公平实际预算和科学数值判据仍待后续接入，不能将VAL组件当整体任务完成。

## Token 到 GPS 的实际计算

严格 E5 grammar：公开route的每次道路出现恰好一个road符号，同一出现允许多个unit，每个unit是4级RQ tuple加原共享16桶duration；空出现保留empty且不生成点。不允许静默修补、删除、重新生成或截断。4级codebook大小32/64/128/256、dim64，按原RQ累加得到向量。

每个duration桶用原 `duration_representative` 得到秒数D；公开cadence c=Chengdu10秒、Porto15秒。令k=floor(D/c+0.5)：第一个非空unit点数n=max(2 if D>0 else 1,k+1)，时间为0+linspace(0,D,n)；后续unit n=max(1,k)，时间为前一终点+D×j/n，j=1…n。全局相对零起点，跨道路/多unit不重置时钟。D=0造成的重复时间保留；空出现不产生时间/点；总点数超过65536判无效而非截断。这里没有原始点数、时间或终点辅助。

CPU、单线程、batch1、FP32、eval、所有参数冻结、autocast关闭。静态路网几何先转FP32再按原MBR归一化；原decoder输出percent增量及dxy，使用原TRAIN normalization、给定道路序列和上游逆变换得到GPS与逐点道路归属。逐点道路并不强制snap到该unit的道路，另计算 `segment_road_agreement`：实际逐点road与生成unit所属road相等的比例。零时长不强行消除，质量指标必须计入。

没有EOS而达到cap、非法语法、非法路线/码值、超出点数上限、数值非有限/非法地理坐标，均保留traj_id、生成token数、EOS/cap、失败原因；GPS/road/time/重复间隔/一致率为null。MemoryError等工程异常向上传播，将attempt记failed并保留部分输出，不能伪装为模型生成失败。每条CPU解码墙钟秒数包括解析、模型和逆变换，不包括分片写盘；与已保存GPU raw inference时间分开记录。

## 独立消费与评分

`E5DecodedSource` 再认证完整raw source和显式规则、模型provenance、解码配置、精确文件列表与SHA。逐条与raw输出核对ID、终止状态、token数量；仅从已生成文本重新计算点数/时间、重复间隔及unit预期road，核对实际数组形状、有限经纬度/时间、静态road范围和road一致率。畸形生成必须保持精确失败原因与null数组。完整耗尽后独立汇总全部样本/成功/失败/点数/重复间隔/CPU耗时，并要求与完成manifest及原始batch audit一致。重新写SHA不能绕过这些语义检查。

该消费核验不重新运行RQ数值前向；有限GPS的精确数值及已记录数值解码失败不属于独立重放证明。单纯文件一致性不能表述为科学复现。

质量评分是单独CPU阶段，只在completed raw/decode manifest与产物SHA认证后读取独立reference；消费所有行时继续上述语义核验。原始reference只用于评分，不会反馈到生成或解码。共享 `reference_rows` 按冻结索引读原traj_id/geometry/opath/time，再排序成同一完整人口；不取valid ID交集、不按生成长度裁真值、不做时间warping。

指标与阶段二一致：上游8项空间指标T_Dist/S_Dist/Radius/G_Den/G_Pat/R_Den/R_Pat/PR_Dist，PR Wasserstein单列米单位；空间指标只对生成GPS保留6位小数，真值完整保留。若有失败，空间比较为全部reference与可用generated分布，同时显式报告覆盖率；全失败时空间指标为undefined/null，不能填零。物理指标用未舍入GPS、实际生成时间，Haversine半径6371000米；stop阈值≤0.5m/s。每条行程对速度/最长停留/点数扩展直方图保留一份质量，失败、非正时间、无间隔各有独立类别；另报告仅正时间间隔的速度JS作为条件诊断。阈值、边界及全部histogram edges写入metrics.json。指标并不自动构成E5或H假设结论。

## 方法变更表

| 方法组成 | Baseline（阶段二 E3-c 生成/评测） | 本组件 E5 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 完整冻结行程一次请求 | 相同，Ch26058/Po24223 VAL，完整失败分母 | 否 |
| 视图构造与覆盖范围 | 给定原公开路线，native任务 | 相同，使用自己的E5 task corpus和生成结果；不新增重采样 | 否 |
| 输入特征与单位 | road/4码/duration离散符号，秒/原MBR/percent/dxy | 相同特征单位，仅允许每道路出现多个unit | 表示切分改变 |
| encoder/downsampling | 原block RQVAE + Qwen | 自己完整E5训练后的同架构；本阶段不执行encoder或SFT | 权重来源改变 |
| token时间/空间支持 | 每道路出现一个duration+tuple | 一个出现可多个duration+tuple，空路段与零时长保留 | 是 |
| quantizer/codebook | 4级32/64/128/256，dim64 | 同结构，加载自己的epoch100完整E5码本 | 权重改变 |
| decoder与时间锚点 | 冻结FP32原heads/静态路网/原逆变换；生成duration/cadence | 相同逆变换和时间公式，多个unit顺序拼接，无真值辅助 | 多unit拼接 |
| 初始化与冻结模块 | 已完成自己的RQ/SFT，全部冻结 | 同原则，严格E5自身模型/provenance认证 | 来源门槛独立 |
| reconstruction/VQ loss | 评价阶段不适用 | 不适用，无训练 | 否 |
| 新增loss与权重 | 不适用 | 不适用 | 否 |
| 训练数据与超参数 | 本阶段不训练；此前100epoch RQ、2epoch SFT | 相同预算前提，单seed42；CPU1线程batch1 | 否 |
| 评估对齐与指标 | 完整冻结IDs、HTP8/PR-Wm/全人口物理指标 | 同口径，E5 duration/多unit支持的独立核验 | 表示相关核验改变 |

## 命令模板与验证范围

下列为待真实模型完成后的模板，**不是已执行实验命令**。需替换真实路径，在干净已提交Git和uv冻结环境中运行，每次使用全新远端attempt；不能覆盖或自动重试。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage3_e5_generation_decode_run \
  --city chengdu --inference-run <completed-own-E5-VAL-raw-inference> \
  --tokenizer <completed-own-E5-RQ> --paired-protocol <paired-protocol.json> \
  --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --output <new-remote-artifacts-decode>

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage3_e5_generation_evaluate \
  --city chengdu --decode-run <completed-own-E5-VAL-GPS-decode> \
  --tokenizer <completed-own-E5-RQ> --paired-protocol <paired-protocol.json> \
  --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --output <new-remote-artifacts-quality>
```

本组件测试实际运行随机初始化的真实RQ冻结decoder、Arrow分片/独立来源读取、原raw reference选择和全质量评分，1025请求含1024+1尾、2个真实多unit GPS解码、1023个无效/cap输出；另测17条全失败、重写SHA后的ID/点数/时间/一致率/失败原因/数组/账目破坏，以及工程异常必须传播。改变reference时间不改变生成侧指标。实际完整RQ/SFT/raw生产认证由显式synthetic夹具替代；配套前一组件测试走真实tiny-Qwen推理。不能将synthetic模型/样本数宣称为完整训练或实际E5效果。14条警告为既有Transformer nested tensor优化未启用，无测试失败。

实际验证命令、Git、耗时与产物SHA记录在 `reports/stage3_e5_generation_component.json`；正式实验产物为空，尚无baseline差值或接受/拒绝结论。下一步仍需阶段二实际结果、预先固定E5配对预算/数值判据和正式训练调度，才能产出自己的全量E5 RQ/SFT/VAL和最终TEST；其他阶段三、四实验仍未完成。现有七队列来源文件保持不变。
