# 阶段四固定 10% 五项理解任务

Chengdu TRAIN/VAL 为 51,653/2,605，Porto 为 51,377/2,422。两城分别以 E3-a、E3-c、E3-b 的已验收编码组装五个任务。同城 canonical ID、原始标签任务定义及输入模板固定。TEST 封存。

目的地复用原独立前缀的已认证 SFT 文件，校验全部分片及顺序。本工序不复制这一现有语料。下一路段复用相同的独立匹配 prefix80 输入，与标签逐条校验原始前缀 SHA。输出一个 road ID token 加 EOS，已有标签但独立匹配失败仍保留，输入用现有 match_failed。无后续道路时保存为独立的纯 prompt 分片，以供完整覆盖审计，不参与监督或有目标 Acc@1/5 分母。

出行类型、拥堵和异常停车使用完整 native E3 表示。E3-a 为原道路串加原采样类型和 RQ4，E3-b/c 用其原交错表示。出行类型原始 Chengdu flag / Porto call_type，使用已签名原生预处理的对应字段。仅从固定 TRAIN 确定原整数类 ID 列表，VAL 沿用且不重新映射。原字段用于本组三种 E3 字典的分类任务。如果以后某 E4 的 tokenizer 用它做弱监督，该城该 E4 配置不得评这个出行类型字段。

拥堵及停车用先前已验收的冻结规则标签，输出 0/1。缺乏停车时间观测或无下一路段的原样本保留完整 prompt 和明确原因。三项分类只提供原观察轨迹和要执行的任务，答案或先前诊断数值不进入用户文本。Qwen 使用原共享 tokenizer、固定系统消息、现有 assistant 前缀。监督边界只包含答案与 EOS，分片每个原范围最多 1,024 条。聚合表给出 requested、eligible 和 unsupported，训练入口只读取 eligible 分片，评估请求还要读取对应 unsupported 分片。

| 方法项 | 本次执行 |
| --- | --- |
| 样本物理单元 | 固定原生整 trip，单独按任务构建请求与目标 |
| 视图与覆盖 | 目的地、下一路段用先截 80% GPS 再独立匹配与编解码的前缀，其余三项完整 native |
| 输入与单位 | 现有道路 ID、RQ tuple、E3-a parity 或 E3-b/c 的 n/d；按任务给自然语言指令 |
| 编码和下采样 | 原同城同变体冻结码，原步长或 road block；本工序不训练和重新编码 |
| token 时空支持 | 不改变各自原 road/point/RQ/时长表示 |
| 量化码本 | 原 RQ4 sizes32/64/128/256；不更新 |
| Decoder 与坐标 | 不适用，本工序只生成分类和一项道路 token 标签 |
| 初始化与冻结 | 既有已认证 native/prefix、共享 Qwen tokenizer 参数和词表固定 |
| 重构与 VQ loss | 不适用 |
| 新损失 | 本工序无训练；每条可观测输出只监督答案及 EOS |
| 数据与超参 | 两城固定10%、seed42、单工序 CPU，1,024 原行/分片，保留尾 |
| 评估与对齐 | 所有 canonical ID 及前缀指纹；明确分类及道路目标覆盖，实际模型性能待训练 |

运行 `bash scripts/run_stage4_pilot10_type_labels_20261122.sh 1` 提取独立类型标签。前者两城完成后执行 `bash scripts/run_stage4_pilot10_u_corpora_20261122.sh 1`。新数据和目的地引用、命令、分片 SHA 存于 `artifacts/stage4_tasks/stage4_{city}_{arm}_pilot10_u_corpora_seed42_20261122_attempt1`。

## 成都 E3-a 完整逐行验收

| 任务 | 训练有效/无目标 | 验证有效/无目标 |
| --- | ---: | ---: |
| destination | 51,653 / 0 | 2,605 / 0 |
| next_road | 49,296 / 2,357 | 2,480 / 125 |
| travel_type | 51,653 / 0 | 2,605 / 0 |
| congestion | 51,653 / 0 | 2,605 / 0 |
| abnormal_stop | 51,595 / 58 | 2,602 / 3 |

验收 `artifacts/checks/stage4_chengdu_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json`。保留两 split 的全部请求。

## 独立类型标签与多数类对照

| 城市 | 出行类型 macro-F1 | 拥堵 macro-F1 | 异常停车 macro-F1 |
| --- | ---: | ---: | ---: |
| chengdu | 0.4210 | 0.4900 | 0.4830 |
| porto | 0.2312 | 0.4914 | 0.4833 |

三个任务各自在固定 TRAIN 选多数类，VAL 指标保留所有有标签分母并另报无观测数。模型效果待实际验证。
