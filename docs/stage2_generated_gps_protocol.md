# 阶段二：新生成结果的无真值 GPS 解码

本组件仅处理新的 `stage2_full_task_inference` 完整 VAL/TEST given_route 输出；不是旧 HTP 复现续跑、oracle 重构或 H2 结论。保持完整冻结分区与 seed42：Chengdu VAL26058/TEST60288，Porto VAL24223/TEST59778。没有 limit、子集或自动重试。

## 输入认证与失败分母

要求实际完整新 SFT 的 passed 终态核验与完整推理 manifest；校验对应城市/变体/任务、全部源及实现/产物 SHA、每1024条的预测 shard 布局、完整 frozen ID 升序。对每条用同一个保存的共享 tokenizer 从实际 emitted token IDs 重建 answer_text，核验 EOS、上限和长度字段；不得使用参考答案替换模型文字。仅从已认证任务表读取公开 prompt、prefix token计数与 match_status，提取 given route 后逐项比对；不读取其答案、真实点数、真实时间、GPS 或终点。

模型输入接口只接受 trip ID、生成文本、停止标记和给定道路序列（0基ID，含重复路段）。任何额外参考字段报错。原始预测不可修改。未出现EOS而到cap、格式错误、RQ码越界、非有限解码或越出地理坐标范围属于 `invalid_generation`，仍写一行，GPS/time/road字段为null并保存具体失败原因；不重采样、不修复、不删行。程序错误、资源错误、来源或身份错误传播为整个工程运行失败；不能伪装成模型格式失败。

## E3-a、E3-b、E3-c 精确语义

E3-a 文本严格匹配完整训练 envelope：t0..7、逗号、t_begin、至少一个p_begin/a/b/c/d/p_end四元组（逗号分隔）、t_end；只允许逗号后的空白。不能从额外解释文字中抽取片段，不能接纳模型附加道路。四层码范围32/64/128/256，三位长度类别从高到低恢复原encoder逐层奇偶位；输出点数从tuple数开始按逆序执行 `n=2*n-bit` 三次。只使用输入公开道路，调用原RQVAE.decode、原百分比增量和dxy heads。静态道路保持原实现的double min-max后转FP32。

E3-b/c 用既有严格交错语法：traj、seg、road、RQ四元组、n1..8或dur0..15、end；空路段显式empty，重复/空道路不能丢失；与公开路线逐项完全一致。b每个RQ对应生成的1..8点；c每非空road occurrence一个RQ及固定log1p秒桶。c首块正时长保留首末两点，后块按既定cadence与桶代表时长确定点数，零秒块保留重复时间，不做epsilon修正。使用各自完整100epoch训练最终模型的原heads与块局部decoder；不能用a模型替代b/c。

所有模型全冻结eval、FP32、CPU单线程、autocast关闭。E3-a复用已认证原完整RQ，b/c逐100epoch/全部checkpoint SHA验证最终state，且必须等于生成SFT答案时编码导出的模型provenance。不给decoder输入真实长度/时长。所有变体固定逐trip batch1：消除跨trip padding依赖；这是本轮共同执行控制，原脚本默认2048（旧adapter512），不是无改动复现。b/c训练中已有padding修正仍保留，不能将该差异错误归因于文本排布。

GPS反变换逐字执行已检查的原上游AST块：反标准化percent增量、全路线cumsum、abs、clip至[0,.9999999]、按拼接道路折线长度插值、加原degree单位dx/dy；按原累计道路长度比例分配逐点road ID。新a封装缓存AST编译结果而不修改数值公式，测试与vendor batch1逐值相同。b/c复用已有相同反变换；不以真实GPS对齐、裁切、时间缩放或路段本地重置进度。

时间输出统一相对0秒，不伪造真实日历起点。a/b以Chengdu10秒、Porto15秒固定公开cadence；c由生成duration桶的既定代表值与支持规则确定，保留零时间间隔数及segment-road agreement诊断。MAX_POINTS=65536是读取VAL/TEST前固定的操作上限，超出整条记失败，不截短。共同LLM cap1024的TRAIN来源沿用推理协议；两种cap都不构成同实际推理预算。

## 输出、测试及后续

每个输入ID输出一行Parquet，包含status/failure、EOS/cap、实际生成token数、GPS/road/time数组、零时间间隔、segment-road agreement及CPU解码秒数。每1024条落盘后更新run.json，最后检查完整唯一覆盖与全部来源SHA；输出只允许独立新目录。GPS和数组只留4090s；报告同步Git、命令、配置、数量、coverage和失败聚合。所有失败时仍完成全分母记录，valid_generation_coverage=0，不造质量值。

相关测试48项通过：16种真实点数/奇偶位逆变换、严格语法及参考字段拒绝、原RQVAE随机模型与vendor batch1逐值一致、b/c真实decoder与生成时间（含零间隔）、失败行Parquet完整保留、程序错误传播、raw token/文本/停止字段不一致拒绝及既有codec测试。测试用合成输入，不是正式城市子集或模型效果实验。尚未实际运行完整新LLM产物解码，也未完成连接新GPS产物的完整质量评分器；下一步接通HTP8/PR-Wasserstein及尊重生成时间的速度、停留、长度分布评价，明确失败覆盖和零间隔，不以此测试判H2。

无训练/优化器/学习率/epoch/梯度/loss/新增权重（均不适用）；只加载各自已完成模型。CPU解码成本独立于LLM推理成本计时；正式同预算比较仍需完整VAL实测与预注册后再TEST。

| 方法组成 | 对照/上游 | 本次解码 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 一条生成trip | 同一冻结trip、全部请求ID | 不删失败 |
| 视图构造与覆盖范围 | 给定完整路线生成 | 相同公开路线，无真值GPS | 相同任务 |
| 输入特征与单位 | RQ码/长度位/道路 | a相同；b/c交错n或秒桶 | 既定表示不同 |
| encoder/downsampling | a原全局stride2×3 | 此步不执行encoder | 不适用 |
| token 时间/空间支持 | a约8点 | b道路内≤8点、c道路occurrence+秒桶 | 对应实验变量 |
| quantizer/codebook | 32/64/128/256 RQ | 相同形式，各自最终checkpoint | 各自权重 |
| decoder 与输出时间锚点 | 原heads/GPS inverse | a原decoder，b/c既有块decoder；生成时间、batch1 | 明确共同/结构变化 |
| 初始化与冻结模块 | 已训练RQ | 严格认证对应100epoch、全冻结FP32 | 无再训练 |
| reconstruction/VQ loss | 本步无 | 无 | 不适用 |
| 新增 loss 与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 已冻结完整TRAIN训练 | 完整VAL或TEST推理；CPU1、seed42 | 非训练 |
| 评估对齐与指标 | 上游宽松regex解析 | 严格全语法/EOS、全ID coverage/失败记录 | 共同解析控制；非H2 |

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage2_generation_decode_run \
 --inference-run artifacts/stage2_inference/stage2_CITY_VARIANT_given_route_full_validation_inference_seed42_attempt1 \
 --output artifacts/stage2_decoded/stage2_CITY_VARIANT_given_route_full_validation_decode_seed42_attempt1
```

先完整新SFT、passed终态及真实完整VAL生成，再执行解码。没有自动启动推理或解码队列；不恢复旧阶段0队列。后续TEST须先落实同预算协议。
