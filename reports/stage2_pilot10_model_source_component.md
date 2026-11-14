# 10% tokenizer来源/CPU终态组件

实现Git `5646289dc5be09c7ededdeafa75e6bf70d7d493d`；102项相关测试30.91秒通过，10条既有Transformer优化提示，CLI帮助通过。首次新测试因E3-a夹具错误读取loss键出现1失败，改为真实recon_loss+quant_loss后通过；没有生产实验失败或重试。

测试命令：
```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage2_pilot10_model_source.py tests/test_stage3_e5_model_source.py tests/test_stage234_pilot10.py
```

本轮没有新生产终态、GPU训练启动或实验卡。2026-11-14T04:43:52.999913+00:00实查：Ch E3-c pilot10 10/100epoch、275更新；实际argv/cwd/源码与最新checkpoint SHA通过，0/8空闲，原队列launch仍1。没有独立重放训练、tensor重载或resume；训练仍未完成。原全量队列继续停用。

# 10% E3 tokenizer 模型来源与 CPU 终态核验

适用 E3-a/b/c，两城均为独立 seed42、固定 10% 整轨迹 TRAIN、100 epoch；不放行全量、TEST 或正式假设结论。该组件解决旧 `stage2_model_source` 仅接受完整数据、E3-a 直接复用全量模型的问题。原生产 worker、队列及全部运行中 pin 源码保持不变，新入口为 `stage2_pilot10_model_source.load_terminal_pilot10` 和 `verify_stage2_pilot10_tokenizer`。

## 明确来源、人口与模型

调用者必须显式提供 city、variant、tokenizer run 以及 population manifest。Chengdu TRAIN/VAL=51653/2605，Porto=51377/2422；按 `stage234_pilot10_seed42_v1` 的 SHA256 排序选 floor(N/10)，整 trip 与原 TRAIN/VAL 用户隔离保留。所有方案共享相同 ID，不缩单条 GPS。继承 `stage234_pilot10` 对全部来源/产物 SHA、ID 确定性重放及 `PilotNativeDataset` 的选中 TRAIN 归一化重算。

只有 `stage2_pilot10_tokenizer_training`、completed、100/100 epoch、真实本城 10% 人口、seed42、2600 updates 能消费；E3-a 也必须有自己的新模型。running、failed、99 epoch、外城/外方案、全量模型或把全量记录改名均拒绝。数据对象只暴露 train/validation 两个 10% split 的 counts/indices/ids；原全量人口仅作 parent_counts，TEST 没有下游入口。

在解析模型前比较期望 manifest 路径/SHA、producer data_source_sha256 完整库存、所有固定训练源码及 uv.lock。每份源码必须同时匹配当前文件和 producer Git 对应 blob；run ID、output、cfg、normalization 必须一致。历史完整 RQ checkpoint 因旧数据来源链被校验 SHA，但不会反序列化成 pilot 模型，不要求恢复任何独立复现或 Table1/H1 队列。

## 实际核验范围

1. 全部 100 行 epoch coverage/budget/有限 loss、loss=reconstruction+RQ、microbatch 下界、LR，以及对应 complete.json 与 training.pt SHA。按选中 TRAIN 的真实支持数重算每轮 RQ hit 分母：E3-a 为每 trip ceil(N/8) 之和；b/c 为各自非空 road-occurrence 子块数。四层 hit 总数必须均等于该分母；不是重放 encoder 或训练梯度。
2. 最终 model.pt 与 epoch100 的每个模型 tensor 必须同 dtype/shape/值。用原配置和静态 Node2Vec 在 CPU、seed42 下重新构造原尺寸模型，验证初始 encoder/codebook fingerprint、参数数量、state tensor 数；严格 FP32 有限 state 加载，并重算实际参数更新幅度。E3-a 返回原 RQVAE，b/c 返回相应共享 backbone wrapper，全部 CPU eval/frozen。
3. 重建原 AdamW、默认参数与 timm 100 epoch LR 序列，核对 run optimizer 元数据与最终 checkpoint 的分组、顺序、moment 形状/有限性/step、scheduler state。缺失 moment slots 如实计数，不虚构。CPU/Python/NumPy/shuffle RNG 可加载且不改变调用者随机流；CUDA RNG 只验证 CPU byte vector 格式。
4. 所有来源在返回前重新 SHA 检查。CLI 只 CPU 单线程，输出 `open('x')` 原子预留、保留失败 traceback；已有失败或成功文件不可覆盖，无自动重试、resume、TEST 或全量训练。

数据语义继承训练协议：native GPS lon/lat 以固定城市 MBR 输入归一化，目标为原 progress increments 与经纬度 offset（度），z-score 仅由选中 TRAIN 拟合；变长 padding/mask 保留全部有效点。E3-a 原三层下采样约每8点一token；E3-b road occurrence 内最多8点一块；E3-c 每非空 occurrence 一块，后两者为点级编码后块池化。RQ 四层 codebook 32/64/128/256、完整 tuple、欧氏距离、原 straight-through 与 commitment beta=.25；原 decoder 输出 progress/offset，训练点时间锚点不变。本组件只加载和认证，不执行生产 GPS 解码，不计算质量指标或用真值修复生成。

训练保持100epoch、4×512逻辑rank、有效2048、micro≤64、FP32参数/BF16 autocast；每逻辑rank内 reconstruction按有效点数、RQ按量化支持数精确加权，最多四rank等权平均。原 AdamW lr1e-4、默认weight_decay=.01、cos调度、warm10epoch、warmup_lr_init1e-6、lr_min1e-5；无新增loss、clip、early stopping或旧模型warmstart。新核验组件本身没有训练超参数或额外优化。

## 局限与测试证据

前99份 checkpoint 仅检查 SHA/metadata，最终一份才加载模型/optimizer/RNG；未独立重放100轮训练、重载前99份tensor、重放CUDA RNG或验证训练恢复。当前 producer 没把 native cache manifest 单独写入 run.json 的 data_source_sha256；数据加载器核验的是当前 cache manifest 及其输出 SHA，不能据此证明训练时 cache 全历史不变。保留该证据局限，不修改仍在运行的训练源码，也不把终态 passed 当科学质量 gate。

测试包括两城真实计数和三方案 gate、错误城市/模型/人口/seed/预算/政策拒绝、Git blob 不符、真实原架构三方案 CPU 单次更新后的完整 loader 消费和精确 codes 对比、被篡改的 manifest/中期 checkpoint/hit 分母拒绝。loader 集成测试使用合成3条人口、100份 manifest 和首99份 checksum-only 文件；实际仅一次 CPU 更新，最终 AdamW step 元数据为夹具，CUDA RNG 也是合成字节。测试替代了原人口认证，不代表生产100epoch、10%终态通过或任何真实质量指标。

## 方法差异表

| 方法组成 | 原全量来源入口 | 新10%来源入口 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整trip | 同为整trip，固定10% ID | 单元不变、数量变 |
| 视图构造与覆盖范围 | full-native | 同 native 全点，不新增视图 | 不变 |
| 输入特征与单位 | MBR GPS、progress increment、度offset | 相同；统计只fit选中TRAIN | 归一化来源变 |
| encoder/downsampling | a原三次下采样，b/c点级编码池化 | 同方案原架构严格加载 | 不变 |
| token 时间/空间支持 | a约8点；b≤8点块；c occurrence | 同各自支持，并重算选中TRAIN分母 | 支持不变 |
| quantizer/codebook | 四层32/64/128/256 | 相同完整tuple | 不变 |
| decoder 与输出时间锚点 | 原progress/offset decoder | 同模型加载；本组件未生产解码 | 不变 |
| 初始化与冻结模块 | a复用全量；b/c自有模型 | 三者均独立10% seed42；返回CPU冻结模型 | a来源变 |
| reconstruction/VQ loss | 原点/支持加权 | 同原训练目标；核验账目不优化 | 不变 |
| 新增 loss 与权重 | 无 | 无，不适用 | 不变 |
| 训练数据与超参数 | 全TRAIN100epoch | 10% TRAIN100epoch/2600步，其余相同 | 人口与步数变 |
| 评估对齐与指标 | 完成来源认证 | 10% ID/所有epoch/最终state认证，无质量指标 | 认证范围变 |

## 命令与产物

未来只在对应 run 真正100epoch completed后运行（当前不派发）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-c --tokenizer artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/checks/stage2_chengdu_e3c_pilot10_tokenizer_terminal_verification_attempt1.json
```

本组件不新增生产实验卡，不接管或重启现有训练/队列。编码、SFT、VAL 和阶段三/四的10%入口继续待适配。组件 Git、测试耗时和最新真实运行快照见 `reports/stage2_pilot10_model_source_component.json/md`。
