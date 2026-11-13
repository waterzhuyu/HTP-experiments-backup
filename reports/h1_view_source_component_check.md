# H1 完整分区视图来源与冻结权重读取检查

工程检查通过，代码 `ff017d61009db1e0aaa37c497e3f6649eba5f6f9`。137项CPU测试通过（25.76秒）；57个warning为既有上游SiLU不启用nested-tensor优化。新增30项检查，旧完整native来源/分类/视图等检查全部保持通过。`uv sync --frozen`核对96个包，uv.lock未改。

真实两城源链与模型加载检查在CPU耗时3.714秒，0 GPU小时，两个原100epoch checkpoint均严格加载全部620个state tensor并冻结，CPU RNG不变。未读取GPS/time列或做任何模型前向；不作为H1实验、质量结论或看板新增记录。具体完整SHA与人口见同名JSON。

## 已执行测试命令

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --frozen pytest -q tests/test_h1_view_sources.py tests/test_h1_views.py tests/test_h1_features.py tests/test_h1_sources.py tests/test_h1_labels.py tests/test_h1_probes.py --junitxml=artifacts/checks/h1_view_sources_committed.xml
```

## 只读来源与模型加载复查命令

下面复现相同检查，不重写首次检查输出。首次执行另带计时和JSON记录，原记录位于`artifacts/checks/h1_view_sources_real_load_preflight.json`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --frozen python - <<'PY'
import torch
from htp_reproduction.h1_sources import verified_rq_source
from htp_reproduction.h1_view_sources import _frozen_model
for city in ['chengdu','porto']:
    source=verified_rq_source(f'artifacts/corpus/htp_{city}_full_corpus_seed42')
    before=torch.get_rng_state().clone()
    model=_frozen_model(source,torch.device('cpu'))
    assert torch.equal(before,torch.get_rng_state())
    assert not any(m.training for m in model.modules())
    assert not any(p.requires_grad for p in model.parameters())
    source['evidence'].recheck()
    print(city,source['counts'],len(model.state_dict()),'loaded; zero forward calls')
    del model,source
PY
```

# H1 完整冻结分区的 GPS 视图与 P 特征读取

这是工程组件，未执行真实 H1 提取、probe、训练或 GPS 解码。正式调用须先完成两城阶段0及Table1核对；本组件不是绕过阶段0的启动器。验证只用8条合成轨迹和随机初始化的原始 RQVAE 架构，不构成正式假设结果，不新增实验看板记录。

## 接口、样本与冻结来源

`h1_view_sources.load_view_pattern_features(corpus_path, split, task=..., view=..., batch_size=64, device='cpu')` 返回一个完整分区、一个视图的 `P_L1/P_L2/P_L3/P_L4/P`。没有limit、抽样、训练、文件写入或隐式GPU调度。调用GPU前须由正式runner通过既有显存≤100MiB/利用率≤1%和逐GPU锁检查；CPU是默认值。

正式人口固定：Chengdu TRAIN/VAL/TEST 516534/26058/60288；Porto 513770/24223/59778。样本是原始完整trip按规定选择后的点序列；没有额外删trip。共享 `verified_rq_source` 核对完成的seed42全量corpus manifest、100epoch/4卡/global2048的RQ训练预算、更新次数、训练解析配置=RQ YAML=corpus配置、checkpoint SHA和终态核验、完整预处理manifest、冻结三个位置索引SHA和RQ记录的索引SHA。划分seed20261113只用于5%验证用户留出，与训练seed42区分。完整位置分区必须无重复无遗漏，原始traj_id唯一非负，TRAIN/VAL用户无交集；官方TEST可能与TRAIN共享用户/道路，不声称零样本泛化。

原始 `traj.parquet` 的SHA在读取前后校验。首先只读 `traj_id/user_id`；按原始行顺序用PyArrow每块2048行读取 `traj_id/geometry/time`，核对每块trip身份，仅对指定split位置构造视图；结果最终散写为升序traj_id。单批视图不足batch_size的尾部保留，要求完整且唯一覆盖。中途任何源文件变化或缺失、重复、越界ID均抛错，不返回部分结果。不会读取cpath/opath、类别、相对坐标目标或完整latent token缓存；corpus manifest用于关联来源，不把缓存作为视图输入，也不声称重新核验了未读取的缓存文件。

## 坐标、时间与视图

两城已检查的原始schema均为 `geometry: list<list<double>>` 和 `time: list<int64>`，使用现有逐点经纬度（度）和逐点时间（秒），不合成时间、不排序、不插值、不修复端点。数值/形状/有限性、经纬度范围、非递减时间和逐点长度由GPSView验证；缺失时间直接失败。组件要求原生N≥2，任何不满足者均停止而非静默剔除。

- destination/prefix80：原始索引 `[0:floor(4N/5)]`，按点数移除最后ceil(N/5)个点。
- similarity/even_points：原始索引0::2；similarity/odd_points：1::2。两组无交集、并集覆盖全部原始点，不强制共享首末点，物理起止时间通常不同。
- next_road尚无事件边界和标签协议，拒绝复用目的地prefix80；TTE、完整分类和其它任务也不能误入此接口。

只把选后GPS与有效长度送入encoder。时间、native长度、原始索引、指纹作为审计信息，不作为模型输入；不传入未来GPS、完整路线、目标终点或类别。先转FP32，再按原城市固定MBR分别线性缩放lon/lat；右侧0padding和有效长度处理与上游相同。

## 冻结模型、token与输出

先核验训练记录中的 `rqvae.py/unet.py/rq_quant.py/uv.lock` SHA，核验原Node2Vec文件、其有限N×128形状，以及checkpoint全状态有限/FP32。在CPU RNG保护作用域中构造原架构，然后严格load_state_dict全部权重；所有模块eval、所有参数冻结。构造后显式移到所选设备；不自动选择GPU。原Node2Vec和路线/decoder模块仅用于完整架构和权重装载，P前向不调用它们。

选后GPS → 原全局注意力encoder（三次stride2）→ prequant线性层 → 四层RQ（32/64/128/256，每层64维）。token数为ceil(M/8)，M是选后点数；这不表示独立8点块或因果编码，选中视图内部仍为全局注意力。每个P_Lj是该层所有有效code向量均值，P为四层均值之和，均为64维。所有padding排除。

无优化器、学习率、epochs、梯度更新、新loss或decoder目标；模型原量化前向产生的quant loss被丢弃。使用no_grad和禁用autocast的FP32。原quantizer会改写诊断hit计数，`encode_view_patterns`已在成功或异常后恢复这些buffer；所有真实参数保持不变。

返回canonical trip IDs、五组float32 N×64特征、原生/选后/latent长度、三个长度bit、逐样本选后输入SHA及完整来源provenance。每批全部四层code用于池化，调用后不保留全体code/GPS/时间数组，减小内存。没有R或R+P、标签、probe、生成结果或GPS解码。R/R+P仍需只基于视图GPS与静态道路网的独立map matching；因此这里只验证P路径，不宣称完整任务无泄漏。

## 方法变化表

|组成|既有全native H1来源组件|本次视图来源组件|变化|
|---|---|---|---|
|样本物理单元|完整trip|完整trip的前80%点或奇/偶点|是|
|视图与覆盖|全native，原覆盖|精确索引选点；parity不补共同端点|是|
|输入与单位|已验证完整token缓存、原Node2Vec|原始选后lon/lat度；原time秒仅审计|是|
|encoder/downsampling|来源为原RQ完整编码|同一冻结原RQ，选后重新三次stride2编码|参数不变，重新前向|
|token支持|原完整trip内全局上下文|选中视图内全局上下文；ceil(M/8)|视图上下文变|
|quantizer/codebook|原四层32/64/128/256，64维|相同权重和层数|否|
|decoder与时间锚点|未执行解码|未执行解码|否|
|初始化/冻结|读取checkpoint码本和原Node2Vec|严格加载完整checkpoint，全部冻结|加载范围变|
|reconstruction/VQ loss|无优化|无优化，前向quant loss丢弃|无训练目标变化|
|新增loss/权重|无|无|否|
|数据/超参数|完整冻结split，seed42|相同完整split、seed42；默认FP32 batch64；无row limit|提取路径变|
|对齐/指标|升序trip-ID全覆盖；无probe|相同全覆盖，增加view/指纹/长度核验；无probe|工程核验扩展|

## 验证边界

合成fixture使用真实上游架构、seed42随机权重、3路段Node2Vec、8条trip、多row-group parquet、非单调trip-ID和独立TRAIN/VAL用户。fixture中的100epoch记录只是源协议测试数据，不是训练结果；测试显式覆盖正式人口常量只为缩小fixture，不提供真实运行缩减入口。

检查包括三个split×三个视图与直接原架构重编码逐项对照、canonical散写、完整尾批、独立缓存缺失时仍仅使用原始GPS、仅允许的读取列、未来后缀GPS/时间反事实、原始缺失/倒序时间和错误坐标形状、完整checkpoint缺key/非有限/半精度/形状错误、encoder SHA、训练解析MBR配置、重复/缺失/外来trip、提取中源文件变化、任务误用，以及读取前后文件与CPU RNG不变。正式完整数据运行、GPU行为、R/R+P、next-road、标签和两城stage0门槛仍待后续验证。
