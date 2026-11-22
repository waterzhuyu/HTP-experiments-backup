# 阶段四两种生成的 GPS 解码与指标入口

2026-11-22，4090s CPU，seed42，固定 10% 整轨迹数据。目标是把七任务推理的两种生成输出接到冻结的真实 E3 解码器和评分。此次用两城已验收 E3-c 的语料答案各检查每种任务的前三条 canonical VAL 请求，另完整核对两城评分所需的真值请求及公开 OD 条件。助手答案来自既有语料，本次不执行 Qwen 生成或对比 H4。

| 方法组成 | 对照 | 本次方法 | 变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 冻结整 trip VAL | 给定路线、起终点分别按 canonical trip ID 绑定。源和条件验收覆盖成都 2605、Porto 2422 条。 | 数据沿用 |
| 视图与覆盖 | 已验收 native E3-c | 原有完整行，没有重采样、插值或向真值时间对齐。 | 不变 |
| 输入特征与单位 | Qwen 生成的文本及终止状态 | 真实推理只用封存预测。给定路线从公开 prompt 恢复 road ID，OD 从生成文本恢复 road ID 和韵律。当前检查以前三条已认证参考答案代替生成文本。 | 本次检查只验收解码 |
| encoder/downsampling | 已训练 E3-c | 冻结 CPU FP32 模型，读取已编码答案，无重跑轨迹 encoder。 | 不变 |
| token 支持 | E3-c 道路块与离散时长 | 解码支持由输出 token 和城市公开采样周期确定；没有使用真实点数。分别为成都 10 秒和 Porto 15 秒。 | 不变 |
| quantizer/codebook | 训练完成的 E3-c RQ | 使用自己城市的真实 seed42 tokenizer、完整 RQ tuple，权重全部冻结。 | 不变 |
| decoder 与时间锚点 | `EmittedDecoder` | 根据输出时长和公开 cadence 构造相对秒，从 0 开始；保持重复时刻并记录。道路与 GPS 解码不使用参考轨迹，GPS 以经纬度度值写盘。 | OD 路线由模型答案提供 |
| 初始化与冻结 | 已验收 E3-c 终态 | 精确认证对应 checkpoint、源语料 git 与固定 TRAIN 归一化。 | 无新初始化 |
| reconstruction/VQ loss | 原冻结模型 | 不计算训练目标。 | 不适用 |
| 新增 loss | 无 | 无。 | 不适用 |
| 训练数据与超参数 | 固定 seed42 TRAIN 拟合模型及归一化 | 此次未执行训练或 GPU 更新。TEST 封存。 | 不变 |
| 评估对齐与口径 | 冻结 VAL、HTP8 等 | 模型预测按请求 ID 与提示指纹对齐，评分前才读取真实 GPS、道路和时间。保留被截断或无效请求，明确有效覆盖。H4 五组用同城同 tokenizer、同样本/更新与共同推理 cap。 | 接通两种生成和三种配比的逐任务对照 |

实际评分入口使用原 HTP 八指标、PR 距离 Wasserstein，以及速度、最长停车、点数分布的 JS。OD 另报有向路线合法率、起点/终点/两端道路满足率和经纬度端点误差。出发时刻和日类型是提示条件，当前序列只输出相对时长，无法把它们当作可独立验证的生成字段。

每种比例分别与对应侧的单任务组比较。配对表记录正向改善、相对改善、每项是否下降超过 3%，并保留无法定义的数值和成本。沿用旧 pilot 的生成综合误差 E，四项散度和四项相似度的 1−值取等权均值。此表不自动做跨任务汇总。

| 城市 | 参考轨迹/公开 OD 条件 | 道路节点 | 给定路线答案解码 | 起终点答案解码 |
| --- | ---: | ---: | ---: | ---: |
| Chengdu | 2605 / 2605 | 39503 | 3/3 | 3/3 |
| Porto | 2422 / 2422 | 10537 | 3/3 | 3/3 |

## 复现

运行目录 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113`。源绑定和解码检查的代码版本 `852969b`。输入总清单 `artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json`，SHA-256 `ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4`。后续配对口径回归测试加上相同核心测试集于 `c04b2ea` 全部 27 项通过。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as pq
import torch
from htp_reproduction.stage4_pilot10_g_score_run import (GIVEN_ROUTE, OD, decode_given_path, decode_od_path,
    generation_sources, score_inputs)
from htp_reproduction.stage4_pilot10_val_inputs import ValidationPacket
from htp_reproduction.stage4_pilot10_od_corpus import artifact_for

torch.set_num_threads(1)
proof=json.loads(Path('artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json').read_text())
for city in ('chengdu','porto'):
    arm=city+'/E3-c'
    v=proof['arms'][arm]
    packet=ValidationPacket(v['packet'],v['packet_sha256'])
    decoder,roads,source,meta,public,provenance=generation_sources(packet)
    given_path=artifact_for('stage2_tasks',f'stage2_{city}_e3c_pilot10_given_route_corpus_seed42_attempt1')/'run.json'
    given=json.loads(given_path.read_text())
    scope=[given['splits']['validation']['shards'][0],meta['splits']['validation']['shards'][0]]
    sample={}
    for task,part in zip((GIVEN_ROUTE,OD),scope,strict=True):
        packet.evidence.check(part['path'],part['sha256'])
        table=pq.read_table(part['path'],columns=['traj_id','answer','match_status','prefix_tokens','target_tokens'])
        sample[task]=[dict(traj_id=r['traj_id'],answer_text=r['answer'],match_status=r['match_status'],
            prefix_tokens=r['prefix_tokens'],generated_tokens=r['target_tokens'],stopped_on_eos=True,hit_generation_cap=False)
            for r in table.slice(0,3).to_pylist()]
    kwargs=dict(city=city,variant='E3-c',num_roads=len(roads))
    a=decode_given_path(sample[GIVEN_ROUTE],public[:3],decoder,**kwargs)
    _,b=decode_od_path(sample[OD],decoder,**kwargs)
    refs,conditions,adj=score_inputs(packet,source,meta)
    packet.evidence.recheck()
    print(json.dumps(dict(city=city,model_scope='decoder_only_oracle_answer_smoke_no_model_inference',
        references=len(refs),od_conditions=len(conditions['traj_ids']),road_nodes=len(adj),
        given_decoded=sum(r['status']=='decoded' for r in a),od_decoded=sum(r['status']=='decoded' for r in b))),flush=True)
PY
```

生产调用 `uv run --frozen python -m htp_reproduction.stage4_pilot10_g_score_run --inference <目录> --inference-sha256 <run.json SHA> --output <新目录>`，仅接受完成真实 GPU 推理且通过训练 adapter 验收的完整七任务输出。三种配比对照入口是 `stage4_pilot10_h4_compare`。两城尚未执行阶段四 GPU SFT 和真实模型 VAL，未产生 H4 对照指标。
