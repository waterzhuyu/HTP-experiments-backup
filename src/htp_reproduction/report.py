"""Mirror a completed or failed run and its concrete method into small reports."""
import argparse
import json
from pathlib import Path
from .common import ROOT, dump_json, revision


def main(args):
    path=Path(args.run)
    run=json.loads((path/'run.json').read_text())
    if run['status'] not in ['completed','failed']:
        raise ValueError('Only terminal runs belong in the experiment board')
    name=args.name or run['experiment_id']
    record=dict(experiment_id=name,run=run,analysis_revision=revision(False),output=str(path))
    launch=ROOT/'artifacts/launches'/(run['experiment_id']+'.json')
    if launch.exists():record['launch']=json.loads(launch.read_text())
    record['launcher_attempts']=[json.loads(Path(p).read_text()) for p in run.get('launcher_attempts',[])]
    if (path/'checkpoint_check.json').exists():
        record['checkpoint_check']=json.loads((path/'checkpoint_check.json').read_text())
    if (path/'observations.json').exists():
        record['observations']=json.loads((path/'observations.json').read_text())
    if (path/'context_check.json').exists():
        record['context_check']=json.loads((path/'context_check.json').read_text())
    if (path/'artifact_check.json').exists():
        record['artifact_check']=json.loads((path/'artifact_check.json').read_text())
    if (path/'epochs.jsonl').exists():
        record['epochs']=[json.loads(s) for s in (path/'epochs.jsonl').read_text().splitlines()]
    text=f"# {name}\n\n状态：{run['status']}。Git：{run['git_revision']}。\n\n"
    if run['status']=='failed':text+='工程失败，不作研究结论；首次失败与后续修复均保留。\n\n'
    elif run.get('kind')=='official_frozen_corpus':text+='冻结官方token与文本转换；无LLM训练、预测或GPS生成。\n\n'
    elif run.get('kind')=='official_oracle_codec_smoke':text+='4条真实数据oracle重构工程检查；无LLM生成，不作HTP数值或假设成立结论。\n\n'
    elif run.get('kind')=='official_training_context_audit':text+='全允许TRAIN文本长度审计；无模型训练/编码/生成，不把占位code用于SFT。\n\n'
    elif run.get('kind','').startswith('official_'):text+='仅执行完整运行记录kind对应步骤；其他下游步骤仍须分别记录，不能由共享方法说明推断已完成。\n\n'
    elif 'prepare' in name:text+='CPU全量预处理完成，尚未训练/解码；不代表HTP数值复现通过。\n\n'
    else:text+='RQ训练/工程检查记录；完整SFT、生成及表1比较尚需另行完成。\n\n'
    text+='## 完整运行记录\n\n```json\n'+json.dumps(record,ensure_ascii=False,indent=2)+'\n```\n\n'
    if 'prepare' in name:
        text+='''## 本次预处理的适用范围与差异

本run只读源数据/分区并构造官方训练目标；encoder、quantizer、decoder、loss优化、checkpoint初始化、GPU训练超参数均不适用；未执行GPS解码。无多视图，无epoch或优化步；split_seed20261113控制5%用户留出。成功run仅证明数据构造完成；失败run在error所示位置终止，不能假称已完成归一化或输出全部文件。下方总协议的模型/SFT描述属于未来步骤，不是本run的执行结果。

| 方法组成 | 官方预处理 | 本run | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同 | 否 |
| 视图构造与覆盖范围 | 无多视图 | 相同 | 否 |
| 输入特征与单位 | lon/lat度、time秒、road、percent和度偏移 | 相同原文件 | 否 |
| encoder/downsampling | 预处理不调用 | 不适用 | 否 |
| token时间/空间支持 | 预处理不产生token | 不适用 | 否 |
| quantizer/codebook | 不拟合 | 不适用 | 否 |
| decoder与输出时间锚点 | 不调用GPS解码 | 未执行解码 | 否 |
| 初始化与冻结模块 | 已有road embedding可复用 | 同一源文件SHA，不训练模型 | 否 |
| reconstruction/VQ loss | 只构造percent/dxy目标 | 同一官方函数；无优化loss | 否 |
| 新增loss与权重 | 无 | 不适用 | 否 |
| 训练数据与超参数 | 官方TRAIN全部拟合z-score | 留5%用户组验证；v1 fastparquet失败，v2 PyArrow | 是，明确记录 |
| 评估对齐与指标 | 位置索引拼接目标 | 加trip/row/split重叠检查、长度与SHA；无生成指标 | 加审计 |

'''
    if run.get('smoke_steps') and run.get('kind')!='official_full_sft':
        text+='''## 本run为四卡工程smoke，非全量训练结果

TRAIN按冻结顺序前4096条（512×4×2），shuffle seed42，1epoch/每rank2步。timm t_initial=1而正式配置100；本次处于warmup首epoch，实际lr1e-6。没有VAL/TEST模型评测、GPS生成或HTP数值匹配结论。检查finite loss、encoder/码本实际更新、四rank RNG与optimizer checkpoint落盘。恢复执行尚未实测。后文100epoch协议描述正式训练计划，不是本run的预算。

| 方法组成 | 正式HTP协议 | 本smoke | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同 | 否 |
| 视图构造与覆盖范围 | 无多视图 | 相同 | 否 |
| 输入特征与单位 | MBR归一化lon/lat、路线、TRAIN z-score | 相同 | 否 |
| encoder/downsampling | 官方Unet stride2三层 | 相同原始实现 | 否 |
| token时间/空间支持 | 约8点/tuple，全局感受野 | 相同 | 否 |
| quantizer/codebook | 梯度RQ32/64/128/256 | 相同 | 否 |
| decoder与输出时间锚点 | 原decoder、native点数重构 | 相同重构loss，未GPS生成 | 评估范围缩小 |
| 初始化与冻结模块 | seed42从头全训，road embedding可训 | 相同 | 否 |
| reconstruction/VQ loss | percent+dxy+累计RQ | 相同 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 516534条100epoch，512×4 | 首4096条1epoch/2步，512×4，scheduler总期数1 | 工程预算不同 |
| 评估对齐与指标 | 全TEST最终八指标 | 仅finite/update/显存/保存一致；未执行正式评测 | 是 |

'''
    if run.get('kind')=='official_frozen_corpus_subset':
        text+=(ROOT/'docs/corpus_subset_method.md').read_text()+'\n\n'
    elif run.get('kind')=='official_frozen_corpus':
        text+=(ROOT/'docs/corpus_method.md').read_text()+'\n\n'
    elif run.get('kind')=='official_oracle_codec_smoke':
        text+=(ROOT/'docs/oracle_smoke_method.md').read_text()+'\n\n'
    elif run.get('kind')=='official_oracle_codec_full':
        text+=(ROOT/'docs/oracle_full_method.md').read_text()+'\n\n'
    elif run.get('kind')=='official_validation_reconstruction_diagnostic':
        text+=(ROOT/'docs/validation_reconstruction_method.md').read_text()+'\n\n'
    elif run.get('kind')=='official_training_context_audit':
        text+=(ROOT/'docs/context_audit_method.md').read_text()+'\n\n'
    elif run.get('kind','').startswith('official_'):
        text+=(ROOT/'docs/downstream_method.md').read_text()+'\n\n'
    text+='## 整体复现协议（上下文，实际执行范围以上述run配置为准）\n\n'
    text+=(ROOT/'docs/protocol.md').read_text()
    (ROOT/'reports'/(name+'.md')).write_text(text)
    dump_json(ROOT/'reports/results'/(name+'.json'),record)
    print(json.dumps(dict(experiment_id=name,status=run['status'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--name')
    main(p.parse_args())
