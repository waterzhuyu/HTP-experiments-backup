import argparse
import json
from pathlib import Path
from .common import dump_json


def report(path):
    path=Path(path);run=json.loads((path/'run.json').read_text())
    metrics=json.loads((path/'metrics.json').read_text()) if (path/'metrics.json').exists() else {}
    if run.get('continuous_input') and run['status']=='completed':
        import torch
        from .continuous_input import make_projector
        saved=torch.load(path/'continuous_projector.pt',map_location='cpu',weights_only=True)['weight']
        initial=make_projector(saved.shape[0]).weight.detach()
        observed=float((saved-initial).abs().max())
        if observed<=0:raise ValueError('Saved continuous projector remained at initialization')
        metrics['saved_projector_max_update_verified']=observed
    name=run.get('experiment_id','corpus_'+path.name)
    if run.get('kind')=='detail_flow_pilot':
        cmd=f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_flow_train --config configs/{name}.json"
        kind='E-detail时序流匹配容量对照；oracle点数/时间，非数学上界'
        changes=Path('docs/detail_flow_method.md').read_text()+'\n\n'+Path('docs/detail_feature_method.md').read_text()
    elif run.get('kind')=='detail_generated_pilot':
        visible=run.get('cuda_visible_devices') if run.get('device')=='cuda' else "''"
        cmd=f"CUDA_VISIBLE_DEVICES={visible} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_generation --config configs/{name}.json"
        kind='冻结LLM实际生成token的细节头重解码；不输入真实点数/时间或encoder'
        changes=Path('docs/detail_generation_method.md').read_text()+'\n\n'+Path('docs/detail_training_method.md').read_text()
    elif run.get('kind')=='detail_head_pilot':
        cmd=f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_train --config configs/{name}.json"
        kind='冻结特征的E-detail小头；oracle点数/时间，非LLM生成'
        changes=Path('docs/detail_training_method.md').read_text()+'\n\n'+Path('docs/detail_feature_method.md').read_text()
    elif run.get('kind')=='detail_frozen_features':
        cmd=f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_data --corpus {run['corpus']} --output {path}"
        kind='E-detail冻结decoder特征准备；oracle原始点数/时间；0优化步，非LLM生成'
        changes=Path('docs/detail_feature_method.md').read_text()+'\n\n'+Path('docs/detail_head_implementation.md').read_text()
    elif run.get('kind')=='continuous_features':
        device_env=run.get('cuda_visible_devices') or "''"
        cmd=f"CUDA_VISIBLE_DEVICES={device_env} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.continuous_data --corpus {run['corpus']} --output {path} --device {run['device']}"
        kind='冻结连续特征提取；0优化步、未执行GPS解码'
        changes=Path('docs/continuous_input_method.md').read_text()
    elif run.get('kind')=='condition_shuffle':
        cmd=f"CUDA_VISIBLE_DEVICES={run['cuda_visible_devices']} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.condition_shuffle --config configs/{name}.json"
        kind='冻结条件bundle干预；不重训，route不变，非条件满足能力的充分检验'
        changes=Path('docs/condition_shuffle_method.md').read_text()+'\n\n'+Path('docs/h2_sft_method.md').read_text()
    elif run.get('oracle_token_diagnostic'):
        cmd=run['command'];kind='oracle-token独立解码诊断；不是LLM生成，不是数学性能上界'
        changes=Path('docs/codec_evaluation_method.md').read_text()+'\n\n'+Path('docs/h2_sft_method.md').read_text()
    elif 'raw_crop' in run:
        cmd=f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.prefix_probe --run {run['tokenizer_run']} --output {path} --device {run['device']}"
        kind='先裁原始GPS再编码的冻结前缀线性probe；map matching仍来自完整trip'
        changes=Path('docs/prefix_probe_method.md').read_text()
    elif 'tokenizer_training_revision' in run:
        cmd=f"CUDA_VISIBLE_DEVICES={run['cuda_visible_devices']} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.language_data --run {run['tokenizer_run']} --output {path}"
        kind='冻结语料提取；全部token语法可解析不代表模型生成有效'
        changes='''| 方法组成 | baseline tokenizer训练 | 本次冻结提取 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整native trip/road块 | 同checkpoint及cache | 否 |
| 视图构造与覆盖范围 | native全trip | 相同，无多视图 | 否 |
| 输入特征与单位 | local6米/秒 | 相同；LM条件另以白名单生成 | 新增文本条件 |
| encoder/downsampling | CNN stride8+2层causal context | 载入冻结best.pt | 参数冻结 |
| token 时间/空间支持 | 每块观测半开支持+16桶 | 相同；交错序列严格验证 | 新增验证 |
| quantizer/codebook | RQ32/64/128/256 | 相同，冻结 | 参数冻结 |
| decoder 与输出时间锚点 | 训练真实锚点重构 | 未执行GPS解码 | 是 |
| 初始化与冻结模块 | 从头全训 | checkpoint全部冻结 | 是 |
| reconstruction/VQ loss | fraction+xy+RQ | 不训练不优化 | 是 |
| 新增 loss 与权重 | aux1 | 不训练不优化 | 是 |
| 训练数据与超参数 | 1024/256,batch8,5epoch | 同1024/256,batch8,0更新,seed42 | 无训练 |
| 评估对齐与指标 | GPS/health | 语法验证、token长度；无生成质量结论 | 是 |'''
    elif run.get('kind')=='pilot_h2_segmentation_control':
        cmd=f"CUDA_VISIBLE_DEVICES={run['cuda_visible_devices']} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.train --config configs/{name.replace('_seed42','')}.json"
        kind='新模型road8切分对照；非HTP复现、非生成质量'
        changes='逐项差异表见下方“Tokenizer切分对照”章节；本run仅road→road8，其他配置不变。'
    else:
        cmd=f"CUDA_VISIBLE_DEVICES={run['cuda_visible_devices']} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.language_train --config configs/{name}.json"
        kind='G-only单seed42快速SFT；工程gate与H2研究gate分开' if run.get('task','g')=='g' else 'H4出行类型最小干扰pilot；非完整多任务结论'
        changes=Path('docs/h2_sft_method.md').read_text()
        if run.get('task','g')!='g':changes+='\n\n'+Path('docs/h4_type_pilot_method.md').read_text()
        if run.get('base_init','pretrained')!='pretrained' or run.get('token_init','random')!='random':
            changes+='\n\n'+Path('docs/llm_control_method.md').read_text()
        if run.get('continuous_input'):
            kind='连续/量化向量输入配对；非BIGCity复现'
            changes+='\n\n'+Path('docs/continuous_input_method.md').read_text()
    record=dict(run=run,metrics=metrics,command=cmd,output=str(path),kind=kind)
    dump_json(Path('reports/results')/(name+'.json'),record)
    text=f"# {name}\n\n状态：{run['status']}。{kind}\n\nGit：{run['git_revision']}\n\n输出：`{path}`（4090s）\n\n```bash\ncd /workspace/guozuyu/HTP-hierarchical-tokenizer\n{cmd}\n```\n\n## 解析配置与结果\n\n```json\n{json.dumps(record,ensure_ascii=False,indent=2)}\n```\n\n## 方法差异\n\n{changes}\n\n"+Path('docs/h2_generation_method.md').read_text()
    (Path('reports')/(name+'.md')).write_text(text)
    print(name,run['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);report(p.parse_args().run)
