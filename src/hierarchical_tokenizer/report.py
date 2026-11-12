import argparse
import json
from pathlib import Path

from .common import dump_json


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="artifacts/pilot");a=p.parse_args()
    out=Path("reports");(out/"results").mkdir(parents=True,exist_ok=True)
    rows=[];details=[]
    method=Path("docs/pilot_method.md").read_text()
    for path in sorted(Path(a.root).glob("*")):
        if not (path/"metrics.json").exists():continue
        run=json.loads((path/"run.json").read_text())
        m=json.loads((path/"metrics.json").read_text())
        diag=json.loads((path/"diagnostics.json").read_text()) if (path/"diagnostics.json").exists() else None
        healthy=all(x["perplexity"]>=2 and x["max_share"]<.95 for x in m["codebooks"])
        record=dict(run=run,metrics=m,diagnostics=diag,healthy=healthy)
        dump_json(out/"results"/(run["experiment_id"]+".json"),record)
        rows.append(f'|{run["experiment_id"]}|{run["city"]}|{run["mode"]}|{run.get("feature_mode","gps")}|{run.get("quantizer_init","uniform")}|{run.get("block_position",True)}|{run.get("motion_aux_weight",0)}|{m["gps_rmse_m"]:.3f}|{m["mean_tokens_per_trip"]:.2f}|{m["unique_tuples"]}|{" / ".join(str(x["used"]) for x in m["codebooks"])}|{healthy}|')
        cmd=f'CUDA_VISIBLE_DEVICES={run["cuda_visible_devices"]} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.train --config configs/{run["experiment_id"].replace("_seed42","")}.json'
        text=f'# {run["experiment_id"]}\n\n状态：{run["status"]}。健康门槛：{healthy}。单种子pilot，非正式生成指标。\n\nGit: {run["git_revision"]}\n\nCache SHA256: {run["cache_sha256"]}\n\nCommand:\n\n```bash\ncd /workspace/guozuyu/HTP-hierarchical-tokenizer\n{cmd}\n```\n\nOutput: {path}\n\n完整解析配置和指标：\n\n```json\n{json.dumps(record,indent=2,ensure_ascii=False)}\n```\n\n'+method
        if run.get("quantizer_init")=="train_kmeans":text+="\n\n"+Path("docs/initialization_ablation.md").read_text()
        if not run.get("block_position",True):text+="\n\n"+Path("docs/position_ablation.md").read_text()
        if diag:text+="\n\n"+Path("docs/frozen_diagnostics.md").read_text()
        if run.get("feature_mode","").startswith("local_motion"):text+="\n\n"+Path("docs/local_motion_ablation.md").read_text()
        if run["mode"]=="rule":text+="\n\n"+Path("docs/rule_segmentation_ablation.md").read_text()
        if run.get("motion_aux_weight",0)>0:text+="\n\n"+Path("docs/motion_auxiliary_ablation.md").read_text()
        if run.get("prior_path"):text+="\n\n"+Path("docs/residual_prior_ablation.md").read_text()
        if run.get("prior_path") and diag:
            text+="\n\n"+Path("docs/prior_frozen_diagnostics.md").read_text()
        if "priors_full/" in run.get("prior_path",""):
            text+="\n\n"+Path("docs/full_prior_model_ablation.md").read_text()
        if run.get("quantizer_type","rq")!="rq":
            text+="\n\n本记录量化器/序列/loss/初始化的实际方法以以下E-quant节覆盖历史RQ4基线描述。\n\n"+Path("docs/quantizer_ablation.md").read_text()
            if diag:text+="\n\n"+Path("docs/quantizer_frozen_diagnostics.md").read_text()
        text+="\n\n"+Path("docs/data_scan_clarification.md").read_text()
        (out/(run["experiment_id"]+".md")).write_text(text)
        if diag:
            changes=diag["gps_rmse_relative_changes"]
            details.append(f'- {run["experiment_id"]}: content-ablation tuple agreement={diag["constant_gps_full_tuple_agreement"]:.4f}; shuffle RMSE change={changes["shuffled_patterns"]:.2%}; content-ablation change={changes["constant_gps"]:.2%}; duration-only change={changes["duration_only"]:.2%}.')
    text="# 新方案单种子快速验证\n\n用户要求：跳过HTP复现；seed42快速验证；按运行时检查的空闲GPU5/6/7并行，实际卡号逐run记录。\n\n|Run|城市|切分|输入|初始化|量化前位置编码|运动辅助λ|GPS oracle RMSE(m)|Token/trip|完整tuple|逐层used|健康门槛|\n|---|---|---|---|---|---|---|---:|---:|---:|---|---|\n"+"\n".join(rows)+"\n\n## 冻结诊断\n\n"+"\n".join(details)+"\n\n## 解释边界\n\n健康门槛不等同token具有语义、生成或理解效果。主表使用真实点数与时间锚点；duration-only另报。初始化改变与切分改变分别归因。无HTP复现、无多seed、无LLM SFT、无正式test或生成八指标。\n\n时长是观测点的半开支持区间，不是精确道路通行时间；跨越无GPS道路的时间会计入前一观测块。这是当前采样稀疏条件下的重要局限。\n"
    (out/"pilot_summary.md").write_text(text)
    print(text)


if __name__=="__main__":main()

