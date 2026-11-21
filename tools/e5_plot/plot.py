"""Plot completed, independently aggregated E5 diagnostics; no model/data access."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
report = ROOT/'reports/e5_reconstruction_20261121.json'
rows = json.loads(report.read_text())['runs']
if len(rows) != 8:
    raise ValueError('Eight completed evaluation arms required')
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
    'axes.spines.top':False, 'axes.spines.right':False, 'svg.fonttype':'none'})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
colors = {'road_only':'#334155', 'rule_gap0s':'#dc2626',
          'rule_gap15s':'#2563eb', 'rule_gap30s':'#0f766e'}
offsets = {'road_only':(6,-18), 'rule_gap0s':(6,-18),
           'rule_gap15s':(6,15), 'rule_gap30s':(6,15)}
for city, ax in zip(('chengdu','porto'), axes, strict=True):
    seen = {}
    for r in [r for r in rows if r['city'] == city]:
        m = r['metrics']; key = (m['mean_target_tokens'],m['gps']['rmse_m'])
        seen.setdefault(key,[]).append(r['layout'])
    for (x,y), layouts in seen.items():
        label = 'road only' if layouts == ['road_only'] else ' = '.join(n.replace('rule_','') for n in layouts)
        ax.scatter([x],[y],s=65,color=colors[layouts[0]],zorder=3)
        ax.annotate(label,(x,y),xytext=(-100,16) if len(layouts)>1 else offsets[layouts[0]],
                    textcoords='offset points',fontsize=9)
    ax.set_title(f'{city.title()} | VAL n = {2605 if city == "chengdu" else 2422:,}',loc='left',fontweight='bold')
    ax.set_xlabel('Mean target tokens / trip (including EOS)')
    ax.set_ylabel('Native-point GPS RMSE (m)')
    ax.grid(alpha=.18);ax.margins(x=.28,y=.3)
fig.suptitle('E5 rate–distortion: frozen tokenizer reconstruction',x=.06,ha='left',fontweight='bold',fontsize=14)
fig.text(.06,.035,'Fixed 10% population · seed 42 · true route and point counts supplied (oracle support)\nDescriptive validation only; no LLM generation, TEST result, cross-seed uncertainty, or matched-compute claim.',fontsize=9,color='#475569')
fig.tight_layout(rect=(.02,.12,.98,.91))
for suffix in ('png','svg','pdf'):
    fig.savefig(ROOT/f'reports/e5_rate_distortion_20261121.{suffix}',dpi=180,bbox_inches='tight')
print(json.dumps({'matplotlib':matplotlib.__version__,'input':str(report),'arms':len(rows)}))
