### 2026-11-15 00:16 只读重放差异分解

本次只读已完成独立诊断的4个JSON和当前源码；未加载任何.pt张量、未构建模型/optimizer，0 forward、0 optimizer更新、无新attempt/队列。原唯一诊断已结束，不重试；原工程仍失败，SFT/VAL gate=false。诊断ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`，producer Git `78497c2a613b0248266aaaf383d455500f74c0d8`；本次报告基于Git `797e330f96c0592006d88830a11b0f2ae4f82abc`。

| 张量类别 | 总数 | 连续/重放非逐值相等 | 超原容差张量/元素 | 与第二步前SHA比较 |
|---|---|---|---|---|
| LoRA A | 196 | 0 | 0 / 0 | 连续和重放两条路径的全部196张量都保持不变 |
| LoRA B | 196 | 196 | 22 / 27 | 两条路径全部196张量都发生更新 |
| 新增token参数 | 1 | 1 | 1 / 9331 | 两条路径都发生更新 |

合计仍为23张量/9358元素超原rtol2e-4、atol2e-6，未改变阈值。optimizer的197个exp_avg和197个exp_avg_sq非exact；唯一超同容差的optimizer叶是 `/optimizer/state/0/exp_avg`，shape[40024,2048]FP32，44个元素、maxabs1.3325363397598267e-5、maxratio3.164488574280436。其shape与新增token参数相同；现有JSON未保存parameter-name到optimizer slot的独立映射，不能只凭shape把slot0身份当已认证结论。

`train_update`在 `optimizer.step()`之前计算并记录clip_grad_norm_返回值。连续第二步57.61838912963867、重放57.61996841430664；所以观测分歧已经到达optimizer.step之前的norm结果。它仍不能区分原始累计梯度不同、norm归约不同或更早forward/backward差异，不能把原因定为AdamW加载或某个CUDA算子。已有loss标量一致不证明逐样本logits或梯度一致。196个A未改变同样不是完整梯度回放证明；当前PEFT源码默认LoRA B零初始化、原首步lr=0与此模式相容，这只是代码解释，不是对生产初值张量重新核验。

源码检查：`src/htp_reproduction/stage2_sft_core.py` 当前SHA与producer Git及诊断pin一致。每update先model.train与zero_grad(set_to_none=True)，同64行按micro2固定顺序，完整update监督token作归一化；逐micro BF16 autocast和loss.backward后clip1，再AdamW.step/scheduler.step/zero_grad。restore装载adapter/optimizer/scheduler后还原Python/NumPy/CPU/CUDA RNG；已保存的立即恢复4930数值叶exact与更新后RNG/frozen/buffer/mode/layout相等维持原结论。

当前安装PEFT0.17.1、Transformers4.57.6、Torch包metadata2.7.1（诊断实际torch2.7.1+cu126）。PEFT trainable-token路径把FP32 trainable rows `.to(W)` 转为base权重dtype再index_copy组装W，输入用F.embedding、tied head用F.linear；LoRA标准路径为B(A(dropout(x)))。这里只读取源码并记录SHA，没有比较实际BF16有效权重、逐micro激活/梯度、checkpoint反向重算或kernel选择，不能据index_copy/embedding/SDPA名称定根因。uv.lock已pin，当前安装文件SHA不补证诊断时包文件历史不变。

下一步诊断设计尚未实施/登记：新增独立模块和明确新ID前，保留本次原run与停止证据。维持原backend/dropout/dtype/容差和样本次序，采集第二步每micro的输入/labels与RNG、loss及关键梯度hash/finite/范数，在clip前保存对齐的累计梯度和参数名→optimizer slot映射，再分离clip输出与optimizer更新。这样才能判断首个差异出现在forward/backward、梯度累计/clip还是optimizer；若进一步改变backend或确定性设置，作为另一个显式变量记录，不能替代原协议结果。采样/拷贝本身改变时序必须保留局限。任何实际新GPU运行仍须先提交、测试、明确审阅新attempt和空闲GPU/CPU交接；本次没有创建或执行新attempt，也不释放两轮SFT/VAL。

00:14:13.220487+08完整snapshot：Ch E3-b88epoch/2288更新，Po E3-b89epoch/2314更新，最新checkpoint SHA通过（仅SHA，无tensor reload/resume）；原CPU恢复队列活24launch23receipt，Ch E3-a编码持续运行。00:16:18另实核uv2089184/python2089188 ROOTcwd、父1578424/2089184、startticks1126081351/1126081353和真实--output；不得把它的--tokenizer来源引用当a训练存活。tokenizer controller6launch正常退出、downstream已停并退出1/0，14/70/89pin未变，GPU0/6/7空闲但不绕过CPU兼容约束启动E5。TEST封存，无两轮SFT/VALraw/LLM/GPS质量。E5自身10%SFT/VAL与兼容调度、阶段三四七任务/比例/实际tokencompute公平和数值gate仍待推进。

只读输入SHA：

- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/run.json`：`3546b997e3d654d67831e9ceb0eaaa9261ccb6815587e2294cd355d7cb2a8301`
- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/immediate_restore_comparison.json`：`9f17755be48d53b3a3bc58870e80bd2f81e86bb9724be983f154b4193533505c`
- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/replay_all_state_comparison.json`：`0c4385ab5e0ffc12d2309c2a647b47d53f8f9d729182f9c097a5acf668fdefc6`
- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/replay_adapter_comparison.json`：`0fecc21ea1d9398ee7f71c40da492303f4abaa9f4aa2eaeb1b568ae787b8697e`

共享core SHA `e13e3244bddd7766b83c0b7c1a239e8b0823e236d478c66888ceed6c9e155e02`；uv.lock SHA `7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2`。

当前安装源码（只证明本次读取）：

- `/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/lib/python3.12/site-packages/peft/tuners/lora/layer.py`：`39e2f6908c9f3faf4d2de2b6ecfdf44c96d2cae67b8155ed1b51bc67fb25b734`，行256–272
- `/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/lib/python3.12/site-packages/peft/tuners/trainable_tokens/layer.py`：`c712382e1de4929844258832cbc0d18141f14f2336989603098015834459bc68`，行193–240

复核命令（在远端ROOT；只读JSON，不读取GPS或.pt）：

```sh
uv run --frozen python - <<'CHECK'
import json, pathlib, collections
p=pathlib.Path('artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1')
a=json.loads((p/'replay_adapter_comparison.json').read_text())['leaves']
f=json.loads((p/'replay_all_state_comparison.json').read_text())['leaves']
for name in ['lora_A','lora_B','trainable_tokens_delta']:
    rows=[x for x in a if name in x['path']]
    print(name,len(rows),sum(not x['exact'] for x in rows),sum(not x['within_tolerance'] for x in rows),sum(x['violating_elements'] for x in rows))
print([x for x in f if x['path'].startswith('/optimizer/') and not x['within_tolerance']])
CHECK
```

以上命令供重读，不是已执行新的模型或验证attempt。生产诊断完整命令、配置、样本选择与12项方法保留在 `reports/stage234_pilot10_diagnostic_launch_transition_20261114_2350.json/md`；完成证据在 `reports/stage234_pilot10_diagnostic_completion_transition_20261115_0003.json/md`。本分析无新实验卡。


Notion原方案/执行页/E3-c/独立诊断/原工程失败卡已同步；分页18组64运行=82唯一ID、has_more=false，55完成5失败1政策取消3运行；无新增实验卡。
