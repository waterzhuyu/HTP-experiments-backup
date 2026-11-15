# pilot10保存边界CPU方程分析组件

实现 `a6c71430004dd6b5a096aa02baa1d39b52a383eb`；新增模块、测试、协议3文件，4源码/uv闭包；128相关测试22.25秒通过，无warnings；新增52项8.32秒、首轮48项8.18秒通过，CLIhelp通过。原14/70/89、8训练各30、CPU88队列94pin不变。

当前仅实现与组件验证；无新review/生产分析ID/attempt/卡/queue，没有读取生产PT数值，未构造模型或执行forward/optimizer.step。原失败/已完成diagnostic/microtrace未重跑，release/rootcause仍false。

完整运行快照 2026-11-15T01:18:56.236938+00:00：

|城市/布局|epoch|updates|GPU|
|---|---:|---:|---:|
|chengdu/road_only|42|1110|0|
|porto/road_only|40|1050|1|
|chengdu/rule_gap0s|34|900|2|
|porto/rule_gap0s|36|955|3|
|chengdu/rule_gap15s|30|795|4|
|porto/rule_gap15s|32|840|5|
|chengdu/rule_gap30s|25|660|6|
|porto/rule_gap30s|25|655|7|

8训练真实running、GPU全占；各30current/producerGit源码及最新checkpointSHA通过，仅SHA无tensorreload/resume。CPU88真实waiting0/0，94pin和88历史核验；已拥有工序不可人工重复。六E3训练/CPU66已完成退出，原SFT失败queue仍停止1/0。Notion原方案/执行页/E3c/E5/原失败与microtrace卡已同步；E3a/b过时组摘要已纠正。分页100+15运行/18组133唯一IDhas_more=false，101完成5失败1取消8运行，无新卡。

# pilot10 SFT 保存边界的独立 CPU 方程分析

本组件只读已经完成的 microtrace，回答“保存的 clip/AdamW 边界值与独立方程有多大偏差、两条路径的已保存梯度差异能解释多少更新差异”。它不是重新训练、重放旧诊断、重复 checkpoint 加载审计或原根因修复。当前仅组件与测试；没有新 review、生产分析 ID、运行或结果。原工程失败、原 SFT 队列停止、根因与 release gate 保持 false。

## 三种计算

1. **Clip：**分块将全部 FP32 preclip 梯度转为 CPU float64，计算全局二范数 `N64 = sqrt(sum(g²))` 和 `c64 = min(1, 1/(N64+1e-6))`，比较 `g*c64` 与保存的 postclip。另用已记录 CUDA norm，在 CPU FP32 计算 `c32 = clamp(1/(saved_norm+1e-6), max=1)`，比较 CPU FP32 `g*c32` 与 postclip。前者包含归约/精度差异，后者不重做 CUDA 范数归约；两者均不声称重放实际 CUDA kernel。
2. **AdamW：**按 producer 用真实 optimizer 对象建立的 name→group/position/slot 映射，从每条路径保存的 before_optimizer、postclip 和 after_optimizer 读取值。独立 CPU float64 方程：`m'=β1*m+(1-β1)*g`、`v'=β2*v+(1-β2)*g²`、`p'=p*(1-lr*wd)-lr*(m'/(1-β1^t))/(sqrt(v'/(1-β2^t))+eps)`。逐参数比较预测 p'/m'/v' 与实际边界；只接受原配置 wd1e-4、betas(.9,.999)、eps1e-8、非 AMSGrad/非 maximize/capturable/differentiable、step1→2、保存的真实 lr。分析器不调用 torch.optim、optimizer.step、forward 或任何模型构造。
3. **配对梯度参考：**先要求两个 before_optimizer 的所有参数/槽/组/scheduler exact，ID/token分母/完整 name-slot 映射相同。对共同初态分别代入两条路径各自 postclip 梯度，比较 float64 预测差 `restored-continuous` 与保存的实际参数/动量差。它是给定边界条件下的参考计算，不是把已观察梯度当成已建立的原始因果解释。

所有比较均保存元素数、非exact数、maxabs、float64误差L2、按 `atol2e-6 + rtol2e-4*abs(reference)` 的超阈值数和maxratio。第三种计算的 reference 是“预测差值”，不是 adapter 参数本身，因此这只是沿用系数的描述性度量，**不能替代原 adapter gate**。即使全部 within tolerance，所有 release/rootcause 标志仍 false；float64 方程与 FP32/CUDA 的舍入/融合/归约顺序不同，偏差本身也不证明生产算子错误。

## 来源与生产准入

CLI只接收完整 `--review` 和 `--output`，不接受缩写、GPU、训练、resume 参数。未来必须先提交独立 review：`kind=explicit_pilot10_saved_boundary_analysis_review`、reviewed=true、new_analysis_id/output、microtrace/receipt 两个规范绝对路径、microtrace_run_sha256/receipt_sha256、完整52文件 producer_source_sha256、分析器4文件 source_code_sha256、非空 review_note、automatic_retry_allowed=false/sft_release_allowed=false/original_numerical_gate_resolved=false。本组件没有创建该登记。

来源必须是自己的 completed/replay_difference microtrace，立即restore数值exact、各gate false；其 exit0/no_matching_process receipt 同run SHA、Git、ID、路径且closed flags相符，实际 producer argv 已退出。完整52源码与 current 和 producer Git核验；完整22证据文件逐字节SHA核验；原失败run/state/stop三个来源SHA及停止审计冻结的 failure/controller 文件核验，原失败身份、停止状态和原producer/controller实际退出核验。该分析不会重审原GPS/完整模型/任务人口，也不把 receipt 的历史退出声明替代当前 `/proc`。

只有两个 trace 的 **8个边界PT** 使用 `torch.load(map_location='cpu', weights_only=True, mmap=True)` 只读消费；其余旧state/checkpoint文件仅SHA，不反序列化。trace内文件位置/SHA和run evidence映射一致；逐张量CPU FP32/shape/finite、完整参数/槽覆盖、bijection、step、组和scheduler边界认证。算术均out-of-place，float64临时计算每块65536元素，输入张量和磁盘字节不修改。内存映射不等于零物理内存；完整tensor比较和finite扫描仍读取边界数据。

未来示意命令（占位符，不是实际执行）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.analyze_pilot10_sft_saved_boundaries \
  --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/<new-review>.json \
  --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/<new-pilot10-analysis-ID>
```

ROOT cwd、clean Git/已提交review字节、空CUDA/CPU1、共享CPUslot非阻塞锁、所有同ID输出/队列历史不存在。独立目录exclusive建立；失败保留run与已生成小JSON，不自动重试。原输入/分析器源码完成后再次SHA复核，CUDA不能初始化。只写两个路径 reference.json、一个paired_gradient_reference.json和run.json，不写权重、梯度或模型。新实际运行仍需显式资源/历史/队列交接审核；当前E5 CPU88队列已经接管，不能抢占其worker或隐藏本任务argv/cwd。只在其无实际worker且CPUslot空闲的合适窗口执行，不能改94pin或将分析当成其88工序之一。

## 十二项方法差异

| 方法组成 | 已完成microtrace | 本独立分析 | 变化 |
|---|---|---|---|
| 样本物理单元 | 固定10% Ch TRAIN51653中最长context64/target64，重叠49、唯一79trip | 不重新读取样本；只读两条step2各64trip的已保存边界，ID与监督分母认证 | 无新人口或采样 |
| 视图覆盖 | 自己100epoch10%E3-c native/given_route来源、原完整点 | 不构建新view、不重编码；保持来源SHA链 | 仅读边界 |
| 输入特征/单位 | 原Qwen token/labels、FP32梯度及参数/槽 | 已保存FP32梯度/参数/槽、step/lr、原CUDA norm；无坐标/时间新统计 | CPU数值参考 |
| encoder/downsampling | 原Qwen1.7B/LoRA反向；RQ只作为任务来源 | 不构造或forward encoder/Qwen/RQ | 无新模型执行 |
| token支持 | 原duration/codes语法、answer+EOS、整update监督token归一化 | 仅绑定已存ID/token分母；不声称原人口重新认证 | 无token预算比较 |
| quantizer/codebook | 原E3-c 4RQ32/64/128/256 | 不加载或更新量化器 | 不适用 |
| decoder/GPS锚点 | 仅监督工程，无GPS生成 | 无LLM/GPS解码或VAL评价 | 不适用 |
| 初始化/冻结 | freshseed42，本诊断自己的step1恢复，BF16 base/FP32可训练参数 | 不初始化或restore模型/RNG；只读本已完成microtrace边界 | 无resume |
| reconstruction/VQ loss | 不优化RQ，原SFT answer-only CE | 不计算loss/反向 | 不适用 |
| 新增loss/权重 | 无新增loss | 独立clip/AdamW方程仅分析，不写回参数 | 非训练目标 |
| 数据/超参数 | 两逻辑三物理更新，原clip1/AdamW/warmup，threads2 GPU | 空CUDA CPU1，块65536，0模型/forward/optimizer.step；β/eps/wd/lr由完整边界校验 | 精度/计算顺序改变须明确 |
| 对齐/指标 | 逐micro摘要及4个边界比较、原adapter/loss gate | 同name/slot/element配对；CPU方程残差与配对差值残差、原系数描述性统计 | 不替代原gate/因果定位 |

## 验证边界与后续

测试有真实CPU torch AdamW/clip先lr0建立step1、再step2的两参数fixture，零/小/大梯度、foreach true/false、零lr、跨分块、epsilon/偏差校正手算；分别注入postclip/参数/一二阶动量变化。另接入既有tiny-Qwen两层40词表、3合成token行的真实microtrace及8个PT，读取器mmap/weights_only通路实际执行。生产Qwen1.7B/GPU数据未读取或执行。

来源准入测试以临时真实Git、52个明确合成源码、22证据文件和原失败/停止夹具；8个边界为真实小AdamW产物，其他PT为“不得反序列化”字节。验证SHA/Git/current/完整清单/receipt/trace绑定、真实 `/proc` 活producer拒绝、真实flock争用、existing output/queue history拒绝、失败证据保留。完整run成功测试的来源认证显式fixture替代，不冒充生产分析。

下一步在组件提交后，按实际队列/CPU槽/历史状态审阅新的独立分析ID再单次执行；若结果显示方程残差小，只能进一步收窄观察边界，不能宣称CUDA clip或AdamW独立等价、首个因果算子、原失败根因、SFT释放或实际tokencompute公平。仍需独立activation/backward定位或明确变量修复实验，禁止复跑已完成microtrace/旧诊断/CPU checkpoint审计或恢复失败SFT队列。
