# paired_h4_type_porto_joint_g2u1_seed42

预注册type干扰gate：未通过。

G错误E 0.215226→0.210942（-1.99%，上限+3%）；类型macro-F1 0.268189→0.133333（-13.486pp，要求严格改善）。64条有效=True。

任何一个子gate失败即本比例失败；不以其它比例的结果覆盖，不据单seed宣称统计显著。完整G八指标及速度/停车/点数/PR-W在各run，不能用E分数替代所有物理质量。

```json
{
  "analysis_git_revision": "877241872c320d8fc4b59e5ea71b994210473702",
  "joint": "h4_type_porto_joint_g2u1_seed42",
  "g_only": "sft_porto_road_seed42",
  "u_only": "h4_type_porto_u_seed42",
  "run_revisions": {
    "joint": "efa806bb95b6a32c71156cf4eab873f04576bf99",
    "g_only": "0088e0507002e0153dbc9146ee06898e9ead3f87",
    "u_only": "1f14e3d2208e84ac4f7d29b157c8a81c9beea8b2"
  },
  "generation_fraction": 0.6666666666666666,
  "task_counts": {
    "g": 683,
    "u": 341
  },
  "g_only_error": 0.21522588585892183,
  "joint_error": 0.2109419940730975,
  "generation_error_relative_increase": -0.019904166121692154,
  "u_only_macro_f1": 0.2681888363823515,
  "joint_macro_f1": 0.13333333333333333,
  "type_delta_pp": -13.48555030490182,
  "all64_valid": true,
  "generation_gate_passed": true,
  "type_gate_passed": false,
  "gate_passed": false,
  "shared_function_ast_hashes": {
    "generate": "4f7fd7fcaeb4c05a8fd7b083990e1c8bc194bd805cbf6719d288c45e255acc67",
    "resize_and_initialize": "b6241b98fb110af6c2014c8e7f0afebb0aa79f9af2eec44d1f2c1fad5038b931",
    "attach_lora": "9efb3a692b01d4415cc65927416cd255bd85d38a347405f632b3fe17b2f14346",
    "chat_prompt_ids": "929b2bcafd9b23c68e4d3bf8556c4c1c63ae8896691250fd4fd74bbeafa5d7f6",
    "type_prompt": "afe8677f1e9079894dd47da1372eb5098b3c35e3ee4bb1e6aaac7897a7b92343",
    "prepare_type_rows": "8cc3091e6b54442278c96193211c2ec391299b56eacfb6a6e56a80aea8d10c83",
    "evaluate_type": "3207693c21b0a14d4922584a938ed849d7e6dac140080f23af8ec07f1c11593e"
  },
  "controls": "same corpus bytes/labels, base manifest, total/trainable parameters, train/eval sample counts, 128 updates, seed, optimizer settings; actual task sample composition differs by design",
  "scope": "Single-seed type-only quick pilot, not all-task H4 or full-parameter scratch baseline"
}
```

# H4第一步：给定路线生成与出行类型理解的预算匹配pilot

启动前预注册。使用当前健康road绝对local_motion+aux1 RQ checkpoint，城市Chengdu/Porto；不将Porto road8负对照升级主候选。先比较G-only（已运行配置）、U-only、Joint 1:1。这里U只含出行类型，是H4多任务路线的最小干扰检查，不代表目的地/next-road/拥堵/异常停车/endpoint-only生成全部完成。E4尚未使用trip type弱监督，当前aux只监督物理均速/停车，因此类型标签仍可用于本次评估。今后若E4用此标签，必须调整用途，不重复用作未见标签评估。

## 数据、任务与防泄露

同cache的TRAIN1024、VAL256用户隔离，splitseed20261113，official TEST未进cache。G输入同H2：city、出发本地时间、daytype、trip_type、完整route，输出交错token全序列。U输入严格重新构造白名单：city、出发时间、daytype、**完整观察到的轨迹token序列**；输出numeric trip_type（Chengdu flag或Porto call_type，实际类别从TRAIN确定）。U绝不能复用G的prompt，因为G含type条件；单测修改condition.trip_type和G prompt时U prompt逐字符不变。U使用整个观察轨迹，不是前缀预测，已知全部运动/时长是合法输入。数字标签使用原Qwen单token，每个编码长度必须为1；prompt和pad掩码−100，数字与native EOS都监督。没有GPS解码、额外tokenizer损失或弱标签头参与U训练。

G/U视图来自同一1024trip，Joint仍只有1024训练样本而不是2048。用独立np.random.default_rng(42).permutation(1024)确定任务分配，前round(N*generation_fraction)个分配G，其余U；每个trip恰好出现一次、任务比例精确1:1=512/512。之后仍用原CPUtorch.Generator42 shuffle。G-only全部1024G，U-only全部1024U，Joint512G+512U；全部一epoch128 optimizer步、microbatch1×accum8。保存任务分配SHA及各task类别直方图；任务分配不扰动全局Torch/NumPy RNG。同总步数/总样本数，不宣称相同每任务样本数、监督token数或实际计算量。后续2:1/1:2必须独立记录实际整数分配683/341或341/683，不能悄悄增加总步数。

## 模型、loss与训练

base/词表初始化、PEFT tied input/output新行、LoRA、BF16 forward与FP32可训参数、AdamW2e−4/wd.01/clip1、恒定lr、无warmup、无early stopping、final adapter、decoder/encoder/RQ冻结完全沿用h2_sft_method。每run从同Qwen3 base独立初始化seed42，new rows seed1042；从来不由G-only adapter续训。RQs/roads/duration/markers词表完全相同。U的数字class与EOS属于原词表，原embedding/LM头基础权重冻结，但LoRA隐藏状态和新的轨迹输入行可训练。

L=(1/B)Σ_trip mean_{该task答案+EOS} CE，每sample均值等权。G平均长答案，U只有2个target token，因此相同sample权重并不等于相同监督token权重；明确记录，不事后调loss权重。G-only默认代码路径不改变；新分支只影响显式task=u/joint的配置。所有超长4096context直接失败，不截断。每run给出真实trainable/total参数数、task count、序列长度、优化步、峰值显存和时间。

## 评估与固定pilot gate

G-only/Joint：相同VAL前64、seed42、grammar、2048新token上限、采样与token-only decoder，8指标和物理分布完全同H2。U-only不执行无训练目标的G采样，generation_samples=0。U-only/Joint：VAL全部256，每条独立输入U prompt，在下一token logits的TRAIN数字类别集合内argmax，不把真实标签放进模型。报告macro-F1、accuracy、balanced accuracy、TRAIN-majority baseline、各split类别数、VAL未见类别数；类别约束合法率不作为能力指标。这里U eval不是teacher forcing预测答案。

探索性类型干扰gate预先定义：共同G错误分数 E 为8项的等权平均 [T-JSD,S-JSD,Radius-JSD,1−G-Den,1−G-Pat,1−R-Den,1−R-Pat,PR-JSD]，所有这些数值范围均为0..1，但权重是本pilot约定，不是论文原复现表。必须64/64生成有效且finite；Joint相对G-only的E增幅≤3%，分母max(E_G,1e−6)；Joint类型macro-F1必须高于U-only，且另报相对变化/百分点。任何一项失败就记录type-pilot未过，不修改阈值或以另一个ratio覆盖失败。单seed差异仅探索、不宣称统计显著。完整H4多任务总命题仍待其它任务和附加对照，不把这个最小pilot称为H4已验证。

| 方法组成 | G-only | U-only / Joint type pilot | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整trip条件→token序列 | 整trip tokens→type / 任务混合 | 是 |
| 视图构造与覆盖范围 | native整trip | 同trip，同冻结目标tokens，无重采样 | 否 |
| 输入特征与单位 | city/start/day/type/route | U仅city/start/day/完整tokens，不含type | 任务输入变化 |
| encoder/downsampling | 冻结CNN+causal64，Qwen28层2048 | 相同 | 否 |
| token 时间/空间支持 | road RQ4+duration16 | 相同；U数字来自原词表 | 答案变化 |
| quantizer/codebook | 冻结32/64/128/256 | 相同 | 否 |
| decoder 与输出时间锚点 | token-only GPS | U不decode；Joint G完全相同 | U不适用 |
| 初始化与冻结模块 | 预训练Qwen+随机LoRA/new rows | 相同独立从base开始，不接续G adapter | 否 |
| reconstruction/VQ loss | 不优化，CE | 相同答案均值CE | 目标内容变化 |
| 新增 loss 与权重 | per-trip CE1 | 同CE1，G/U按sample比例而非token比例 | 任务组成变化 |
| 训练数据与超参数 | 1024G/128steps | 1024U或512G+512U/128steps，其余同 | 每task数量变化 |
| 评估对齐与指标 | 64条G真实分布比较 | 同64G（Joint）+256U macroF1等 | 增U评估 |
