# E5 全量 SFT 入口与 CPU 预检

这是实现组件，尚无实际完整 E5 模型/生产任务语料，因此本组件没有执行生产预检、1.7B GPU 工程或正式 SFT。组件测试不新增实验结果卡。原表实验名仍为 **E5 切分**；工程通过不代表 E5 假设成立。

## 来源与数据顺序

入口 `htp_reproduction.stage3_e5_sft_run` 独立认证自己的 E5 完整 100epoch 模型、显式期望规则/配对协议、完整任务语料及全部三分区逐行终态检查。只训练 TRAIN；VAL/TEST 仅核对来源，不参与 loss 或选参数。`road_only` 是使用同一组件的配对对照，不冒充旧 E3 训练。完整 frozen 分区为 Chengdu 516534/26058/60288、Porto 513770/24223/59778，单 seed42。

`VerifiedE5TaskDataset` 将物理分片行号映射到升序 frozen traj_id，随后使用共享 `full_epoch_update_indices` 的 seed42+epoch CPU permutation。每个 epoch 全覆盖一次，无重复/丢弃；保留最后不足 64 条的更新。记录原物理 ID、canonical ID、映射、prefix/target 长度以及每步/每轮实际 traj_id 顺序 SHA。Arrow cache 只留紧凑 token 列；默认最多完整 TRAIN 的分片，可显式设定更小的有界 cache 用于测试。

给定路线任务进一步要求已有本城完整 TRAIN E5 成本准备及其终态通过：所有 source/cache/tokenizer/code/output SHA、保存数组和全部统计复核，然后按 traj_id 核对本规则的每条真实 target token 数。`fixed8_road` 不是此入口的合法 E5 规则。这只是实际任务长度与自己的成本审计一致，不证明与另一方案的 token/GPU 时间预算相同。目的地答案严格一枚 road token+EOS，故不套用完整路线目标成本。

## 三种模式

- `preflight`：显式 `CUDA_VISIBLE_DEVICES=''`，检查每个物理 shard 边界映射后的 canonical 行、collator、两轮完整采样排列、两组最长样本索引；仅为来源认证加载冻结 CPU RQ。没有 1.7B forward/优化器。
- `engineering`：只在一张显存≤100MiB、利用率≤1%的空闲 GPU 上持共享逐卡锁并启动前复查。选完整 TRAIN 中最长 context 64 条及最长 target 64 条，canonical index 稳定处理平局。两次逻辑更新，保存 step1 的 adapter/optimizer/scheduler/RNG；重建模型、恢复 step1，再精确重做 step2。因此物理更新三次。另检验真实 BF16 GPU 上 dense loss 与 answer-only loss（rtol/atol 2e-4）、新增 token 参数有变化；回放 adapter rtol2e-4/atol2e-6、loss2e-4。工程选样不是正式训练的子集替代品。
- `full`：必须有同一 city/task/rule/model/protocol、数据顺序、源 SHA、base、配置和预算的成功工程记录。正式训练重新 seed42 初始化 base/LoRA/added rows，不继承工程权重。完整 TRAIN 两轮；Chengdu 每轮8071步、尾54，共16142步；Porto每轮8028步、尾42，共16056步。没有缩数据/改 epoch 的 CLI，也没有自动 full resume 或失败重试。

每500步及每轮末保存独立 checkpoint；沿用共享 SFT checkpoint 存储格式，其内部格式 kind 名仍含 stage2，但严格 E5 contract 绑定 rule/model/task/data/source。根 run kind 为 E5，不用于替代旧 E3 来源认证。最后保存 adapter、tokenizer、共享词表并复核全来源/base/code SHA。正式 SFT 的独立终态认证及生成/质量整合仍待实现，不能将产物直接交给只接受 E3 的旧终态/推理入口。

## 具体方法（记录标准）

| 字段 | E5 SFT 固定实现 |
| --- | --- |
| 样本单位 | 一条完整 frozen TRAIN 行程；目的地输入为先裁 floor(4N/5) 原始 GPS 再独立匹配/编码的已观察前缀 |
| 视图及对齐 | given_route 原公共条件按 traj_id 关联，答案来自本 E5 native 导出；destination prompt 在读取独立终点 road 标签前已构建，失败前缀保留共享失败标记；全 ID 覆盖 |
| 特征/单位 | LLM 接受共享 Qwen 离散词表，无直接 GPS 数值输入；上游 RQ 的原 MBR 归一化、percent/dxy 及 duration 秒语义见 E5 I/O 协议 |
| encoder/downsampling | Qwen3-1.7B 自回归 Transformer；输入 token 不截断、不再降采样；原 RQ 在语料制作后冻结 |
| token support | 同一路段 occurrence 内可含多个 duration+四级 code tuple；road_only 不细切；空路段/单点/零时间语义由已验证语料保留 |
| quantizer/codebooks | 上游4级 RQ，32/64/128/256、dim64；SFT 不更新 RQ。共享 road/duration/code token 均为原子 token |
| decoder/目标/GPS | 给定路线生成自己的 E5 序列+EOS；目的地一枚 road+EOS；此入口不执行 GPS 解码，不读取真值点数/时间作生成支撑 |
| 初始化/冻结 | 固定远端 Qwen3-1.7B BF16 base；共享 mean resize；仅 FP32 LoRA 和 added TrainableTokens delta 更新；seed42，全量训练从新初始化开始 |
| loss/权重 | CE 为一整个实际 update 的答案+EOS token loss 总和除该 update 监督 token 总数；prefix label=-100，但梯度可经上下文；不额外除梯度累积次数，无附加 loss |
| 超参数 | microbatch2、有效64、GAS32（尾批按实际条数/token）；2epoch；AdamW lr5e-4/wd1e-4/betas(.9,.999)/eps1e-8、clip1、warmup5%线性；LoRA r16/alpha32/drop.05，q/k/v/o/gate/up/down；non-reentrant checkpointing |
| 同时变化 | 只在上游 E5 规则/原语支持上改变输入输出长度；SFT 模型/目标/词表/优化预算沿用共享实现。相同更新步数不等于相同推理成本 |
| 评价/判据 | 本组件测 ID、覆盖、答案边界、loss 等价、checkpoint 回放和真实参数更新；正式率失真、码本利用率及同预算下游质量另测，数值科学 gate 未释放 |

## 调用模板

以下占位符须替换为已完成且已核验的真实远端路径；不是已执行命令。每次输出使用全新唯一 attempt 目录。`--tokenizer` 指自己的 E5 RQ 完整模型 run，不是 LLM tokenizer 目录。

```sh
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage3_e5_sft_run \
  --city chengdu --task given_route --mode preflight \
  --corpus <completed-E5-task-corpus> --verification <passed-task-terminal.json> \
  --tokenizer <own-complete-E5-model-run> --paired-protocol <frozen-paired-protocol.json> \
  --rule rule_gap30s --rules-config configs/stage3_e5_rules.json \
  --output <new-remote-artifacts-preflight-attempt>
```

GPU 工程使用同样来源加 `--mode engineering --gpu <physical-id>` 及对应单卡 CUDA 可见性；完整训练改 `--mode full --engineering-run <own-passed-engineering-run>`。所有命令经 uv frozen，源码先 Git 提交。不新增/重启旧复现队列，不终止任何外部作业。

## 验证边界

`test_stage3_e5_sft.py` 使用小合成 Arrow 语料检验 canonical 映射/完整终态字段/成本关联/损坏拒绝、工程来源约束、CPU 预检；使用真实 tiny Qwen+PEFT 在 CPU 上跑两轮含尾批更新并独立重放全部日志分母/LR/顺序、重载最终 checkpoint。完整 E5 模型认证在这些 dataset/loop 单测中不执行；它有独立来源组件测试。tiny CPU 不代表真实 1.7B GPU 工程通过，不代表全量 SFT 完成。正式实验仍需自己的完整 RQ/任务来源、空闲 GPU、科学协议及后续独立终态和推理整合。
