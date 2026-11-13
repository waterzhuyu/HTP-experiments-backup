# E3-c Chengdu 单卡训练工程检查

ID：stage2_chengdu_e3c_gpu_engineering_seed42_attempt1；状态completed；结论仅工程验证，不是H2结果。实际Git `d63ba00b37fe06996a35935fa17ffd59b68a37d6`，seed42，GPU0。

完整TRAIN516534条身份/路线/支持已核验，稳定排序选择最长8条（均200点），同一批执行2次更新。每步462个非空路段块、1600点。原同城100epoch RQ初始化，全部参数训练；FP32参数/BF16 autocast，AdamW lr1e-4、wd.01、betas(.9,.999)、eps1e-8、clip1，无scheduler；没有多视图、style、蒸馏或辅助loss。

块内卷积、块间因果注意力、3次stride2后每road occurrence均值汇聚为一个256维向量，线性64维后原四层RQ[32,64,128,256]，beta.25。decoder原权重按块重复/上采样，原全路线条件；目标是原归一化全路线比例逐点增量与度偏移dx/dy。总loss为点级两项MSE+原RQ loss。原始GPS只留远端；本检查未执行GPS/LLM质量评估。完整12项差异表见docs/stage2_native_and_codec.md及docs/stage2_causal_blocks.md；本检查额外将正式预算替换为2个工程更新，不能解释为正式小数据实验。

loss：16.2854309082→3.1798491478；裁剪前梯度norm897.851929/138.175125。encoder最大更新0.0002004057、第一码本最大更新0.0001997948；所有state有限，620项严格重载，code/percent/dxy/mask逐元素相同。峰值allocated1894.356MiB；GPU区间5.188秒（0.00144108GPU小时），含CPU准备总28.151秒。两次启动前检查GPU均1MiB/0%，使用逐GPUflock。

命令：`CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_gpu_check --city chengdu --variant E3-c --gpu 0 --output artifacts/checks/stage2_chengdu_e3c_gpu_engineering_seed42_attempt1`。输出 `artifacts/checks/stage2_chengdu_e3c_gpu_engineering_seed42_attempt1`，model.pt和optimizer_rng.pt均SHA核验；具体SHA、样本位置、配置和源链见同名JSON。工程权重不用于正式E3初始化。

下一步：完成共同预算协议和训练队列、前缀视图匹配与LLM数据集成，再全量单seed42验证H2。
