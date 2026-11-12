# 量化前绝对块位置消融

动机：Chengdu两种切分的TRAIN-kmeans模型在恒定GPS干预下仍有>91%完整tuple不变，重构几乎不变。位置/长度可能主导，不能因为码本健康就推进语义蒸馏或联合SFT。

只改变 `block_position=false`：去掉进入块间因果Transformer之前加的sinusoidal block index。保留decoder内部point/latent位置编码、两层因果attention、路段条件、duration、数据、TRAIN-kmeans初始化、loss、seed42、1024/256和5ep预算。主要架构从头初始化流程和随机数保持一致；去掉的是无参数加法。仅对整路段road组在两城各做一次，非多seed。

探索性预定义判据：所有码本PPL>=2且max_share<.95；GPS oracle RMSE相对同城road-kmeans不恶化>5%；恒定GPS干预后重构RMSE至少恶化5%才称当前decoder确实利用了GPS相关token信息。agreement变化仅辅助，不独立证明语义。若未通过，记录失败，不扩展昂贵SFT。

方法变更表：样本物理单元、native视图与覆盖、GPS特征单位、三次stride2与池化、token支持、四层RQ、decoder目标与时间锚点、TRAIN初始化/冻结设置、重构/VQ loss、新增loss（无）、数据与全部超参、评估指标与对齐均与road-kmeans baseline相同；唯一变更是encoder/context输入的绝对块位置加法被移除。无新增训练目标。没有动作语义标签、没有多任务或生成验证。
