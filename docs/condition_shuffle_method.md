# 条件文本打乱：冻结生成模型配对评估（启动前）

目的：检验现有G-only在给定真实路线后是否利用出发时刻/日型/出行类型。两城分别评估，各用原64条VAL，不训练模型、不改变seed或挑选样本。源为sft_{city}_road_seed42；保存的LoRA与新词行全部冻结，普通base仍冻结。不是重新SFT，也不是HTP复现。

在同城64条的固定顺序上，NumPy独立Generator seed42017产生排列order，再设置donors[order]=roll(order,1)，保证一一置换且没有自己作为donor。将donor的(start_time,day_type,trip_type)作为联合bundle替换，保留目标trip的city、完整route、index及参考GPS。时间与日型保持相互一致；路线和时间/类型之间的自然关联被破坏，这正是干预。文本重新由同一generation_prompt构建，不从字符串局部替换。每条答案和参考轨迹不变，donor位置只存remote并报告SHA。可能有trip_type值相同，单独报告实际类型改变比例。不是打乱文字顺序，也不是路线打乱。

重载使用与训练一致的BF16 base factory、resize词表、PeftModel.from_pretrained。核对adapter SHA、corpus SHA、base manifest、tokenizer全部原子token ID及expanded vocab；随机base将额外校验初始全参数SHA，虽本轮源模型为预训练。保存的新词行覆盖其初始值，不重复投影。先复算原64条teacher-forced NLL，须与原值rtol1e-5/atol1e-6内相同；再用原seed42生成原前2条，要求生成文本逐字等于原记录。任一不符则失败，不能把重载差异记为条件干预效果。

通过重载检查后，重新seed42，使用完全相同generate函数在64条干预prompt上采样；temp.9/top_p.95/top_k0/beam1/max_new2048、路线语法及token-only GPS decoder不变。源生成器的前缀语法约束只用原route，不从真实点数/时长提供信息。decoder冻结同RQ best.pt，duration中心和本城采样间隔推断点数，不读真实时间锚点。所有参考GPS为原trip，不是donor。

报告全部8指标、PR-W、固定bins速度/最长停车/点数JS、有效率、token与延时、文本改变比例。描述性综合错误E=mean(T-JSD,S-JSD,Radius-JSD,PR-JSD,1−Gden,1−Gpat,1−Rden,1−Rpat)，报告(E_shuffle−E_original)/max(E_original,1e−6)，不设事后通过阈值。单seed64条边际分布不敏感可能掩盖条件差异；小变化不能证明完全忽略文本，大变化也不能单独证明语言推理或条件满足能力。完整route固定的结论不能推广到仅端点生成。词数/时间长度可能变化，报告实际生成token/耗时；不宣称实际推理成本严格相等。

| 方法组成 | 原G-only | 冻结条件干预 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 64条给定route的整trip生成 | 同index/顺序/参考GPS | 否 |
| 视图构造与覆盖范围 | 原VAL native参考 | 相同；同城metadata置换 | 条件配对变 |
| 输入特征与单位 | city/time ISO/day/type/route | 只联合替换time/day/type | 是，命名变量 |
| encoder/downsampling | frozen Qwen/LoRA/rows，RQ decoder | 所有权重不更新 | 否 |
| token时间/空间支持 | road/RQ4/16 duration桶 | 相同 | 否 |
| quantizer/codebook | 同frozen tokenizer checkpoint | 相同；不重新编码原始GPS | 否 |
| decoder与输出锚点 | token-only，无真实count/time | 相同 | 否 |
| 初始化与冻结模块 | 已训练final adapter | 重载、全冻结，NLL/前2条精确检查 | 无重新初始化训练 |
| reconstruction/VQ loss | SFT中不优化 | 不适用，无训练 | 否 |
| 新增loss与权重 | answer+EOS CE1 | 不适用，0优化步 | 是，纯评估 |
| 训练数据与超参数 | 1024/128步/seed42历史训练 | 0训练；shuffle seed42017/采样seed42 | 无新训练 |
| 评估对齐与指标 | 原64参考的边际分布 | 同原参考及所有指标，新增配对差 | 条件干预 |

Tokenizer输入local6米/秒、CNN stride8、两层causal context、四码表32/64/128/256、半开时长支持及GPS重建详见h2_generation_method；原训练损失、超参及8指标语义详见h2_sft_method。数据/生成GPS/adapter只保留4090s。
