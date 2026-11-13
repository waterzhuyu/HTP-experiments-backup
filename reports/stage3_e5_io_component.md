## 后续阶段变化

Chengdu前缀全602880条已完成并通过296chunk/source/code SHA核验；既有CPU队列接续完整目的地语料（ID stage2_chengdu_e3a_destination_full_corpus_seed42_attempt1，https://app.notion.com/p/417c24a261be815bb14bc89f5bcf15ff），生产Git5dd8ac4，uv797250/worker797253。看板更新为18组+22运行=40唯一ID：19工程/数据完成、1工程失败、2运行。

# E5编码/生成接口与全量TRAIN成本终态

接口Git140d1c1：73测试6.42秒；终态验证Git5dd8ac4：15测试0.46秒。两城完整TRAIN成本审计已完成并passed，各36文件SHA与完整ID/数组/统计认证，原逐点边界未独立重放。

30秒规则成本Ch+13.215547%/Po+7.252971%；60秒Ch+4.387019%/Po+1.735822%。不等预算，未执行E5模型训练或质量评价。看板18组+21运行=39唯一ID，18工程/数据完成、1工程失败、2运行。

# E5 真实编码与生成 token 到 GPS 接口

新增独立模块 `stage3_e5_io.py`；运行中的E5成本审计、阶段二训练和七个队列源码均保持不变。本组件接续原表“E5 切分”，不是新的实验名、不是正式效果结果；目前E5模型尚未训练，真实全量E5编码/LLM输出/生成评价均未执行。

## 真实 native 编码

`encode_e5_native_batch`只接受明确 `view=full_native`；prefix/删点视图必须先独立重匹配，函数直接拒绝把native布局裁成前缀。样本为完整已认证trip，ID唯一，全部GPS/时间/route/occurrence对齐。caller必须认证完整E5 checkpoint、固定规则、source SHA、完整分区，本函数不替代run级认证。

GPS按原固定MBR转FP32[B,T,2]；边界使用已冻结E5规则（Haversine米/真实秒，仅当前及过去观测），继承原road occurrence与点/时长守恒。模型必须为全部eval/frozen FP32的Stage2BlockRQVAE，原四层RQ(32/64/128/256、64维)和道路词表一致，CPU或单一CUDA设备。只调用encoder→RQ，原decoder目标percent_dist/dxy不进入编码；返回真实四层codes、点数/时长支持、原route和duration多tuple序列。量化器codebook_hit缓冲在finally恢复，避免冻结导出改变统计。没有损失、反向传播、优化器或权重更新。

## 生成支持只来自输出token

`generated_e5_support`支持每road occurrence多个带16桶duration的tuple，保留原route一次、空road、重新访问和零时长。每个duration沿用原stage2固定代表值D，公开cadence是Chengdu10秒/Porto15秒，相对起点0：
- k=floor(D/cadence+0.5)。第一非空块n=max(2 if D>0 else 1,k+1)，锚点0至D等距，正时长保留两端；
- 后续块n=max(1,k)，锚点previous_end+D*j/n，j=1..n，累计时间不在road或子块边界重置；
- D=0保留重复时间戳。空road无点、不增加时间。点数超过65536整条无效，不截断、不用参考点数修复。

`emitted_e5_support`只接受ID、实际answer_text、公开given_route、stopped_on_eos/hit_generation_cap。额外真值点数/时间/GPS/终点字段一律拒绝。given_route须与解析序列逐occurrence一致；只有EOS结束可解码，cap无EOS记录无效。parser拒绝越界码、缺少duration、错误语法和road改变；源记录字段/终止标志矛盾属于工程错误，不能吞成正常无效生成。

## 单trip冻结CPU GPS解码

`E5EmittedDecoder`固定CPU FP32、全部模块eval/frozen；继承原静态路网/MBR/TRAIN normalization校验。沿用E3-b/c的FP32经纬度、FP32 MBR先归一化顺序（不是legacy a的另一几何路径），decoder batch1避免跨trip padding。RQ码重放→原post-quant投影→按生成点数重复扩展→原block-local decoder→完整路径进度**增量**与dx/dy头。保留原vendor GPS逆变换（进度abs/cumsum/clip、道路插值、经纬偏移）与原完整route，不按细块重置进度。未新增s/l目标或物理辅助loss。

全decode显式禁用外层autocast，输出检查点/GPS/road/time形状一致、有限经纬度与合法范围，记录重复时间、segment-road agreement。模型非有限输出/非法GPS是InvalidGeneration；OOM/MemoryError、来源损坏、实现异常仍传播，不能丢行掩盖。生产runner随后应为每个无效trip保留null行和失败原因、全分母评价；本组件尚不负责完整生成run的身份/原始token IDs/来源链认证。

无细切（每road最多1tuple）时，本接口对全部16个时长桶的点数/时间与原E3-c完全相同；原尺寸模型的合成GPS输出与原decode_interleaved逐值相同。多tuple合成测试验证不重复road、不重置时间、保留零时长、只用生成支持，并执行原模型CPU编码/GPS解码。**合成接口测试不是本轮真实训练/生成实验，不新增运行卡。**

## 强制差异表

| 方法组成 | E3-c接口 | E5接口 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 原冻结trip | 相同 | 否 |
| 视图构造与覆盖 | native或独立重匹配前缀 | 本native入口拒绝部分视图，prefix另接 | 明确接口限制 |
| 输入特征与单位 | MBR GPS；生成代码/公开route | 相同，边界速度只影响layout | 仅layout |
| encoder/downsampling | 原stride2×3，块间因果 | 同一模型 | 否 |
| token支持 | 每非空road一个tuple | 同road多个规则子块tuple | 是 |
| quantizer/codebook | 原RQ32/64/128/256×64 | 相同 | 否 |
| decoder与时间锚点 | 原heads、生成duration/cadence | 相同公式连续累积多个tuple | 支持多tuple |
| 初始化/冻结 | 冻结对应完整模型 | 要求对应完整E5模型，当前未训练 | 未执行真实运行 |
| reconstruction/VQ loss | 导出/解码无loss | 相同 | 否 |
| 新增loss/权重 | 无 | 无 | 否 |
| 训练数据/超参 | 本接口不训练 | 不训练；真实全量seed42运行待接入 | 不适用 |
| 评估对齐/指标 | 全ID与失败保留由runner保证 | 相同要求；此处只合成接口测试 | 无正式指标 |

后续仍需自己的E5完整训练/终态认证、全数据导出与任务语料、完整SFT及生成评价接入；码率/失真公平配对和学习边界gate保持未通过，不能以本次代码检查释放正式结论。
