# E3-b/E3-c 组件实现与工程核验

2026-11-14；状态：部分实现，正式实验未运行。代码 `9176d233d1776f22e94d50255ea28be7c65d996c`；完整方法与12项差异表见 `docs/stage2_causal_blocks.md`。

实现路段出现切分（b最多8点、c整路段、empty保留）、原权重块间因果编码、原四层RQ、原道路条件progress/dxy重构。新增可训练参数0；三次stride2按块执行，c的latent按有效位置均值汇聚。上游源码未改。

CPU检查：104 passed，40项新组件检查，27.09秒，66项原SiLU/nested-tensor优化提示。覆盖未来干预/零未来梯度、已闭合前缀重编码、跨trip/padding、空路段/重复出现/时间、单步优化、code重放、原8点特例。检查Git `630e3c301766b4bdafe607419e69a4c7a8eeb62e`，XML/日志位于 `artifacts/checks/stage2_blocks_attempt2/`。

首轮保留：Git `eb9e2fcc51019d90195f503c493fb87b29782427` 下39通过、1失败；短块奇数长度上采样混批误差最大0.1982504874。适配层在卷积前按每行长度清空无效重复尾点后通过；失败摘要在 `artifacts/checks/stage2_blocks_attempt1/failure_summary.json`，原终端输出在聊天工具记录。

两城真实checkpoint合成输入检查通过，耗时4.195秒、0 GPU小时。每城620个state tensor严格加载；29个合成点、3个块，未来/闭合前缀code变化0，重构全部有限，code重放完全相同。Chengdu/Porto参数量13856517/10148869，无新增；恢复hit计数后所有模型状态与RNG不变。仅读取真实trip/user元数据，未读GPS/time列，未做真实轨迹质量评测。详细SHA、命令和数值见同名JSON。

后续接入完整数据道路出现对齐与token预算审计、视图内匹配、交错语法和生成点数/时间→GPS接口，再冻结共同预算运行。数据仍为Chengdu516534/26058/60288、Porto513770/24223/59778，单seed42。新看板两项置实现中、结论未检验；18实验组、0正式运行记录。旧复现队列保持取消。
