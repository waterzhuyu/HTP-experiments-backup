# H2新方案给定路线生成阶段结论（单seed42）

三组1024TRAIN/128步、VAL64真实生成已完成：Chengdu road、Porto road、Chengdu road8；全部64/64严格解析且GPS有限。原HTP复现按用户指令跳过。Porto road8第一层健康失败后在tokenizer层结束，未运行已备SFT配置；不将负对照包装成候选。

## 成都切分对照

|指标|方向|road|road8|
|---|---|---:|---:|
|T_Dist|lower|0.002723|0.024128|
|S_Dist|lower|0.020600|0.010947|
|Radius|lower|0.001552|0.026150|
|G_Den|higher|0.707497|0.519705|
|G_Pat|higher|0.205882|0.214022|
|R_Den|higher|0.785617|0.806479|
|R_Pat|higher|0.429150|0.459016|
|PR_Dist|lower|0.099642|0.127951|

road平均156.344token/12.062s；road8为193.297token/14.910s。road较road8实际token减少19.12%、耗时减少19.11%。两组仅共享2048上限，不是平均token或实际计算匹配，不能拿此结果宣称原H2的等预算HTP门槛通过。

road在T-Dist/Radius/G-Den/PR-JSD更好；road8在S-Dist/G-Pat/R-Den/R-Pat更好，不能说八项全面优胜。几何总体和成本支持保留road作为下一阶段主配置；真实语义/路线规划未被证明。给定route通过语法强制，road density用生成点的opath，EMPTY选择仍造成density偏差。

## 物理质量与codec损伤

- chengdu: PR Wasserstein 4.935m，真实/生成PR均值7.432/2.496m；speed JS 0.102301，最大连续stop时长JS 0.058236，点数JS 0.058153。生成均点数51.750 vs真实58.828；v>60m/s 3.11%，城市越界0.00%。
- porto: PR Wasserstein 3.678m，真实/生成PR均值5.451/1.772m；speed JS 0.083086，最大连续stop时长JS 0.146207，点数JS 0.037698。生成均点数43.859 vs真实41.203；v>60m/s 0.66%，城市越界0.00%。

真实token独立decode（不是LLM生成）也有PR-W 4.211/2.803m与PR均值缩水，说明确定性细节头本身有限；LLM预测又进一步损伤。生成点数、timestamps全部由duration中心/cadence推得，没有真实count/parity或时间插值。额外物理分布问题不能被64/64合法语法掩盖。

## 原始前缀理解

4个road/road8冻结probe均按先crop原始80%点再重编码。road的目的地R_P−R Acc1为成都−0.781pp/Porto−0.391pp；nextroad−0.413pp/+1.220pp，时间控制后−0.413pp/+0.407pp。没有稳定内容增量；meanpool classifier有较强的TRAIN road-label覆盖限制（目的地21.48%/53.13%），last-road距离baseline更强，不能泛化成所有任务/模型无内容信息。上游matcher来自fulltrip，仍非整个pipeline无未来信息。

## 可复现性与下一步

训练/推理Git0088e0507002e0153dbc9146ee06898e9ead3f87；源码/数据/adapter SHA和完整12表、命令、全部8指标见各run报告。配对报告机器验证共同配置、base manifest、cache、全体实际trip IDs及输入prompt逐项相同。每个run完整数据和checkpoint留4090。当前没有独立test/多seed/复现HTP。

H4先用健康road做type-only U/Joint干扰pilot，三个分支同128步，按预注册3%生成E门槛和类型F1增量判断；不提前声称完整H4完成。后续完整任务及random/continuous/teacher/style/detail/content/POI等继续待完成。
