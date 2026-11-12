## E-quant 快速验证完成：累计78条记录
新增4训练、4冻结probe、4冻结诊断；累计28训练/22probe/22诊断/6数据审计=78条。无HTP复现、无多seed；每个训练1024/256、seed42、5ep。源码9dd6f33，Porto FSQ及后续评估8339dfa（仅报告/文档增量）；31 tests passed in11.48s。
单VQ512/FSQ8³每road一个9-bit ID，原RQ4是4 ID/26-bit；两城逻辑token分别减少37.70%/32.60%。这不是等容量或实测LLM加速。
FSQ重构：Chengdu88.252m（RQ88.117，+0.15%）、Porto42.371m（RQ45.950，−7.79%），PPL163.579/179.668。内容清空使GPS误差+41.56%/+100.22%，说明重构确实依赖内容。但对RQ的R_T_P线性probe，速度MAE上升10.46%/23.23%，停车上升14.22%/20.43%。VQ两城GPS上升5.57%/16.36%，速度MAE上升13.14%/27.84%；Porto停车也上升30.10%。
四配置都未过预注册总gate；不能用单模型对R_T的子门槛通过替代对RQ保留门槛。保留FSQ率失真正信号，不据此推断所有VQ/FSQ或其它容量失败；本轮不追加seed、扩词表或调阈值。
下一步优先补H2生成闭环，以已通过筛选的RQ绝对local_motion+aux作为主tokenizer。已在3090s找到现成Qwen3-1.7B（config Qwen3ForCausalLM，28层/hidden2048，tied embedding，BF16），源12文件SHA已算出。正在复制到4090s:/workspace/guozuyu/htp_models/Qwen3-1.7B；目标目录只有传输完成才由.incoming原子更名，完成后必须逐文件sha256sum -c校验，不可把目录存在当作权重完整。此时尚未进行LLM训练或生成。

## 下一轮交接

当前全部tokenizer训练/探测/诊断已终止，GPU5/6/7空闲，0–4有他人负载。开启新任务前重新检查。原3090s代码未改，已有stage_1 untracked文件全部保留。

权威代码4090s:/workspace/guozuyu/HTP-hierarchical-tokenizer；当前新模块scalar_quantizer.py、泛化的model/segments/train/probe/diagnostics；报告quantizer_report.py可重算六项gate并断言constant/R/R_T完全一致、缓存hash一致。单VQ仍调用原RQ类一层；FSQ遵循官方JAX tan-bound而非atanh，3标量混合进制ID。所有stage共享方法保持，测试31项含全格点往返、NumPy公式对照、梯度、共享初始化/RNG、codec、evaluate/probe smoke。

H2主候选：artifacts/pilot/{city}_road_motion_aux_seed42/best.pt；训练571052e，mean probe两城主要运动门槛已过。不要因E-quant失败重复RQ训练或默认改变门槛。若比较新road8与road支持，需要同local6+aux训练并单独预注册，不能用早期弱GPS输入配置混杂比较。HTP复现按用户要求继续跳过。

LLM资产源3090s:/workspace/guozuyu/HTP/models/Qwen3-1.7B，3.8GiB，12个文件；source sha256sum结果保存reports/qwen3_1.7b_source.sha256，无原HF commit元数据，按具体文件hash标定，不捏造upstream revision。原HTP stage2_main.py可读作参考，但不能照搬未审计的token训练/label mask。后续检查：tied embedding新增token可训练、LoRA保存新增embedding/LM head、推理chat template、回答mask、grammar、checkpoint保存/重载一致。

模型传输命令为本机tar流：ssh 3090s 'tar -C /workspace/guozuyu/HTP/models/Qwen3-1.7B -cf - .' | ssh 4090s bash -c(建专用.incoming、tar解包、成功后mv)。没有模型权重落本机。正在运行的exec session为22792，必须先write_stdin轮询同handle；观察超时不是失败，不要重复传输。sha源计算session13988已完成。最后观察incoming约265MiB并增长、session22792存活，传输受本机链路带宽限制。两台间直接SSH未配置可用认证（4090→3090 IP已识别但publickey/password拒绝；3090→4090 host key未配置），没有改authorized_keys或拷贝私钥。

传输完成后的验证：cd /workspace/guozuyu/htp_models/Qwen3-1.7B；sha256sum -c /workspace/guozuyu/HTP-hierarchical-tokenizer/reports/qwen3_1.7b_source.sha256。全12项OK后再UV加载并检查tokenizer/model。若仍传输，可先写/测新序列语法、训练语料编码、duration-only生成decoder与评测，不能读取尚未完整的权重。

完整目标仍含H2正式生成/先截GPS重编码前缀任务、H4联合SFT及随机/预训练和连续输入对照、teacher/style/detail/content/POI及相关评测。当前只完成若干tokenizer短训筛选，不可标goal complete。CRS外部核验、原map matching对完整trip依赖、车辆隔离但共享道路、真实点数oracle等界限必须在生成实现中逐项处理和报告。
