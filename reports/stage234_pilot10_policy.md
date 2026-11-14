# 阶段二、三、四切换为10%小样本

用户最新确认：后续每个实验只跑10%，暂不做全量。18个原表实验组统一使用configs/stage234_pilot10.json；新协议docs/stage234_pilot10_protocol.md包含完整方法和12项差异表。所有旧全量队列已主动停止，旧ChE3c全量训练取消于21/100epoch、5435更新；epoch21 checkpoint已核验保留，非工程失败、非完成。

固定seed42整trip SHA256抽样，Chengdu TRAIN51653/VAL2605；Porto TRAIN51377/VAL2422。全变体/任务/视图共用同城ID，保留原TRAIN/VAL用户隔离；TEST封存。归一化仅fit选中TRAIN。manifest生产6bcf6aa，两城各15个文件SHA与确定性抽样重放通过，耗时15.017/14.569秒；TRAIN统计覆盖2971708/2211241点。原GPS/数组/权重均留远端。

实际执行：stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2，生产Git07f1ae13910b315a8b9ccc34ab61fe66c643c4b5，GPU0；51653条TRAIN、100epoch/2600更新预算，快照2026-11-14T04:13:57.546017+00:00时20更新。新队列queue_stage2_pilot10_20261114_attempt2真实Python PID1193009，launch1，剩余5个tokenizer等待空闲卡；现0/8空闲（GPU0为本任务）。其余阶段的10%适配仍待完成，不代表全部实验已实现。

工程失败保留：两城E3-c pilot10 attempt1在配置深度guard处失败，耗时23.199/21.477秒，均CUDA前、0更新。修复真实Encoder.num_resolution检查并增加两城配置回归，07f1ae1；28测试12.96秒通过、5条原Transformer优化提示。显式E3-c attempt2，其余E3-a/b attempt1；队列遇新失败停止派发，不自动重试。没有覆盖失败输出、继承旧全量权重或声称小样本质量通过。

下一步：持续监控真实10%训练；继续适配自己的10% tokenizer编码、SFT、VAL和阶段三/四，沿原科学比较与泄漏控制。SFT预期Ch1616/Po1606更新，两轮micro2/有效64；并未实际启动。相同epoch或cap不表示相同实际token成本。Notion新看板18组+28运行=46唯一ID，23工程/数据完成、3工程失败、1全量取消、1pilot训练运行；正式假设结论0。

终次核验：2026-11-14T04:15:29.549682+00:00，已完成1/100epoch、30更新；epoch1 producer完整覆盖51653条，实际checkpoint SHA与manifest一致；本次未独立重放训练/重载tensor或验证resume。
