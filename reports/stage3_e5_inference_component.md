# E5 完整VAL推理与目的地评价实现记录

实现提交 `8638c5b1430de2624b83c75bbf8c44beacce2b39`；52项相关测试8.04秒通过，两个CLI帮助通过，uv frozen 96包检查通过。新增独立E5精确SFT终态门槛、完整VAL raw生成/目的地排序、完整预测读取器与独立CPU目的地评价。无实际E5生产推理/指标，不新增实验运行卡。完整方法/12项差异表见[协议](../docs/stage3_e5_inference_protocol.md)。

完整VAL canonical ID/batch16/seed42，原采样参数与1024cap；cap仅来自两城E3/E5全TRAIN审计，E5 maxCh866/Po828，同cap不代表同实际预算。保存所有失败/未EOS/达到cap与尾批/尾分片；prefix-only模型输入。独立读取器核对全部来源、配置、ID/失败/route/生成文本与token标志、每batch实际token/padding/时间账目；目的地标签仅在推理结束后加载，完整road词表、失败/未见road和未约束诊断保留。

真实tiny-Qwen合成17条生成与1025目的地请求（147失败）实际经过Arrow产物/读取器/独立评分；隐藏答案改变不影响生成，重写SHA后篡改身份/route/文本/成本仍拒绝。上游认证/城市数量/decode词表/标签由夹具替代，未执行实际1.7B GPU或全量VAL。完整TEST CLI暂不放行，科学预算/判据冻结后必须继续接入，不能用VAL代替最终目标。

08:34+08远端实际7队列/proc argv/cwd及固定源码SHA正常，launch仍encoding2/tasks6/其他0；0/8空闲。ChE3c14/100epoch、3635更新、epoch15覆盖190464；epoch14完整516534唯一TRAIN、9079micro、1698.889586秒、训练loss1.3100441131（recon1.3000729917+RQ0.0099711225），不是质量结论。实际checkpoint167325961字节，SHA `b4c9c5ee322f136df79bff333dfd415e350590bf2b84d6e17e7494a9214a8455` 与manifest一致；没重载全部tensor或声称resume验证。[快照](stage3_e5_inference_runtime_snapshot.json)。

Notion E5组/原方案/执行页/ChE3c已有记录和15分钟监控已同步。看板18组+23运行=41唯一ID，无重复且分页完结；21工程/数据完成、1工程失败、1训练运行，正式结论0。下一步接E5自己的duration驱动GPS解码及生成质量；实际模型/任务/SFT/推理、公平预算/数值判据、正式TEST及其余阶段三/四仍需完成。

