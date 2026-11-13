# 单卡SFT检查完成与Porto自动衔接

UTC 2026-11-13T12:15:34.355686+00:00。0/8空闲；Porto100epoch RQ正在运行，已完成51epoch、12801更新，真实workers与queue逐命令行核验，详情同名JSON。当前目标active，原blocked属于历史资源状态。

Chengdu真实1.7B单卡工程检查Git d2c3651完成，64TRAIN/2steps/global64/pad765，loss18.392744，峰值allocated8248.98MiB≈8.06GiB，新token抽查更新0.000549316。11adapter文件SHA/396有限tensor/6源码SHA核验；已归档并同步Notion，176条/176唯一ID。不是完整SFT或Table1结果。

Porto衔接代码3813d2b，47项CPU检查通过，部署90239b7；uv55669/Python55672运行，等待100epoch RQ和launcher成功，随后checkpoint核验→完整语料→全TRAIN长度核验/64行工程切片→单卡2步pad876检查→完整SFT513770条2epoch/16056更新→CPU合并/单卡59778TEST生成/CPU解码评测。仅空闲卡，失败/未知attempt不重复启动。原3队列不重启。详细方法docs/porto_after_rq_queue.md及共享downstream/subset方法。

Chengdu队列现等待一张空闲卡后全516534TRAIN/2epoch/16142更新，再全60288TEST生成。全部seed42。四队列监控已写入ACTIVE每15分钟heartbeat；两城阶段0及H1-H4未完成。
