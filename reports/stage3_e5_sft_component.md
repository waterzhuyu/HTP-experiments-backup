# E5 SFT 入口与全量数据顺序实现记录

实现提交 `3eafc10a10e875af6d420e2e98463e0c55c51e5d`。本组件未执行实际 E5 生产预检、1.7B GPU工程或全量SFT；没有新增实验运行卡。`E5 切分` 组保持实现中、科学结论未检验。

新增 canonical traj_id 索引、完整三split任务终态认证、给定路线真实TRAIN目标长度与同规则完整成本审计关联；独立 preflight/engineering/full 入口保持共享模型/优化/损失。正式全TRAIN两轮，seed42，micro2/有效64，尾批保留，工程来源严格一致且正式重新初始化。每500步及epoch独立checkpoint，无自动full resume。详见 [具体方法及12项差异表](../docs/stage3_e5_sft_protocol.md)。

`uv sync --frozen` 96包检查通过；冻结锁未改。83项相关测试9.63秒全部通过，CLI帮助30行成功。测试命令、文件SHA见同名JSON。合成Arrow源+真实tiny-Qwen CPU训练证明两轮索引/尾批/答案token分母/LR/最终checkpoint重载；共享核心测试包括所有可训练参数dense/sparse梯度及RNG恢复后下次更新一致。它们不证明真实1.7B GPU工程或全量E5质量。

08:06+08实际核验：7队列/proc argv/cwd和固定源码SHA正常，launch数encoding2/tasks6/其余0；0/8空闲。ChE3c GPU0训练13/100epoch、3385更新，epoch14已196608条；epoch13全516534唯一TRAIN、9079micro、1722.052382秒、loss1.3302821832（recon1.3202743055+RQ0.0100078792）。epoch13实际checkpoint167325961字节、SHA `85a8dad30d34cbde8039966548a02744f6543b1e962721408a5825d796dc1030` 与manifest一致。本次没验证full resume或重新加载全部tensor。证据 [runtime snapshot](stage3_e5_sft_runtime_snapshot.json)。

看板分页完结，无重复：18实验组+23运行=41唯一ID，21已完成工程/数据、1工程失败、1全量训练运行中，正式H2/E5结论0。E5组/原方案/执行页和ChE3c已有记录已同步，15分钟监控保持ACTIVE。没有恢复已取消独立HTP复现，没有重复完成的CPU准备。

下一步实现E5完整SFT独立来源与终态，然后接实际生成/GPS评价；自己的完整RQ/任务语料尚未产生，科学选择/公平预算/数值判据仍待固定。其余阶段三和完整阶段四继续待实现。

