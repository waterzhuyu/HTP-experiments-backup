# E5 生成 GPS / 全量 VAL 质量组件记录

实现 Git `28e1349348a75baea38fb98ab208066b1945c798`，组件验证 **110 passed /13.51秒**，14条既有Transformer nested-tensor提示；两个CLI help各19行，uv冻结96包检查通过。源文件SHA及准确命令见同名JSON，详细方法与12项变更表见 `docs/stage3_e5_generation_protocol.md`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage3_e5_generation.py tests/test_stage3_e5_io.py tests/test_stage2_generation_metrics.py tests/test_stage2_generation_decode.py tests/test_stage3_e5_inference.py
```

测试真正执行随机原结构RQ→多unit GPS、Arrow1024+1、完整source消费/reference读取/评分：1025合成请求中2有效、1023无效/cap，另17全失败。全部保留失败分母、生成duration时间和road一致率，破坏ID/点数/时间/状态/统计即拒绝，工程错误不转成模型失败。生产上游认证明确替代；不等于实际E5模型或完整真实VAL指标。数据seed政策42；此组件无训练loss/optimizer更新，无实验输出路径或生产metrics，仅代码/测试临时夹具。

08:48资源核验0/8空闲、七队列真实argv/cwd/父进程与sourceSHA通过，启动数编码2/任务6/其他0不变。ChE3c仍GPU0运行，14/100epoch、3760更新，epoch15覆盖446464；epoch14checkpoint167325961bytes实际SHA `b4c9c5ee322f136df79bff333dfd415e350590bf2b84d6e17e7494a9214a8455`通过，未重载tensor/resume。快照 `reports/stage3_e5_generation_runtime_snapshot.json`。

Notion E5组/原方案/执行页/ChE3c卡与15分钟automation均同步，新看板18组+23运行=41唯一ID；21工程/数据已完成、1工程失败、1训练运行；无新增卡。正式E5训练调度/阶段二选择、公平预算/数值判据、最终TEST及其他阶段三/四仍未完成；E5实际解码/质量结果为0，结论未检验。原有队列文件未修改，无额外任务启动。
