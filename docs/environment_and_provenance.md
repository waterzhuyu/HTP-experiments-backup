# 环境与来源

- 用户最终指令：不做HTP复现；不做多seed；先快速验证；允许空闲GPU并行。正式计算位置为4090s，原3090s目录未修改。
- 3090s主工作区HEAD `1294275d2bed5f9de86269ab285ff5e23828b947` 含历史实验且有untracked文件，未直接当作官方版本。`origin/main` 为 `66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75`，从Git bundle导出到独立项目 `third_party/htp`，原代码不修改。
- 新项目4090s `/workspace/guozuyu/HTP-hierarchical-tokenizer`；分支 `exp/hierarchical-tokenizer-20261113`。原始数据从3090s HTP/traj_data通过ssh tar流复制至4090s `/workspace/guozuyu/htp_data/traj_data`，未经本地文件存储。对两城traj/train_index/test_index核对SHA256，与来源一致。
- 官方参考未提供pyproject/uv.lock。以3090s `HTP-view-role-correction` 已有锁定环境为依赖起点，复制两文件后修改项目名/包目录为src，执行 `uv lock` 生成本项目锁，再 `uv sync --frozen`。没有pip install，也没有手动激活venv。
- 实测uv 0.12.9、Python3.12.3、torch2.12.1+cu130、NVIDIA driver580.95.05、GPU6/7均RTX4090 24564MiB。关键依赖版本由uv.lock冻结。pandas3.0.4存在upstream yanked提示；本流程使用整型时间戳和Arrow读取，没有使用其datetime功能；此提示保留为环境来源限制。
- 所有训练/测试通过uv run；env `CUDA_VISIBLE_DEVICES=6` 或7，OMP_NUM_THREADS=4、MKL_NUM_THREADS=4。启动时查询memory.used<=64MiB且GPU utilization=0，未停止或占用其他卡既有任务。
- 版本：01082eb为官方参考归档；ce787e5为初始新方案/数据/8项测试；f62216e为TRAIN-only残差kmeans初始化/9项测试；8d288f2为冻结干预/10项测试。后续commit在run-level记录中保存。
- 原始GPS、缓存、tokens与checkpoint均保留4090s且被.gitignore排除；reports/results只跟踪配置、聚合指标和hash，不跟踪GPS。

基本命令：

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
git status --short
uv sync --frozen
uv run python --version
uv run pytest -q
```

正式运行前Git必须clean，train/prepare/diagnostics自动检查；每次run使用独立输出目录，拒绝覆盖已有输出。原始失败实验不删除。
