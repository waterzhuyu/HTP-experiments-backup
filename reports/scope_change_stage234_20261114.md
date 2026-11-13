# 用户切换为直接阶段二/三/四与新结果看板

2026-11-13T16:26:00.594322+00:00：最新两条用户指令已应用。停止独立HTP复现，不再以阶段0/Table1/完整H1作为前置；完整数据、seed42和空闲GPU政策不变。

新看板：https://app.notion.com/p/8d739fde69a041eca9f50761c1646b5a 。18组=阶段二3+阶段三8+阶段四3及必做对照4；18唯一ID、均待实现/未检验，0条本轮真实运行结果。表名/预定方法/指标/依赖见configs/stage234_experiment_matrix.json，页面与视图ID见reports/stage234_results_board.json。旧181条仅历史，未迁移冒充结果。

旧三个队列已逐argv核对后SIGTERM停止。Chengdu在首次checkpoint500写完稳定后对自有torchrun152096发SIGINT，worker/launcher全部确认退出；18文件SHA、396adapter tensor、optimizer/scheduler/RNG保留，未做resume执行。run状态cancelled_by_user，不解读为算法失败；SIGINT前后原始run另存artifacts/queues/scope_change_skip_reproduction_20261114。Porto初次OOM输出保留，未启动的retry1已取消。

本次资源空闲卡：[]；无活跃本任务GPU训练。其它任务未触碰。15分钟monitor已改新范围并禁止旧队列复活；Notion原方案/执行页/阶段0页均同步并链接新看板。

FMM官方CPU容器已构建exit0，源码19ef34e1，镜像sha256:9a34272bdf240d33c625350a3e2196f5b63bbbcecf4986fe50db17c9c2fe3c29；没有真实匹配或质量实验。两城原道路图端点重建与原edge_graph均无多/少边（Ch39503道路/101376连接，Po10537/24487），属于只读基础设施审计。现有训练Python uv环境未改。

下一步先实现E3-b/E3-c，再按表逐个模块和统一多任务。现有H1组件可用于前缀安全评测；旧pilot不能取代原表方法。未实现项和阈值未冻结项在卡片中明确列出，不能把看板创建、构建或单测当实验完成。
