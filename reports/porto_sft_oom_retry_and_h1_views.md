# Porto首次SFT失败、独立重试部署与H1视图组件

最新核验UTC 2026-11-13T15:42:33.287470+00:00。Chengdu全SFT真实worker152125仍在GPU0运行，快照340/16142步；Porto首次SFT因CUDA OOM失败并归档。GPU空闲列表[]。

Porto原训练启动时GPU2空闲，外部PID169662随后加入，OOM日志记录外部14.86GiB/余406.31MiB/请求642MiB；lastbar218、last run210。源码6项SHA未变；无checkpoint或adapter（首存500步），因此不声称resume218步。失败报告reports/htp_porto_full_sft_1gpu_seed42.md；Notion https://app.notion.com/p/417c24a261be81a3bcf5dc74153816e4 。看板181条/181唯一ID已查询核验。旧run和4项证据SHA保留，原afterRQ队列needs_review并退出，不重启。

独立queue_porto_sft_retry1已部署并核实uv234321/Python234324真实argv，状态waiting_for_one_idle_gpu。代码7d55629、部署f200427，30项CPU检查0.09秒通过、真实来源/旧进程退出preflight通过。新SFT htp_porto_full_sft_1gpu_seed42_retry1 / attempt resource_retry1，原base从头完整513770TRAIN/2epoch/16056更新，micro2×accum32/global64/seed42不变。完整成功后独立_retry1输出的CPUmerge、单卡59778全TEST生成、CPUdecode64/evaluation由同队列接管。不重跑RQ/corpus/smoke，不在忙卡启动；失败再停留证据，不无限重试。完整方法差异表docs/porto_sft_retry1.md；验证reports/porto_sft_retry1_validation.json。

H1视图组件代码23d810d，107项CPU合成检查10.55秒通过。先按原索引取前floor(4N/5)或0::2/1::2，再用原FP32 encoder/prequant/RQ重新编码；四层code及长度bits与官方完整调用一致。固定长度后缀坐标/时间变化不影响前缀P；全局完整encoder负对照确会变化。无共享端点补齐、无插值、无时间/完整路线/标签输入，所有模型state/CPU RNG不变，量化hitbuffer异常后恢复。未执行GPS解码、真实feature/probe或正式H1；R/R+P仍缺视图内独立map matching，不能宣称完整任务无未来泄漏。方法和12项变化表docs/h1_gps_views.md；来源/命令/SHA reports/h1_view_component_check.json。

Notion执行页和阶段0页已同步；15分钟heartbeat仍ACTIVE，prompt已更新到新retry队列和181条。原始GPS/大权重不离开远端。两城完整SFT/生成/Table1以及正式H1-H4仍未完成，目标继续。
