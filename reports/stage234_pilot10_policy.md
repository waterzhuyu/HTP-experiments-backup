## 2026-11-15 20:16+08 E5 Chengdu gap0 given_route terminal and CPU preflight completed / prefix80 encoding running

2026-11-15 20:16+08实核：Chengdu E5 rule_gap0s pilot10 given_route任务独立终态于20:07:40 passed并真实退出，990.2921967338771秒，Git066bf79b864216d1b0c7d25c2467d1d608a5fd3d；57完整源码current+producerGit一致，全部TRAIN51653/VAL2605共54258行原Qwen text/token/ID/边界/统计重建通过。runSHA d8edbe872c9fb6b49223551ced9e4eafec9769a0e010f2bc541a93b557f598c7，exit0receiptSHA 158878a2d8ac63f765cc683599159d0b9b65af0feacb6ca7e51505cd4ef17b59。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

自己的given_route SFT CPU预检于20:15:41 completed并真实退出，452.61140402033925秒，Git32c89f778739c5e71a2640320baa34871f71c22f；63完整源码相等。102 reader边界、两轮各51653完整canonical ID排列/808组尾5，每轮监督10029945、context20473299，两轮监督20059890；逐ID目标长度与自己的gap0 TRAIN成本一致。1616更新仅未来预算，无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA cf6281338ff10774c3f8bcb595f21031813c9b1324249b721db72303601c9e54，exit0receiptSHA 81d2731e4796683a6bb8c146d2beec55c2b82ae6954324d51575083c2029057d。

CPU88 recovery attempt2自动20:15:49.735879+08启动自己的prefix80编码，Git32c89f778739c5e71a2640320baa34871f71c22f。20:16:18完整snapshot核验uv3225940/python3225943、父2853959/3225940、startticks1133363628/1133363631、ROOTcwd/完整--output/空CUDA/线程1；45完整源码current+producerGit一致。固定TRAIN51653/VAL2605先抽trip再原点[0:floor(4N/5)]prefix，own100epoch10%模型+passedCPU终态，CPU1 FP32 batch1重新encoder/RQ forward和开放尾块；旧独立prefix匹配按SHA复用、失败保留、2048+尾453/557。仍running，无completed/独立消费/receipt。

恢复队列26新launch/25新receipt+3已有接纳，59ID尚未派发。旧attempt1仍stopped3/2且第三旧receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。本次8GPU均1MiB0%、compute-process实际空，但sharedCPUslot由prefix编码持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 20:01+08 E5 Chengdu gap0 given_route corpus completed / task terminal running

2026-11-15 20:01+08实核：Chengdu E5 rule_gap0s pilot10 given_route语料于19:50:38.483754+08 completed并真实退出，831.5077871475369秒，Git ddea4504731c930f1fa0b6c76cf4018585f72f6f；55完整源码current+producerGit一致。固定TRAIN51653/VAL2605，51/3共54 parquet片、尾453/557 SHA另实核。TRAIN target均值194.1793313069909/max822、contextmax1281；VAL target均值192.9619961612284/max850、contextmax1224，无截断。只读公开route desc不读旧answer，自己的10% native codes目标；无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA24bf457e52d5b3f7e90a88b7c7a0429e6fe7acdc3b9c36aaa4c9ede3d63c2231，exit0receiptSHA3a3ab7a2dfe2c210a3d91a2c9063d366785c15d4b4a6233b2c4411925a377e44。

CPU88 recovery attempt2自动19:51:10.657471+08启动自己的given_route任务独立终态，Git066bf79b864216d1b0c7d25c2467d1d608a5fd3d。20:01:26完整snapshot核验uv3204634/python3204637、父2853959/3204634、startticks1133215631/1133215634、ROOTcwd/完整--output/空CUDA/线程1；57完整源码current+producerGit相等。将用原Qwen tokenizer逐行重建全部54258行prompt/answer/text/token/ID/监督边界/长度/统计及SHA；仍running，无passed或receipt，非encoder/RQ/FMM独立数值重放或LLM/GPS质量，不提前SFT。

恢复队列24新launch/23新receipt+3已有接纳，61ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30及新96pins未改。8GPU各9662MiB被其他任务占用、0idle，共享CPUslot由任务终态持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 19:37+08 E5 Chengdu gap0 native encoding and consumer completed / given_route corpus running

2026-11-15 19:37+08实核：Chengdu E5 rule_gap0s pilot10 native编码于19:26:47.630127+08 completed并真实退出，2359.4555513914675秒，Git3c8e2d555b7a8ba4c7330b2bcaef4a0d615d1b58；45完整源码current+producerGit一致。固定TRAIN51653/VAL2605全部encoded，missing_match_input0；原点2971708/148462、RQ tuples1391867/69573。26/2共28 JSONL分片、尾453/557 SHA另实核。runSHA e7a7444f2aeff2d09453e01484cdca74b98a14e68ee8f7daf9238ad0c75f7d34，exit0receiptSHA fdf46111fc114a3427c009ee43daa17fce84084ee2aa2164477412359e13b72a。full_native仅视图名，仍固定10%，自己的100epoch10%模型真实CPU encoder/RQ forward，无旧全量codes替代。

native编码独立消费于19:36:18.551009+08 passed并真实退出，557.9057985395193秒，Gitddea4504731c930f1fa0b6c76cf4018585f72f6f；46完整源码current+producerGit相等。全部54258 canonical IDs/原GPS指纹/route/点数/时间/同规则块支持/失败/grammar/码本统计及来源SHA核验。runSHA9ef045a93da78dc734ab7ddc6a1fdafb776457327a66fcd414aa70625a8074b5，exit0receiptSHA89abf173426f9bd5b9de74b4827a7b87a04f80f0714a352d241da7e31c683f2b；非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

CPU88 recovery attempt2自动19:36:46.976447+08启动Chengdu gap0 given_route任务语料，Gitddea4504731c930f1fa0b6c76cf4018585f72f6f。19:37:25完整snapshot核验uv3186227/python3186230、父2853959/3186227、startticks1133129293/1133129295、ROOTcwd/完整--output/空CUDA/线程1；55完整源码current+producerGit一致。固定TRAIN51653/VAL2605，canonical1024+尾，旧公开route desc只读、不读旧answer，自己的10% native codes为target，原Qwen tokenizer；仍running，无completed/任务独立终态/receipt，无1.7B权重forward/optimizer。

恢复队列23新launch/22新receipt+3已有接纳，62ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU各9662MiB被其他任务占用、0idle，共享CPUslot由任务持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 18:47+08 E5 Porto road_only CPU11 completed / Chengdu gap0 model passed and native encoding running

2026-11-15 18:47+08实核：Porto E5 road_only destination任务独立终态于18:35:02 passed并真实退出，888.4268587902188秒，57完整源码current+producerGit一致；全TRAIN51377/VAL2422共53799行原Qwen text/token/ID/边界/统计重建，TRAIN307/VAL17失败保留。runSHA 6635ca5f367e6b1197fccec59ae87c81966e5e8ef70effdf8921a5c58b361dcc，exit0receiptSHA 1eb8b8f74015a583e8d02ccbb0cd79ccbd8b360178d3468127695be609e44abf。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

随后自己的destination SFT CPU预检于18:41:59 completed并退出，380.09645860642195秒，Git3c8e2d555b7a8ba4c7330b2bcaef4a0d615d1b58，63完整源码相等；102 reader边界、两轮各51377完整canonical ID排列/803组尾49，监督102754/轮205508两轮、context13103918/轮。1606更新仅未来预算，无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA 28dce839659bdf54cafe49b316ceb2234795637bd16bf185010700b08758e8d7，receiptSHA f30513fabc2b23539c044787632b512a54fdbf1acf22c1a1ce2266321739b69b。两城road_only各11个CPU工序现均完成，不是SFT释放。

Chengdu E5 rule_gap0s模型CPU终态于18:47:10 passed并退出，291.7112384606153秒，Git3c8e2d555b7a8ba4c7330b2bcaef4a0d615d1b58，34完整源码相等；worker认证268来源文件，100epoch/2600updates、每epoch51653完整TRAIN及1391867 RQ支持，final=epoch100、615FP32参数613AdamW槽2无槽、LR通过。runSHA bd9d836d33dd3f94e03af2c5879c27fba71b7aeeb3013e8b4e52f9fcdf33ae15，receiptSHA 2361d9464cc6e8f3a377b0bd8e15bf69f96499bec5b9ea7073e831d6c4c767e0；modelSHA2554b201209f0ba124b5e8ed5599c87fee3db879cdcea0351b451f74c9d59a82。前99checkpoint仅SHA/metadata、CUDA RNG仅格式，非数值训练重放/resume。E5训练起点nativecache有pin，不补证旧E3历史。

CPU88 recovery attempt2自动18:47:28.175140+08启动自己的rule_gap0s full_native编码，Git3c8e2d555b7a8ba4c7330b2bcaef4a0d615d1b58。18:47:30完整snapshot核验uv3134015/python3134018、父2853959/3134015、startticks1132833423/1132833425、ROOTcwd/完整--output/空CUDA/线程1，45完整源码current+producerGit一致。固定TRAIN51653/VAL2605、自己的100epoch10%模型+passedCPU终态，CPU1 FP32 batch1按gap0规则重新全原点encoder/RQ forward，2048+尾453/557，失败保留；full_native仅视图名。仍running，无completed/独立消费/receipt。

恢复队列21新launch/20新receipt+3已有接纳，64ID尚未派发。旧attempt1仍stopped3/2、旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU各9662MiB被其他任务占用、0idle，共享CPUslot由编码持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 18:31+08 E5 Porto destination corpus completed / independent task terminal running

2026-11-15 18:31+08实核：Porto E5 road_only pilot10 destination语料于18:19:36 completed并真实退出，762.9538628552109秒，Git47ffb3dcb777645cec854a210aef60284c82b4c9；55完整源码current+producerGit一致。固定TRAIN51377/VAL2422，51/3共54 parquet片尾177/374 SHA另实核，TRAIN51070matched+307失败、VAL2405matched+17失败全部保留；target全road+EOS两token，TRAIN/VALprefix均值253.0541682075637/245.89099917423616，contextmax693/650，无截断/1.7B权重forward/optimizer，actual_budget_matched=false。runSHAe75294699276b7bfd3d34f617397b8271ffb4617afb138c74c869c4f18f6c55d，exit0receiptSHAc92c6f5d4329df9e6079aedef0801c307bb28bbd38807d66cb4570d32df63dbe。

CPU88 recovery attempt2自动18:20:14.316780+08启动自己的destination任务独立终态，Gitf329f52cfeca7431d8f6a8657aca4fa9261a9131，uv3103902/python3103905，父2853959/3103902、startticks1132670034/1132670037、ROOTcwd/完整argv/空CUDA/线程1核验；57完整源码current+producerGit一致。18:31:23快照仍running，无passed或receipt，将原Qwen tokenizer逐行重建53799行text/token/ID/边界/统计，307/17失败保留；非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

恢复队列18新launch/17新receipt+3已有接纳，67ID尚未派发。旧attempt1仍stopped3/2、第三旧receipt缺失；独立adoption SHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23冻结机械SHA/316来源并集不变，原14/70/89/94、八训练各30与新96pins未改。8GPU各9662MiB被其他任务占用、0idle，共享CPUslot由任务终态持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存；无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 18:07+08 E5 Porto prefix80 encoding completed / independent consumer passed / destination corpus

2026-11-15 18:01+08实核：Porto E5 road_only pilot10 prefix80编码于17:56:51.871751+08 completed并真实退出，1862.9588788487017秒，Git 6e6a8e86945873d7f735feb5d10119e6bef12a4e；45完整源码current+producerGit相等。固定TRAIN51377/VAL2422，TRAIN51070 matched+307 unmatched_disconnected、VAL2405 matched+17失败全保留；前缀原点1748456/80547、RQ tuples1066949/48455。26/2共28 JSONL分片尾177/374 SHA另实核。runSHA 9f51e98e3d4d9af5334ae26c250d3ba8ad9f329bec6aa266698a94cbfa602a45，exit0receiptSHA 0a0e8f60e34aa8d0685fb1f1c70d2c5c109d2e40a15a57ebea591e71c856d018。

18:07+08更新：prefix80独立消费于18:06:15.799414+08 passed547.0781151615083秒，uv3077125/python3077128真实退出；46完整源码current+producerGit相等，全部53799 canonical IDs/原GPS指纹/route/support/time/失败/grammar/统计和SHA核验。TRAIN307/VAL17失败保留。runSHA a5f245d40f8bb094bd36c7c015864e3a68ed067d14caacabe92becc9a9cc2442，exit0receiptSHA 52a82937974a15f0c9ee9f070a852c34cc6616b36225aac8cd334b100d359dde。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

CPU88 recovery attempt2自动18:06:53.201779+08启动 stage3_porto_e5_road_only_pilot10_destination_corpus_seed42_attempt1，Git 47ffb3dcb777645cec854a210aef60284c82b4c9。18:07:12完整snapshot实核uv3088366/python3088369、父2853959/3088366、startticks1132589930/1132589932、ROOTcwd/完整--output/空CUDA/线程1，55源码current+producerGit相等。固定TRAIN51377/VAL2422，prefix prompt先构造后读独立road标签，不读端点坐标/全TRAIN class support，307/17失败保留；road+EOS两token、canonical1024+尾。仍running，无completed/任务终态/receipt，无1.7B权重forward/optimizer。

恢复队列17新launch/16新receipt+3已有接纳，68ID尚未派发。旧attempt1仍stopped3/2且第三旧receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23机械冻结SHA/316来源并集不变；原14/70/89/94、八训练各30及新96pins未改。8GPU各9662MiB被其他任务使用、0空闲，sharedCPUslot由destination任务持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 17:31+08 E5 Porto task terminal passed / CPU preflight completed / prefix80 encoding

2026-11-15 17:31+08实核：Porto E5 road_only pilot10 given_route任务独立终态于17:19:26.357519+08 passed并真实退出，847.9027067199349秒，Git b1b66a61018bd17a97eaec378fd49092cc3b5cde；57完整源码current+producerGit一致。全部TRAIN51377/VAL2422共53799行原Qwen prompt/answer/text/token/ID/监督边界/长度/统计重建通过。runSHA c58f64e1bb742a93494f4596c11196f84a68c994ee7a1fdc80cd7e00ec72b51b，exit0receiptSHA 9de0630403f66db36e14559b18a2c0f0a9d5f5a670f185a3e0b3328711e5c1c5。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

Porto stage3_porto_e5_road_only_pilot10_given_route_sft_cpu_preflight_seed42_attempt1于17:25:18.173522+08 completed并真实退出，337.93189418129623秒，Git 6e6a8e86945873d7f735feb5d10119e6bef12a4e；63完整源码current+producerGit一致。102 reader分片边界、两轮各51377完整canonical ID排列、每轮803组尾49通过；监督12108002/轮、24216004两轮，context25936171/轮，逐ID目标长度与自己的road_only TRAIN成本一致。1606更新仅未来预算，无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA 00f46d8f416ceff04dd4c38c1991b17087d286377b0d2df2cf1b4fd44cafc87e，exit0receiptSHA 95fd8a31560b8cefaf067a173d7175feff206a8f7155bb5f3ebc3ccdcb24f170。

CPU88 recovery attempt2自动17:25:48.913439+08启动 stage3_porto_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1，Git 6e6a8e86945873d7f735feb5d10119e6bef12a4e。17:31:14完整snapshot核验真实uv3036779/python3036782、父2853959/3036779、startticks1132343551/1132343554、ROOTcwd/完整--output/空CUDA/线程1；45完整源码current+producerGit相等。固定TRAIN51377/VAL2422先抽整trip再原点[0:floor(4N/5)]prefix，自己的100epoch10%road_only模型+passedCPU终态，CPU1 FP32 batch1重新encoder/RQ forward和开放尾块；旧独立prefix匹配按SHA复用，失败保留，2048+尾177/374。仍running，无completed/独立消费/receipt，不提前放行。

恢复队列15新launch/14新receipt+3已有接纳，70ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%、compute-process空，sharedCPUslot由prefix编码worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 17:06+08 E5 Porto native consumer passed / task completed / task terminal

2026-11-15 17:01+08实核：Porto E5 road_only pilot10 native编码独立消费于16:52:18.118340+08 passed并真实退出，450.87876788526773秒，Git 8b1984bbdee5c261210b57e9755b747627b8f523；46完整源码current+producerGit一致。全TRAIN51377/VAL2422共53799 canonical IDs、原GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计及来源SHA核验通过。runSHA34f5c0ab505718cbc39db85e0ef642074f22ec41f14a9a9b3d3714fb9c65992b，exit0receiptSHA24473cd1a832b8c8d5c06e85bb8d480c93db6d181797bacf0116491dc526d854。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

Porto stage3_porto_e5_road_only_pilot10_given_route_corpus_seed42_attempt1于17:04:51.248462+08 completed并真实退出，742.1254078038037秒，Git b1b66a61018bd17a97eaec378fd49092cc3b5cde；55完整源码current+producerGit一致。固定TRAIN51377/VAL2422，51/3共54 parquet片尾177/374 SHA另实核。TRAINtarget均值235.66969655682504/max698、contextmax1335；VALtarget均值229.88852188274154/max655、contextmax1205，无截断、actual_budget_matched=false。只读旧公开route desc不读旧answer，自己的10% native codes作为目标，原Qwen tokenizer；无1.7B权重forward/optimizer。runSHA09b24ba1ee3914b4f1f0f718bb6fc9c3ef6d28de76200cd05937c79ff80de2c3，exit0receiptSHAc016b2b743a4423d744f2a01d167a4e042b7a34d3d7acb96b3432d04402cf467。

CPU88 recovery attempt2自动17:05:18.455433+08启动 stage3_porto_e5_road_only_pilot10_given_route_corpus_terminal_seed42_attempt1，Git b1b66a61018bd17a97eaec378fd49092cc3b5cde。17:05:50完整snapshot核验真实uv3018106/python3018109、父2853959/3018106、startticks1132220467/1132220470、ROOTcwd/完整--output/空CUDA/线程1；57完整源码current+producerGit相等。将用原Qwen tokenizer逐行重建全部53799行prompt/answer/text/token/ID/监督边界/长度/统计与SHA；仍running，无passed或receipt，非encoder/RQ/FMM数值重放或LLM/GPS质量，不能直接SFT。

恢复队列13新launch/12新receipt+3已有接纳，72ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%、compute-process空，sharedCPUslot由任务终态worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 16:46+08 E5 Porto native encoding completion / independent consumer

2026-11-15 16:46+08实核：Porto E5 road_only pilot10 native编码于16:44:20.943157+08 completed并真实退出，2218.3647369258106秒，Git 933f65e1903a7d5d8b87124f90d5523acbdce667；45完整源码current+producerGit相等。固定TRAIN51377/VAL2422全部encoded、missing_match_input0，原点2211241/101905、RQ tuples1288862/59306。26/2共28 JSONL分片、尾177/374 SHA另实核；runSHA bd6d8ef7e997480b5c69167437740a2f8004cf0191f071d47d588433098b10c8，exit0receiptSHA 1a764e7ad0da19f398f6d0bf200b2c2485d8d28f01628dd6c35e90f9c193c05f。full_native仅视图名，仍为固定10%；自己的100epoch模型真实CPU encoder/RQ forward，无旧全量codes替代。

CPU88 recovery attempt2自动16:44:47.400568+08启动 stage3_porto_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1，Git 8b1984bbdee5c261210b57e9755b747627b8f523。16:46:15完整snapshot核验真实uv2999668/python2999671、父2853959/2999668、startticks1132097354/1132097357，ROOTcwd/完整--output/空CUDA/线程1，46完整源码current+producerGit一致。将核验全部53799 canonical IDs、原GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计及来源SHA；仍running，无passed或receipt，不独立重跑encoder/RQ/FMM数值或LLM/GPS质量。

恢复队列11新launch/10新receipt+3已有接纳，74ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%、compute-process空，CPUslot由消费worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 16:07+08 E5 Porto model terminal completion / native encoding

2026-11-15 16:07+08实核：Porto E5 road_only pilot10模型CPU终态于16:06:48 passed并真实退出，181.5561839863658秒，Git 2cd86263715f7c4025ed1c3f5c9f162782d538b5。34完整源码current+producerGit一致，worker认证268来源文件；100epoch/2600updates、每epoch51377完整TRAIN和1288862 RQ支持、100checkpoint SHA/metadata、final=epoch100，615 FP32参数/613 AdamW槽/2无槽、2600step与100epoch LR通过。runSHA 45a49a01ee53bf2e6911b1c95a237ea60748b39c0bb5b4e733587c37c520a0e2；exit0receiptSHA b539777fc50bd119e8a5f3258c8caac22437501bca7c692b79d57a763dd7b2ec。前99checkpoint仅SHA/metadata、CUDA RNG仅格式，非数值训练重放或resume；E5训练起点nativecache有pin，不补证旧E3历史。

CPU88 recovery attempt2自动16:07:22.578965+08启动 stage3_porto_e5_road_only_pilot10_full_native_encoding_seed42_attempt1，Git 933f65e1903a7d5d8b87124f90d5523acbdce667。16:07:28完整snapshot核验真实uv2967616/python2967619、父2853959/2967616、startticks1131872897/1131872899、ROOTcwd/完整--output/空CUDA/线程1，45完整源码current+producerGit相等。仅固定TRAIN51377/VAL2422，自己的100epoch10%road_only模型+passedCPU终态，CPU1 FP32 batch1重新全原点encoder/RQ forward，2048分片+尾177/374，失败保留；full_native仅视图名。仍running，无completed/独立消费/receipt，不提前放行。

恢复队列10新launch/9新receipt+3已有接纳，75ID尚未派发。Chengdu road_only的11个CPU工序全完成；旧attempt1仍stopped3/2且第三旧receipt缺失，独立adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变。原14/70/89/94、八训练各30与新96pin未改；8GPU均1MiB0%、compute-process空，CPUslot由编码持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 16:04+08 E5 destination CPU preflight completion / Porto model terminal

2026-11-15 16:01+08实核：Chengdu E5 road_only pilot10 destination任务独立终态于15:55:26.435939+08 passed并真实退出，1006.8358029425144秒，Git cf6623cc5e43cecd6c131087728aba9a158af7a1；57完整源码current+producerGit一致。全部TRAIN51653/VAL2605共54258行原Qwen prompt/answer/text/token/ID/边界/长度/统计重建通过，TRAIN42失败prefix保留。runSHA 0ed5caf24d2410a258a354e34f461261abbbe72d9bb61ba4057274138b504917；exit0receiptSHA e9112a016b670eb17d09bf9bc33f03654775d87b23caf97b1292c369e79aa3dc。非encoder/RQ/FMM数值重放或LLM/GPS质量。

自己的destination SFT CPU预检于16:03:32.742503+08 completed并真实退出，477.56473950855434秒，Git2cd86263715f7c4025ed1c3f5c9f162782d538b5；63完整源码current+producerGit一致。102个reader分片边界，两轮各51653 canonical ID完整排列、每轮808组尾5；监督103306/轮、206612两轮，未padding context10143644/轮。1616更新只是未来预算，最长context64/target64仅选择，无1.7B权重forward/optimizer、actual_budget_matched=false。runSHA e79794fe211c2ad738c43d3760b2b46d797e2947fbde51b93d8d05bdaaaa5670，exit0receiptSHA80f8ea95b6d264a461cbc1681ad8acfd8790ae0b85925fad2b1748fa097ddbf2。

恢复CPU88 attempt2现9新launch/8新receipt+3已有接纳，76ID尚未派发；Ch road_only全部11 CPU工序已完成（旧native消费通过独立adoption，原receipt不补造）。队列自动16:03:46.653276+08启动stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1，Git2cd86263715f7c4025ed1c3f5c9f162782d538b5。16:04:11 snapshot真实uv2963120/python2963124、父2853959/2963120、startticks1131851319/1131851321、ROOTcwd/完整--output/空CUDA/线程1；34完整源码current+producerGit一致。检查自己的100epoch2600updates、每epoch51377完整TRAIN/1288862RQ支持、100checkpoint SHA/metadata/final=epoch100及真实CPU FP32原架构/optimizer槽/LR/RNG结构；记录时running，无passed/receipt，不提前编码。前99checkpoint只SHA/metadata，CUDA RNG只格式，非resume/质量。

旧attempt1仍stopped3/2、第三旧receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a、23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%，sharedCPUslot由模型终态持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 15:39+08 E5 destination corpus / independent terminal

2026-11-15 15:39+08实核：Chengdu E5 road_only pilot10 destination语料于15:38:13.151009+08 completed并真实退出，834.8414570968598秒，Git b0f58338d2a5c35d50cb0fa18ed756676170f325；55完整源码current+producerGit一致。固定TRAIN51653/VAL2605，51/3共54 parquet片、尾453/557 SHA另实核。TRAIN51611 matched+42 unmatched_disconnected、VAL2605 matched，失败全保留；target全road+EOS两token。TRAIN/VAL prefix均值194.3805393684781/193.16775431861805、contextmax665/666，无截断，actual_budget_matched=false，无1.7B权重forward/optimizer。runSHA 93adf0f15e0b5aed454bfa4af12f7b0f18ce4b826739011c8fcaf6661735943f；exit0receiptSHA e2367180853053e978d621e8c1405912b9ec598f28ac24024157192cafdf855d。

恢复CPU88 attempt2自动15:38:39.600745+08启动 stage3_chengdu_e5_road_only_pilot10_destination_corpus_terminal_seed42_attempt1，Git cf6623cc5e43cecd6c131087728aba9a158af7a1。15:39:20完整snapshot核验真实uv2937116/python2937119、父2853959/2937116、startticks1131700582/1131700585、ROOTcwd/完整--output/空CUDA/线程1；57完整源码current+producerGit相等。将重新用原Qwen tokenizer逐行构建全部54258行prompt/answer/text/token/ID/边界/长度/统计，42失败prefix保留；仍running，无passed或receipt，非encoder/RQ/FMM数值重放或LLM/GPS质量，不能直接SFT。

恢复队列7新launch/6新receipt+3已有接纳，78ID尚未派发。原attempt1仍stopped3/2、旧第三receipt不存在，独立adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins相等。8GPU均1MiB0%，CPUslot由任务终态持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60仍未登记。六E3/CPU66/八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 15:31+08 E5 prefix independent consumption / destination corpus

2026-11-15 15:31+08实核：Chengdu E5 road_only pilot10 prefix80独立消费于15:23:58 passed并真实退出，626.2731649801135秒，Git ab4bc09b02bdcf2dcc15965c207c78793cc2efda。46完整源码current+producerGit一致；全部TRAIN51653/VAL2605共54258 canonical IDs、原prefix GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计与来源SHA核验通过，TRAIN42失败prefix全部保留。runSHA d4aa190e98ecf7feda2d591cd57337ddfdf5d32f1244a4432a67044ebbb5be0b；exit0receiptSHA d77c655d1976f2cda2989f9908fb8159bc7d04d89443cd72668afbc82b8468ab。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

CPU88 recovery attempt2自动15:24:18.310032+08启动 stage3_chengdu_e5_road_only_pilot10_destination_corpus_seed42_attempt1，Git b0f58338d2a5c35d50cb0fa18ed756676170f325。15:31:13完整snapshot核验uv2924083/python2924086、父2853959/2924083、startticks1131614469/1131614472、ROOTcwd/完整--output/空CUDA/线程1；55完整源码current+producerGit一致。固定TRAIN51653/VAL2605、canonical1024+尾；先从自己的10%prefix构造prompt，再读独立road标签，不读端点坐标/全TRAIN class support，42失败prefix保留，target为road+EOS两token。仍running，无完成receipt/任务独立终态；无1.7B权重forward/optimizer，不提前放行SFT。

恢复队列6新launch/5新receipt，另3已有工序由原2receipt+独立adoption接纳，79ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a不变。23机械冻结SHA/316来源并集、原14/70/89/94、八训练各30与新96pin未改；8GPU均1MiB0%、compute-process实际空，sharedCPUslot由任务worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 15:16+08 E5 prefix encoding / independent consumption

2026-11-15 15:16+08实核：Chengdu E5 road_only pilot10 prefix80编码于15:12:59 completed并真实退出，1902.7362615689635秒，Git 00886d79d1674c502e319a64058d615d101cf89f；45完整源码current+producerGit一致。固定TRAIN51653/VAL2605，TRAIN51611 matched+42 unmatched_disconnected、VAL2605 matched全部保留；prefix原点2356595/117750，RQ tuples863176/43206。28 JSONL分片26/2、尾453/557 SHA另实核；runSHA 61ab5d9a834a0137b2982b1f157bbffba00108e68300e163b95a7ad5b9603772，exit0receiptSHA 9f21e780d37b322a88883270a42eea5439ee28e5cbaae45ae44be58c437c6a27。

CPU88 recovery attempt2自动15:13:32.545262+08启动 stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_terminal_seed42_attempt1，Git ab4bc09b02bdcf2dcc15965c207c78793cc2efda，uv2914565/python2914568、父2853959/2914565、startticks1131549891/1131549894，ROOTcwd/完整--output/空CUDA/线程1与46完整源码current+producerGit一致。15:16:10快照仍running、无passed或receipt；将核验全部54258 canonical IDs、原prefix GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计及来源SHA，不独立重跑encoder/RQ/FMM数值或LLM质量。

恢复队列5新launch/4新receipt，另3已完成工序由原2receipt+独立adoption接纳，80ID尚未派发；原attempt1仍stopped3/2且旧第三receipt缺失。23冻结机械SHA/316来源并集、原14/70/89/94、八训练各30与新96pin未改。8GPU均1MiB0%，sharedCPUslot由消费worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 14:46+08 E5 CPU preflight / prefix encoding

2026-11-15 14:46+08实核：Chengdu E5 road_only pilot10 given_route SFT CPU预检于14:40:42 completed并真实退出，425.9392663165927秒，Git b512781588508b66c253d256837326b5af9893bb。63完整源码current+producerGit一致，102个reader分片边界、两轮各51653 canonical ID完整排列、每轮808组尾5通过；监督8221960/轮、16443920两轮，context18665314/轮，全部逐ID目标长度与own road_only TRAIN成本一致。1616更新仅未来预算，无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA35f26fbab09529795ef87572d2198bbfa6b4494b09743773b5dd23e60902dc4c；exit0receiptSHAe080657c5d64b60195bcb5238abbf705a6abababddf7c67db4682c24c7b57179。

原CPU88 recovery attempt2已自动14:41:16.974812+08启动 stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1，Git00886d79d1674c502e319a64058d615d101cf89f。14:46:10 snapshot真实uv2888198/python2888201、父2853959/2888198、startticks1131356358/1131356360，ROOTcwd/完整--output/空CUDA/线程1，45完整源码current+producerGit相等。固定TRAIN51653/VAL2605先抽整trip再原点[0:floor(4N/5)]，own100epoch10%模型+passed终态，CPU1 FP32batch1重新prefix encoder/RQ forward和开放尾块；旧独立prefix匹配按SHA复用，失败保留、2048+尾453/557。仍running，无completed/独立消费/receipt，不能提前放行。

恢复队列4新launch/3新receipt，另3已存在工序由原2receipt+独立adoption接纳，81ID尚未派发；旧attempt1保持stopped3/2且旧第三receipt仍缺失。adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a、23机械冻结SHA、原14/70/89/94及八训练各30和新96pins未改。8GPU均1MiB0%，CPUslot由prefix编码持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 14:36+08 E5 task terminal / CPU preflight

2026-11-15 14:36+08实核：Chengdu E5 road_only pilot10 given_route任务终态于14:33:07 passed，893.8560834806412秒，全TRAIN51653/VAL2605共54258条text/token/ID/边界/长度/统计重建；57完整源码current+producerGit一致，原uv2865858/python2865861退出，runSHA a3e718e4df1e4d4a66c5a8e34d0ce52ac38f3ba100ca2ff1b1166c7dfc46b75b、exit0receiptSHA ee61b9cb7a8d26c292f40a5356aadf59c451636c1c424255c338e77a336e4a97。恢复队列attempt2自动14:33:36启动自己的given_route SFT CPU预检，Git b512781588508b66c253d256837326b5af9893bb，uv2880196/python2880200，父2853959/2880196、startticks1131310206/1131310208、ROOTcwd/完整--output/空CUDA/线程1核验，63完整源码相等。14:36:13 snapshot仍running，无完成receipt；无1.7B权重forward/optimizer、无SFT或VAL质量。新队列3launch/2新receipt，另3已有工序由原2receipt+独立adoption接纳，82ID尚未派发；旧attempt1停止3/2且旧第三receipt仍缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a不变。旧14/70/89/94、八训练各30与新96pin未改。8GPU均1MiB0%，CPUslot由预检持有；activation已登记未执行，不抢占或与ready CPU88争抢。六E3/CPU66及八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，gap60仍未登记，TEST封存。

## 2026-11-15 14:20 E5 task handoff

2026-11-15 14:19+08新增真实交接：Chengdu E5 road_only pilot10 given_route语料于14:17:51.031887+08 completed，746.3322726208717秒；原uv2854833/python2854836已退出，生产Git 3bb747200a0d9d0f8d4add8b5c2f7f3431ef13b9。固定TRAIN51653/VAL2605，共51/3个parquet分片、尾453/557，54片SHA另实核，55源码current+producerGit一致。TRAINtarget均值159.1768145122258/max712、contextmax1171；VALtarget均值158.60690978886757/max750、contextmax1144，无截断，actual_budget_matched=false。runSHA d4af371950a897757887026fb36b500436d196c1856270ddb5a7d8d024fa37ec；新exit0receiptSHA a7c353c3264e64100088171123c732ff1f9f2076dfe8bb94eeb9c6e112ed673e。无1.7B权重forward/optimizer或质量结论。

新CPU88 recovery attempt2现2launch/1新成功receipt，另3已有工序通过原2receipt+独立adoption接纳。已自动14:18:13.546832+08启动 stage3_chengdu_e5_road_only_pilot10_given_route_corpus_terminal_seed42_attempt1，生产Git b89ca78f5692f9433e330a20afaa88690b5e4f23，真实uv2865858/python2865861、父2853959/2865858、startticks1131217977/1131217979、ROOTcwd/完整--output/空CUDA/线程1核验，57源码current+producerGit一致。14:19:49快照仍running，尚无passed或receipt，将原Qwen tokenizer逐行重建全部54258行text/token/ID/边界/长度/统计；非encoder/RQ/FMM数值重放。不得提前放行SFT或重复派发。

原attempt1仍停止3launch/2receipt、第三旧receipt缺失；独立adoption未重跑worker。旧14/70/89/94、八训练30及新96pins不变；8GPU均1MiB0%，CPUslot由新任务终态持有。activation原review未执行，gap60未登记。SFT原rootcause/release仍false；TEST封存，无两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 14:07 independent CPU88 recovery

2026-11-15 14:07+08 CPU88独立恢复已实际接管：实现de45615ab455b4618a12bce9448432602911b5e1；明确review/producer Git 3bb747200a0d9d0f8d4add8b5c2f7f3431ef13b9。新queue_stage3_e5_pilot10_cpu_20261115_attempt2于14:04:51+08启动，真实uv2853956/python2853959、ROOTcwd/完整argv/父/start_ticks已核，96源码/config运行pin。旧attempt1仍stopped_requires_review、3launch/2receipt并退出；旧控制器、计划、worker与缺失第三receipt状态未改。

新入口逐种从实际执行entry计算34/45/46/55/57/63完整源码，精确字典认证；不是子集放宽。旧23机械文件SHA不变，前三工序共同316来源文件只读重hash、current+producerGit和真实exit0通过，未加载PT/构建模型/forward/optimizer或重跑consumer。新独立adoption凭据SHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a，位于新controller/reviewed_existing_worker_adoption.json；旧第三completion_receipt继续不存在。两个原成功receipt+一个独立adoption可供新队列依赖验收，其余85ID未改。

14:06:56+08快照：新controller1launch/0新receipt、3已有工序已接纳，已自动启动Chengdu road_only 10% given_route语料，uv2854833/python2854836，14:05:24.700323+08开始，status running。55源码current/producerGit相同，ROOTcwd/实际--output/父/startticks、空CUDA与线程1核验；没有完成receipt或逐行task终态，不提前SFT。八个E5模型均100epoch/2600updates完成并真实exit0；8GPU此快照均1MiB0%。CPUslot由语料worker持有，activation原review未执行，不能争抢现有队列已拥有的CPU工序。

141项相关测试89.78秒全部通过，3条既有Transformer优化提示，CLIhelp通过；新增39项是真实临时Git/字节SHA/proc/pipe/flock/接纳与停止测试，城市/100epoch/模型证据为明确合成fixture。回归含三合成trip随机原架构CPU RQ+真实Qwen tokenizer，不代表生产1.7B/CUDA质量。新恢复controller/测试/接纳凭据不新增实验卡，仅实际新语料工序新增1卡。新失败/未知历史/来源变化仍立即停，不自动重试，不重启旧队列。

原SFT工程失败、numerical rootcause/release/SFT仍false；没有完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。gap60仍未登记派发。原CPU66完成退出；已完成diagnostic/microtrace/保存边界CPU分析/CPUcheckpoint审计不重跑。

2026-11-15 13:15+08 实查：八项E5 10%训练全部100epoch/2600updates完成且真实退出；Chengdu rule_gap30s于12:44:54+08完成。Ch road_only native编码独立核验于12:47:43+08 passed/exit0，但CPU88在12:47:46验收源码清单时停止并退出，3launch/2成功receipt。计划encoding_check列45文件，实际46文件，多出核验入口自身src/htp_reproduction/stage3_e5_pilot10_encoded_source.py；无缺失项、无公共SHA差异，全部46当前及producer Git相同。是控制器metadata验收失败，不把passed worker改写成数值/数据失败。其completion_receipt仍缺失，未放行task或其他85工序。停止审计已冻结10文件SHA，原queue/worker输出全保留，不恢复原queue、不重跑consumer、不补造原成功receipt。本轮无源码修改/新实验派发。

13:15全部8GPU为1MiB/0%，无训练、CPU88 controller或worker存活；13:16共享CPUslot空闲。此次新失败后停止进一步派发，activation原review保留未执行，gap60未登记。下一步独立恢复模块需完整46文件精确认证既有passed/exit0产物及新review后交接，不能放宽为子集比较或重跑已完成工序。SFT原数值gate/rootcause/release仍false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

停止证据：artifacts/queues/queue_stage3_e5_pilot10_cpu_20261115_attempt1/stopped_engineering_failure_20261115.json；SHA15a6fb504ff913e4964378bd89242380a25b42026cef0fa59688b884f33b5485。源计划及运行中/下游认证pin源码未改。

reports/stage234_pilot10_e5_cpu_stop_20261115_1315.md

## 2026-11-15 12:39+08 追加真实交接（覆盖上段实时状态）

E5现7/8训练均已100epoch/2600updates并真实退出/机械exit0：两城road_only、两城gap0、两城gap15、Porto gap30。仅Chengdu gap30在此快照仍98epoch/2548updates，GPU6预留，其余7卡空闲。每epoch完整10% TRAIN、全部原点、freshseed42，30源码current+producerGit及100条epoch/最终模型/epoch100 SHA通过；TRAIN loss仅诊断，无质量结论。

Ch road_only native编码已完成并退出，TRAIN51653/VAL2605全encoded，原点2971708/148462、RQtuples1030270/51674，28分片26/2、尾453/557 SHA另实核，45源码一致。CPU88自动3launch/2成功receipt，现为全54258条编码独立消费，真实uv2774697/python2774700/ROOTcwd/argv/父/startticks核验，46源码一致；尚无passed/完成receipt。模型CPU终态226.9279秒passed不变。full_native仍为10%视图。

<mention url="https://app.notion.com/p/419c24a261be81b49440c6da61180fb1?pvs=204">Ch road_only native独立消费</mention>。

共享CPU槽仍由CPU88工序占有；activation已审阅登记但未执行、55pins/reviewSHA及空history通过，不抢CPU交接；gap60仍未登记未派发。原失败SFTqueue退出1/0不恢复、已完成诊断/分析不重跑；rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 12:24+08 E5训练完成与CPU88真实交接

5项自己的10%模型已100epoch/2600updates并真实退出/机械exit0：两城road_only、两城rule_gap0s、Porto rule_gap15s。每epoch同城固定TRAIN51653/51377全部trip，原点保留，freshseed42独立初始化；30源码current+producerGit、100条epoch完整人口、最终模型及epoch100 checkpoint SHA逐项核验。TRAIN loss仅训练诊断，不是VAL/LLM/GPS质量或阶段二赢家。

Chengdu road_only自己的CPU模型终态已passed226.927907679秒并真实退出；34完整源码与272来源SHA实核，100checkpoint SHA/metadata/coverage、615FP32参数、613AdamW槽2无槽及LR通过，final=epoch100。前99checkpoint仅SHA/metadata，CUDA RNG仅字节格式，无resume。E5训练开始时native-cache已pin。

CPU88自动接管Chengdu road_only full_native编码，worker11:59:36+08开始，uv2741885/python2741888真实ROOTcwd/argv/父/startticks已核。只固定TRAIN51653/VAL2605、全部原点，CPU1 FP32batch1，2048+尾453/557；45源码一致。full_native仅视图名，尚无完成receipt/独立消费，不提前当编码完成。CPU88现2launch/1receipt，继续拥有全部88工序；其他模型等待现有队列接管，禁止人工重复。

12:24:44+08来源/proc/nvidia快照：其余Ch gap15 96epoch2500updates、Ch gap30 92/2400、Po gap30 95/2475继续运行；GPU0/1/2/3/5空闲，4/6/7预留。共享CPU槽由编码持有；已登记activation诊断仍未执行，同ID无history/output，reviewSHA c917a40d190021211842743a051c751931b41a36ff2b88d0eabe016be431e9a7与55pins不变。不能争抢CPU88交接或忙槽启动。gap60未登记/派发。

六E3与CPU66已完成退出；原SFT失败queue退出1launch0receipt不恢复，已完成诊断/microtrace/CPU审计/保存边界分析不重跑。原rootcause/release/SFT=false；仍无完整两轮SFT、VAL raw、LLM/GPS质量，TEST封存。继续E5两轮释放协议/自身SFT CPU终态/VAL及阶段三四7任务、1:1/2:1/1:2同总步数、实际tokencompute公平/科学选择。

<mention url="https://app.notion.com/p/419c24a261be8142b33ac31b4628d6f7?pvs=204">Ch road_only模型CPU终态</mention>；<mention url="https://app.notion.com/p/419c24a261be81458c40f3d63bb26543?pvs=204">Ch road_only native编码</mention>。

详见 reports/stage234_pilot10_e5_completion_cpu_handoff_20261115_1239.md。

# 2026-11-15 10:22+08 独立activation诊断review已登记，未执行

Git d2d7e218f2a900555ad647bad821a31a4ecc2c2c；reviewSHA c917a40d190021211842743a051c751931b41a36ff2b88d0eabe016be431e9a7。唯一ID stage2_chengdu_e3c_pilot10_sft_activation_diagnostic_seed42_attempt1，无output/launch/attempt。55当前源码、52源码/22microtrace证据及4源码/3CPU分析结果/退出凭据认证通过，旧PT只SHA，无模型/forward/optimizer/CUDA。本轮无新测试/代码/运行卡。八E5训练健康、GPU全部预留，CPU88 waiting0/0；原数值gate=false。只在未来合法idleGPU/共享CPU槽窗口显式单次执行，勿重建登记或重跑旧完成诊断。详见 reports/stage234_pilot10_activation_review_20261115_1022.md。

# 2026-11-15 10:09+08 独立activation GPU诊断入口组件

216相关CPU测试/64.17秒/无warnings通过；实现 d1f4b53b0fafef7a6c211d0998e73bf53926dde5，仅新增3文件，55源码闭包。新GPU入口未实际执行，无review/ID/attempt/queue/card；原数值gate仍false。八E5训练及CPU88健康，0idle；94与各30pin未改。完整12方法表/来源/命令/测试局限见 reports/stage2_pilot10_activation_diagnostic_component.md。

# 2026-11-15 09:51+08 CPU首micro模块边界组件

164相关测试/29.52秒/无warnings通过；实现 46a5e69f03cb680bfe1efec9a4b342295de28041，只新增3文件。CPU-only、无生产CLI/review/ID/attempt/queue/card；原gate仍false。八E5训练和CPU88健康，0idle；94与30pin未改。完整方法/12项表、证据、测试边界及尚缺生产入口见 reports/stage2_pilot10_activation_boundaries_component.md。

# 2026-11-15 09:35+08 实际保存边界分析完成

CPU saved-norm FP32 clip exact; paired FP64 parameter-difference residual maxabs7.301266e-9. rootcause/release=false. 单次81.2128秒/exit0；0模型/forward/optimizer.step。完整启动/完成、12项方法、SHA、命令/Git/指标及局限见 reports/stage234_pilot10_saved_boundary_analysis_20261115_0935.md。八E5训练健康、0idle；CPU88继续waiting0/0，94pin未改。无SFT/VAL释放、TEST封存；禁止重跑本ID或旧诊断。

## 2026-11-15 09:22+08 保存边界独立CPU参考组件

实现 `a6c71430004dd6b5a096aa02baa1d39b52a383eb`，128相关测试22.25秒/无warnings、CLIhelp通过；仅3新增文件/4源码闭包，不改14/70/89/8×30/CPU88×94pins。CPU float64 clip/AdamW方程和配对梯度差值参考；source52/22证据/原stop认证、只8边界PT weights_only+mmap，所有gate始终false。无新review或生产分析，不能当根因修复/算子等价/旧诊断重跑。八训练正常、0/8GPU闲，CPU88已接管waiting0/0。下一步新独立review与ID先提交，明确无CPU88worker且共享槽空闲才执行；不重建现有组件或旧队列。详见 `reports/stage2_pilot10_saved_boundary_analysis_component.json/md`。

## 2026-11-15 09:03+08 E5 CPU88调度已实际接管等待

实现 `8ddf2f089838a67d1bc9cab7e550dce8c5e96242`，151相关测试通过，94源码/config闭包；新增独立模块/测试/协议/固定88项计划，原pin未改。`queue_stage3_e5_pilot10_cpu_20261115_attempt1`已真实启动0launch0receipt，8模型各11项，只own100epoch/退出后模型CPU终态→两view编码/消费/task/文本终态/预检。不要重复启动或手动派发它拥有的工序。原monitor只枚举E3队列，下次须额外读此E5queue state/launch/history并/proc验证。失败/未知终态/历史/源码变化停止；无GPU工程/SFT/VAL/TEST/full，原数值releasefalse，已完成诊断不复跑。八训练仍running、GPU全占，gap60未登记未派发。详见 `reports/stage3_e5_pilot10_cpu_pipeline_component.json/md` 和 `docs/stage3_e5_pilot10_cpu_pipeline.md`。

## 2026-11-15 08:43+08 E5独立工程回放/CPU两轮内核组件

实现 `e874d31fcf6269f46f479c2dbbfa1a7434f58e16`；203测试76.76秒/2既有提示、CLIhelp通过，74源码闭包，原pin未改。独立工程CLI要求自己的100epoch10%模型/编码/任务/预检完整凭据及明确新ID审阅；回放证据先落盘、原阈值不变。两轮内核仅CPU组件验证，生产full入口无条件拒绝，自己的SFT CPU终态和VAL仍待做。无新review/attempt/queue/卡。八E5训练持续运行占8GPU，gap60未派发；CPU66完成退出，旧SFTqueue失败停止1/0，已完成诊断不复跑。详见 `reports/stage3_e5_pilot10_sft_engineering_component.json/md` 和 `docs/stage3_e5_pilot10_sft_engineering_protocol.md`。

## 2026-11-15 08:27+08 E5 SFT数据/CPU预检组件

实现 `6026d052098bf40eced3c82b6d5ff122a5b545ef`；147测试116.51秒/3既有提示、CLIhelp通过，63源码闭包。自己的100epoch10%模型/编码/任务与passed终态后才可CPU预检。canonical TRAIN+两轮排列+同布局目标成本；无LLM forward/optimizer。无生产预检/新queue/卡，SFT工程/两轮/自身CPU终态/VAL适配仍待做；原回放gate=false。八训练继续占用8GPU，gap60待新ID/资源，CPU66已完成退出。详见 `reports/stage3_e5_pilot10_sft_preflight_component.json/md` 和 `docs/stage3_e5_pilot10_sft_preflight_protocol.md`。

### 两城E5 rule_gap30s独立10%训练已显式单次启动

<date start="2026-11-15" start-time="08:10" time-zone="Asia/Shanghai" />

复核所有历史attempt/现有六E5 worker/proc/共享锁后，先提交两ID登记a87885317e44375e80fd3175cfd020cc1300a7fe，再依次显式启动Chengdu GPU6和Porto GPU7。各自固定10%人口/成本/终态，freshseed42、100epoch2600update预算，无旧权重warmstart。Porto只在Chgap30来源预检结束、实际GPU更新且共享CPUslot释放后启动；真实argv/ROOTcwd/父/startticks和running run.json已核。无新自动队列或重试。

原road_only、gap0和gap15六训练在GPU0–5正常继续。新增gap30保留stop≤.5m/s状态变化或jump≥3m/s触发规则，要求闭块≥2点且t_i−t_start≥30s才在当前点前切；抑制不回填、road变化强制切、短尾和全部原点保留。这是最短经过时间限制，不是固定30秒窗口。相较gap15，Ch每epoch非空块1390125→1247776，Po仍1465115；相同总数不能证明逐点布局、数值轨迹或质量相同。

每城gap60仍未登记/派发，fixed8仅成本诊断。E3-c固定探索架构非阶段二赢家；未配平实际tokencompute预算，无VAL/LLM/GPS质量或正式假设结论。CPU66已完成退出；SFT工程/下游仍失败停止，microtrace完成replay_difference不可复跑、rootcause/release_gate=false；TEST封存。


Notion原方案/执行页/E5组及两张新运行卡已同步；分页100+15运行，18组+115运行=133唯一ID、has_more=false；101完成5失败1政策取消8运行，工程105/pilot10运行92。30源码与旧14/70/89pin一致；报告写入前2026-11-15T00:12:14.664984+00:00真实/proc及running run再次核验。


---

### 两城E5 rule_gap15s独立10%训练已显式单次启动

<date start="2026-11-15" start-time="07:55" time-zone="Asia/Shanghai" />

复核所有历史attempt/现有四E5 worker/proc/共享锁后，先提交两ID登记883b8c0aeff5e1bb2e7f3f1a67745f34ba67a3e7，再依次显式启动Chengdu GPU4和Porto GPU5。各自固定10%人口/成本/终态，freshseed42、100epoch2600update预算，无旧权重warmstart。Porto只在Chgap15来源预检结束、实际GPU更新且共享CPUslot释放后启动；真实argv/ROOTcwd/父/startticks和running run.json已核。无新自动队列或重试。

原road_only和gap0四训练在GPU0–3正常继续。新增gap15保留stop≤.5m/s状态变化或jump≥3m/s触发规则，要求闭块≥2点且t_i−t_start≥15s才在当前点前切；抑制不回填、road变化强制切、短尾和全部原点保留。这是最短经过时间限制，不是固定15秒窗口。相较gap0，Ch每epoch非空块1391867→1390125，Po仍1465115；相同总数不能证明逐点布局、数值轨迹或质量相同。

每城gap30/60仍未登记/派发，fixed8仅成本诊断。E3-c固定探索架构非阶段二赢家；未配平实际tokencompute预算，无VAL/LLM/GPS质量或正式假设结论。CPU66已完成退出；SFT工程/下游仍失败停止，microtrace完成replay_difference不可复跑、rootcause/release_gate=false；TEST封存。


Notion原方案/执行页/E5组及两张新运行卡已同步；分页100+13运行，18组+113运行=131唯一ID、has_more=false；101完成5失败1政策取消6运行，工程105/pilot10运行90。30源码与旧14/70/89pin一致；报告写入前2026-11-14T23:57:12.149563+00:00真实/proc及running run再次核验。


---

### 两城E5 rule_gap0s独立10%训练已显式单次启动

<date start="2026-11-15" start-time="07:40" time-zone="Asia/Shanghai" />

CPU66链和microtrace已完成退出；实时/proc核验后已解除旧CPU控制器兼容阻塞。本次先提交两ID登记57ca4691c86a658f175575b189e056c65c2c8ed3，再依次显式启动Chengdu GPU2和Porto GPU3，无新自动队列。各自自己的固定10%人口/成本/终态，freshseed42、100epoch2600update预算，不加载旧全量或E3-c权重。Porto在Chengdu已进入GPU更新并释放CPU来源slot后才启动。全部实际argv/ROOTcwd/父进程/startticks和running run.json已核验。

现有road_only两组GPU0/1正常继续，本次新增两城rule_gap0s；每城gap15/30/60三布局仍未登记/派发。冻结gap0规则只改变road内分块；原点不缩、新增块支持和计算成本不能冒充实际token配平。固定E3-c是探索架构，不是阶段二赢家；成本相同/同epoch不等于实际tokencompute公平。原SFT工程与下游保持失败停止，已完成microtrace不可复跑，rootcause/release_gate=false。当前无完整两轮SFT、VALraw、LLM/GPS质量或TEST/full派发。


Notion原方案/执行页/E5组及两张新运行卡已同步；分页100+11运行，18组+111运行=129唯一ID、has_more=false；101完成5失败1政策取消4运行，工程105/pilot10运行88。30源码与旧14/70/89pin一致；报告写入前2026-11-14T23:43:57.238857+00:00真实/proc及running run再次核验。


---

### 两城E5 road_only独立10%训练已显式单次启动

<date start="2026-11-15" start-time="07:25" time-zone="Asia/Shanghai" />

CPU66链和microtrace已完成退出；实时/proc核验后已解除旧CPU控制器兼容阻塞。本次先提交两ID登记c08de90ae4ef631d199e080f022a1a57633ea5f4，再依次显式启动Chengdu GPU0和Porto GPU1，无新自动队列。各自自己的固定10%人口/成本/终态，freshseed42、100epoch2600update预算，不加载旧全量或E3-c权重。Porto在Chengdu已进入GPU更新并释放CPU来源slot后才启动。全部实际argv/ROOTcwd/父进程/startticks和running run.json已核验。

只按路段road_only基线先启动；每城gap0/15/30/60四布局本次未登记/未派发。固定E3-c是探索架构，不是阶段二赢家；成本相同/同epoch不等于实际tokencompute公平。原SFT工程与下游保持失败停止，已完成microtrace不可复跑，rootcause/release_gate=false。当前无完整两轮SFT、VALraw、LLM/GPS质量或TEST/full派发。


Notion原方案/执行页/E5组及两张新运行卡已同步；分页100+9运行，18组+109运行=127唯一ID、has_more=false；101完成5失败1政策取消2运行，工程105/pilot10运行86。30源码与旧14/70/89pin一致；报告写入前2026-11-14T23:28:50.172374+00:00真实/proc及running run再次核验。


---

### 逐micro诊断完成：首个反向传播后已记录梯度差异

<date start="2026-11-15" start-time="07:08" time-zone="Asia/Shanghai" />

唯一ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1` 已实际单次完成并退出，不能再次执行。06:52:29.907745—07:03:09.119954+08，elapsed639.2123607322574秒、GPU472.8681586775929秒/0.13135226629933136GPUh；status=diagnostic_completed、diagnosis=replay_difference、exit0。wrapper2466627/uv2466628/python2466631全部真实退出；22证据文件SHA另实核、52源码current/producerGit一致，原review/failed/stop/旧已完成诊断来源凭据未变。

实际3物理更新全部returned：loss20.720826983451843/20.66938054561615/20.66938054561615；监督36873/37337/37337，64trip×32micro；lr0/6.172839506172839e-6/相同。独立seed42、本次自己的step1恢复，原失败与已完成旧诊断均未重跑。

立即restore4930数值叶全部exact；两路径32个micro的真实padding后input/attention/labels与ID、所有记录的RNG、每micro标量loss均exact。最早记录差异在micro_backward:0：189累计梯度摘要不同（188个LoRA B及新增token参数），即已在clip/optimizer之前出现；这不能定位具体forward/backward算子。逐micro只有摘要，无逐元素误差。

最终adapter393张量中197非bitwise一致，26张量9632元素超原rtol2e-4/atol2e-6，maxabs9.8496675491333e-6、maxratio4.446220168398322；其中196 LoRA A exact，196 LoRA B均非exact、25张量33元素超阈值，新增token张量9599元素超阈值。loss通过原容差不能替代adapter检查。原SFT工程仍失败、下游仍停止；rootcause/release_gate/sft_release_allowed均false，无resume、完整两轮SFT、VALraw或LLM/GPS质量。

六个10% tokenizer及CPU66链均完成退出；07:08完整/proc+nvidia-smi实查无项目worker或GPU预留，8/8GPU空闲。下一步依据已保存证据设计独立数值定位，不能重跑此次或旧诊断、放宽阈值或恢复旧队列；E5自己的10%SFT/VAL与兼容调度、其余阶段三四七任务/比例/实际token-compute公平gate仍待推进。TEST封存。


Notion原方案/执行页/E3-c/原失败卡/已存在microtrace卡同步，无新卡。分页运行100+7，18组+107运行=125唯一ID，has_more=false；101完成5失败1政策取消0运行，工程105/pilot10运行84。


---

### CPU66链完成与独立microtrace单次启动

<date start="2026-11-15" start-time="06:55" time-zone="Asia/Shanghai" />

Porto E3-a destination任务独立终态：固定TRAIN51377/VAL2422共53799行原Qwen text/token/ID/边界/长度/统计独立重建通过，307/17失败prefix全部保留；43源码current/producerGit一致。原uv2451836/python2451839已退出，非encoder/RQ/FMM数值重放或LLM质量。 started=2026-11-14T22:36:00.051576+00:00；finished=2026-11-14T22:43:35.781488+00:00；elapsed=455.73029793053865秒；exit0 receipt和真实producer退出实核。

Porto E3-a destination SFT CPU预检：102 reader边界、canonical后seed42+epoch两轮完整51377ID排列，各803组尾49；监督102754/轮205508两轮、context7069524/轮。1606更新仅未来预算，无1.7B forward/optimizer，48源码current/producerGit一致，actual_budget_matched=false。 started=2026-11-14T22:44:06.961203+00:00；finished=2026-11-14T22:46:51.539700+00:00；elapsed=164.58180775120854秒；exit0 receipt和真实producer退出实核。

Chengdu E3-c SFT逐micro梯度诊断：已登记唯一新ID单次启动，worker运行中。真实uv2466628/python2466631、父2466627/2466628、startticks1128543611/1128543614，ROOTcwd/实际--output/CUDA0/OMP MKL OPENBLAS2核验。启动前GPU0=1MiB/0%，CPU66完成并退出后共享CPU槽空闲；诊断持CPU槽公开执行。当前尚无完成/replay结论，原rootcause/release_gate=false。 worker started=2026-11-14T22:52:29.907745+00:00；producerGit=0142cf63b2e2bf1874b67d6448f8d90bd311f6e6。

CPU recovery attempt2已completed66launch66成功receipt，controller1578421/1578424真实退出；全66receipt与当前manifest SHA另核。六tokenizer全100epoch2600updates完成退出；原tokenizercontroller退出6launch、原SFTdownstream失败退出1/0；14/70/89pin未改。原两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。

启动前临时机械检查脚本误用receipt不存在的manifest_path字段，发生在任何launch/output创建前；修正为receipt.job.output对应JSON/run.json，全部SHA校验通过后仅实际启动一次，不是实验失败或重试。未改任何被pin源码、未新增自动queue。下一步监控新microtrace真实终态并从记录定位梯度/clip/optimizer分歧；不可重跑该ID/旧诊断/原SFT队列。CPU66完成后E5兼容约束可重新评估，自己的10%SFT/VAL及其余阶段三四7任务/比例/实际tokencompute公平/数值gate仍待推进。


Notion原方案/执行页/E3-a/E3-c/原失败卡/最后终态完成卡及2新增运行卡同步。分页运行100+7，18组+107运行=125唯一ID，has_more=false，{'已完成': 100, '失败': 5, '已取消': 1, '运行中': 1}；工程104/pilot10运行84。无源码变更/新queue；新microtrace已实际单次启动，勿再执行。


---

### Porto E3-a 10% prefix80编码、消费及destination语料完成与终态交接

<date start="2026-11-15" start-time="06:36" time-zone="Asia/Shanghai" />

Porto E3-a prefix80真实编码：固定TRAIN51377/VAL2422TRAIN51070matched+307unmatched_disconnected、VAL2405matched+17失败全部保留；prefix原点1748456/80547、RQ tuples237329/10907；28JSONL片26/2尾177/374 SHA另实核，原uv2425280/python2425283退出。先选整trip再取原序列[0:floor(4N/5)]，固定10%人口不变。 status=completed；started=2026-11-14T22:03:00.559568+00:00；finished=2026-11-14T22:23:08.128942+00:00；elapsed=1207.5698267165571秒。

Porto E3-a prefix80编码独立消费：全53799 canonical IDs/原GPS指纹/route/点数/时间/latent支持/失败/grammar/码本统计和来源SHA核验；非encoder/RQ/FMM独立数值重放或LLM质量。 status=passed；started=2026-11-14T22:23:49.914860+00:00；finished=2026-11-14T22:28:42.982692+00:00；elapsed=293.0706834066659秒。

Porto E3-a destination语料：只固定TRAIN51377/VAL2422 canonical IDs，1024分片+尾177/374；prefix prompt先构造，再读取独立road标签；TRAIN307/VAL17失败prefix保留，target为road+EOS两token，原Qwen tokenizer。不加载1.7B权重/forward/optimizer；无截断，actual_budget_matched=false。 status=completed；started=2026-11-14T22:29:02.576659+00:00；finished=2026-11-14T22:35:25.488719+00:00；elapsed=382.9125197157264秒。 train统计={"status": "completed", "expected": 51377, "samples": 51377, "selected_unique_coverage": true, "status_counts": {"matched": 51070, "unmatched_disconnected": 307}, "token_lengths": {"prefix": {"mean": 135.6009498413687, "min": 59, "max": 328, "quantiles": {"0.5": 131.0, "0.9": 170.0, "0.95": 183.0, "0.99": 215.0}}, "target": {"mean": 2.0, "min": 2, "max": 2, "quantiles": {"0.5": 2.0, "0.9": 2.0, "0.95": 2.0, "0.99": 2.0}}, "context": {"mean": 137.6009498413687, "min": 61, "max": 330, "quantiles": {"0.5": 133.0, "0.9": 172.0, "0.95": 185.0, "0.99": 217.0}}}} validation统计={"status": "completed", "expected": 2422, "samples": 2422, "selected_unique_coverage": true, "status_counts": {"matched": 2405, "unmatched_disconnected": 17}, "token_lengths": {"prefix": {"mean": 133.29644921552435, "min": 59, "max": 310, "quantiles": {"0.5": 129.0, "0.9": 167.0, "0.95": 179.0, "0.99": 207.0}}, "target": {"mean": 2.0, "min": 2, "max": 2, "quantiles": {"0.5": 2.0, "0.9": 2.0, "0.95": 2.0, "0.99": 2.0}}, "context": {"mean": 135.29644921552435, "min": 61, "max": 312, "quantiles": {"0.5": 131.0, "0.9": 169.0, "0.95": 181.0, "0.99": 209.0}}}}

Porto E3-a destination任务独立终态：对全53799行原Qwen text/token/ID/边界/长度/统计独立重建，非encoder/RQ/FMM数值重放或LLM质量。 status=running；started=2026-11-14T22:36:00.051576+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2451836, 'ppid': 1578424, 'start_ticks': 1128444654, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2451839, 'ppid': 2451836, 'start_ticks': 1128444657, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；真实--output已核；没有完成receipt，不能提前放行。

实查snapshot 2026-11-14T22:36:15.775498+00:00：原CPU recovery活65launch/64成功receipt；六tokenizer全部100epoch2600updates完成并退出，tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0，14/70/89pins一致。8/8GPU空闲，sharedCPUslot由当前任务持有。microtrace唯一新ID仍已登记未执行；finalreview SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码/原stop保持。只有当前worker退出+成功receipt落盘、无CPUworker/预留且CPUslot/GPU均闲置才能显式单次执行；不抢占/隐藏argv/绕锁/复跑旧诊断/恢复失败队列。rootcause/release_gate=false。

本次仅原CPU队列真实交接记录，无源码修改、人工实验派发、新queue、完整两轮SFT/VAL raw/LLM/GPS质量或正式结论，TEST封存。继续原CPU66链、已登记microtrace资源窗口、E5自身10%SFT/VAL兼容调度及阶段三四七任务/比例/实际tokencompute公平gate。


Notion原方案/执行页/E3-a/Porto prefix80编码完成卡及3新增实际工序卡同步。分页18组+105运行=123唯一ID，has_more=false；{'已完成': 98, '失败': 5, '已取消': 1, '运行中': 1}；工程102，pilot10运行82。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-a 10% given_route终态/CPU预检完成与prefix80交接

<date start="2026-11-15" start-time="06:04" time-zone="Asia/Shanghai" />

Porto E3-a given_route任务独立终态：全53799行固定TRAIN51377/VAL2422原Qwen text/token/ID/边界/长度/统计重建通过；原uv2416575/python2416578真实退出，43源码current/producerGit一致。非encoder/RQ/FMM数值重放或LLM质量。 status=passed；started=2026-11-14T21:52:35.588819+00:00；finished=2026-11-14T21:59:23.924583+00:00；elapsed=408.33627579547465秒。

Porto E3-a given_route SFT CPU预检：102 reader边界、canonical后seed42+epoch两轮完整51377ID排列、每轮803组尾49通过；监督2594420/轮、5188840两轮，context16422589/轮。1606更新仅未来预算，没有1.7B forward/optimizer，actual_budget_matched=false。uv2422967/python2422971真实退出；48源码current/producerGit一致。 status=completed；started=2026-11-14T22:00:07.040018+00:00；finished=2026-11-14T22:02:32.710105+00:00；elapsed=145.67346476390958秒。

Porto E3-a prefix80真实编码：固定TRAIN51377/VAL2422先选整trip再原点[0:floor(4N/5)]前缀，自己的passed100epoch10%E3-a CPU1 FP32batch1重新整个prefix encoder/RQ forward，ceil(prefixN/8)tuple与三奇偶bit，无旧全量codes复用。独立旧prefix matching带SHA复用，失败保留，2048分片+尾177/374。尚无完成receipt或独立消费；34源码current/producerGit一致。 status=running；started=2026-11-14T22:03:00.559568+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2425280, 'ppid': 1578424, 'start_ticks': 1128246718, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2425283, 'ppid': 2425280, 'start_ticks': 1128246721, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；实际--output已核。

完整snapshot 2026-11-14T22:03:43.176105+00:00：原CPU recovery活62launch/61成功receipt；六tokenizer均100epoch2600updates完成退出，tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0；14/70/89pin一致。8/8GPU空闲但sharedCPUslot由prefix编码占用。microtrace唯一新ID仍已登记未执行/无output、launch或卡；finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码和原stop不变。仅当前worker真实退出+成功receipt、无CPUworker/预留且CPUslot/GPU均闲时可显式单次执行；不抢占/隐藏argv/绕锁/重建review/复跑旧诊断/恢复失败SFT队列。rootcause/release_gate=false。

本次仅原CPU交接记录，无源码修改/手动实验派发/新queue/完整两轮SFT/VAL raw/LLM/GPS质量；TEST封存。初次收集恰逢预检完成，旧快照与新receipt不一致的assert在写入前停止，刷新06:03:43后通过，非实验失败。继续原CPU66链、microtrace资源窗口、E5自身10%SFT/VAL兼容调度与阶段三四七任务/比例/实际tokencompute公平及数值gate。


Notion原方案/执行页/E3-a/Porto given_route任务终态完成卡及2新增实际工序卡同步。分页18组+102运行=120唯一ID，has_more=false；{'已完成': 95, '失败': 5, '已取消': 1, '运行中': 1}；工程99，pilot10运行79。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-a 10% native编码完成与任务交接

<date start="2026-11-15" start-time="05:53" time-zone="Asia/Shanghai" />

Porto E3-a native真实编码：固定TRAIN51377/VAL2422全部encoded，missing_match_input0；原点2211241/101905、RQ tuples298614/13786；28JSONL片26/2尾177/374 SHA另实核，原uv2394336/python2394339退出。full_native仅视图名，仍固定10%。 status=completed；started=2026-11-14T21:25:23.186249+00:00；finished=2026-11-14T21:41:26.544017+00:00；elapsed=963.3582220133394秒。

Porto E3-a native编码独立消费：全53799 canonical IDs/原GPS指纹/route/点数/时间/latent支持/失败/grammar/码本统计和来源SHA核验；非encoder/RQ/FMM独立数值重放或LLM质量。 status=passed；started=2026-11-14T21:42:09.900113+00:00；finished=2026-11-14T21:45:33.254232+00:00；elapsed=203.3569009155035秒。

Porto E3-a given_route语料：只固定TRAIN51377/VAL2422 canonical IDs，1024分片+尾177/374；公开route desc只读不读旧answer，自己的10% E3-a codes为target，原Qwen tokenizer。不加载1.7B权重/forward/optimizer；无截断，actual_budget_matched=false。 status=completed；started=2026-11-14T21:46:13.428910+00:00；finished=2026-11-14T21:51:50.660443+00:00；elapsed=337.23203769512475秒。 TRAIN target均值50.497693520446894/max204、contextmax831；VAL target均值49.535920726672174/max164、contextmax682；54parquet片51/3尾177/374 SHA另实核。

Porto E3-a given_route任务独立终态：对全53799行原Qwen text/token/ID/边界/长度/统计独立重建，非encoder/RQ/FMM数值重放或LLM质量。 status=running；started=2026-11-14T21:52:35.588819+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2416575, 'ppid': 1578424, 'start_ticks': 1128184205, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2416578, 'ppid': 2416575, 'start_ticks': 1128184208, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；真实--output已核；没有完成receipt，不能提前放行。

实查snapshot 2026-11-14T21:52:35.704412+00:00：原CPU recovery活60launch/59成功receipt；六tokenizer全部100epoch2600updates完成并退出，tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0，14/70/89pins一致。8/8GPU空闲，sharedCPUslot由当前任务持有。microtrace唯一新ID仍已登记未执行；finalreview SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码/原stop保持。只有当前worker退出+成功receipt落盘、无CPUworker/预留且CPUslot/GPU均闲置才能显式单次执行；不抢占/隐藏argv/绕锁/复跑旧诊断/恢复失败队列。rootcause/release_gate=false。

本次仅原CPU队列真实交接记录，无源码修改、人工实验派发、新queue、完整两轮SFT/VAL raw/LLM/GPS质量或正式结论，TEST封存。继续原CPU66链、已登记microtrace资源窗口、E5自身10%SFT/VAL兼容调度及阶段三四七任务/比例/实际tokencompute公平gate。


Notion原方案/执行页/E3-a/Porto native编码完成卡及3新增实际工序卡同步。分页18组+100运行=118唯一ID，has_more=false；{'已完成': 93, '失败': 5, '已取消': 1, '运行中': 1}；工程97，pilot10运行77。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### E3-a 10%交接：Chengdu prefix和destination链完成，Porto native编码接管

<date start="2026-11-15" start-time="05:35" time-zone="Asia/Shanghai" />

Chengdu E3-a prefix80编码04:55:00.939270+08 completed1272.4946892857552秒；独立消费05:01:11.093468+08 passed355.54786319099367秒。固定TRAIN51653/VAL2605，42失败TRAIN prefix保留，28分片SHA通过；RQ tuples315184/15756，不缩原人口分母。destination语料05:09:19.615734+08 completed461.3738825060427秒，54片SHA通过；任务终态05:19:14.533731+08 passed569.8828549087048秒，全54258行text/token/ID/边界/统计重建；其CPU预检05:23:08.279120+08 completed212.33241013996303秒，102 reader边界、两轮完整51653ID各808组尾5通过，监督103306/轮206612两轮，context6989970/轮。1616更新只是未来预算，无1.7B forward/optimizer或实际token公平匹配。

Porto E3-a模型CPU终态05:23:37.228559—05:24:56.257749+08 passed79.02965980581939秒并退出；100epoch2600updates、每epoch298614RQ支持、final=epoch100、615FP32参数/613AdamW槽/2无槽/LR通过，worker核238文件；本轮另核4显式checker源码current/producerGit。前99checkpoint仅SHA/metadata，CUDA RNG仅格式，旧native-cache历史未单独pin，非resume。原CPU队列随后05:25:23.186249+08自动开始其full_native编码，固定TRAIN51377/VAL2422，CPU1 FP32batch1全点重新forward，不复用旧全量codes；真实uv2394336/python2394339与ROOTcwd/父/startticks/空CUDA/线程1及34源码核验，仍running。

05:35:20.046700+08完整snapshot：原CPU recovery活57launch56成功receipt，六个tokenizer全完成退出；tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0，14/70/89pin一致。8/8GPU空闲但sharedCPUslot被Porto编码持有。已登记microtrace唯一新ID仍未执行，finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码及原stop须保持；只有当前worker退出+成功receipt、无其他CPUworker/预留且CPUslot/GPU均闲置时单次执行。不抢占/隐藏argv/绕锁/复跑已完成诊断/恢复失败SFT队列。rootcause/release_gate=false。

本轮仅记录原CPU队列的真实交接，不修改源码或手动派发。编码/语料/预检和CPU终态是工程与数据证据，非独立encoder/RQ/FMM数值重放、LLM生成质量或正式假设结论；无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。继续原CPU66链、microtrace资源交接及E5自身10%SFT/VAL兼容调度和阶段三四七任务/比例/实际tokencompute公平gate。


Notion原方案/执行页/E3-a/Chengdu prefix编码完成卡及6新增实际工序卡同步。分页18组+97运行=115唯一ID，has_more=false；{'已完成': 90, '失败': 5, '已取消': 1, '运行中': 1}；工程94，pilot10运行74。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-b destination终态与两项CPU预检完成，Chengdu E3-a prefix80接管

<date start="2026-11-15" start-time="04:37" time-zone="Asia/Shanghai" />

Porto E3-b destination任务终态04:26:36.030270+08 passed541.6296859588474秒并真实退出，全53799行原Qwen text/token/ID/边界/统计重建，TRAIN307/VAL17失败prefix保留；43源码current/producerGit一致，exit0成功凭据通过。非encoder/RQ/FMM数值重放或LLM质量。

其destination SFT CPU预检04:26:50.928242—04:29:37.549884+08完成166.62476601451635秒；102 reader边界、两轮完整51377 canonical ID各803组尾49；监督102754/轮、205508两轮，context13126373/轮。随后Chengdu E3-a given_route CPU预检04:30:19.533406—04:33:29.205974+08完成189.67568877339363秒；102 reader边界、两轮完整51653ID各808组尾5；监督3358020/轮、6716040两轮，context13801374/轮。两预检Git均b5830ac84d24f340cb60d982a27705eab1edfece、各48源码相等、exit0且真实退出；1606/1616更新仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。

原CPU recovery attempt2现51launch50成功receipt，04:33:48.445068+08自动worker启动Chengdu E3-a prefix80编码，Gitb5830ac。04:37:30.209095+08完整snapshot真实uv2354322/python2354335、父1578424/2354322、startticks1127711504/1127711506，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；34源码current/producerGit一致。自己的100epoch10%E3-a+passedCPU模型终态，固定TRAIN51653/VAL2605先选trip再[0:floor(4N/5)]原点，CPU1 FP32batch1全冻结真实重做全prefix encoder/RQ forward，ceil(prefixN/8)tuple与三奇偶bit；不读取旧全量codes。独立prefixmatching带SHA复用、失败保留、2048+尾453/557。尚running，无完成receipt或独立消费，禁止人工重复。

六tokenizer全100epoch2600updates完成退出；tokenizercontroller6launch正常退出、CPU恢复活51/50、原SFTdownstream失败退出1/0，14/70/89pin一致。8/8GPU空闲但CPUslot被Ch E3-a编码持有；已登记microtrace新ID仍无output/launch，52pin、finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077及原stop未变。只在worker退出+成功receipt、无CPU预留且CPUslot/GPU都空闲时显式单次执行；不抢占/绕锁/复跑旧诊断或恢复失败队列。rootcause/release_gate=false，无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

本轮初次SSH超时，EasyConnect显示会话过期；处理提示后SSH恢复，以上结果均为恢复后的远端实核，不将连接问题记作实验失败。


Notion原方案/执行页/E3-a/E3-b/Porto destination终态完成卡及两预检、Ch E3-a prefix80编码新卡同步。分页18组+91运行=109唯一ID，has_more=false；{'已完成': 84, '失败': 5, '已取消': 1, '运行中': 1}；工程88，pilot10运行68。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-b 10% prefix80编码、消费及destination语料完成，任务终态接管

<date start="2026-11-15" start-time="04:17" time-zone="Asia/Shanghai" /> prefix80编码于04:03:14.993990+08 completed1539.1076737288386秒，原uv2309272/python2309275真实退出。固定TRAIN51377/VAL2422：TRAIN51070matched+307unmatched_disconnected、VAL2405matched+17失败均保留；prefix点1748456/80547，RQ tuples1071440/48684。28JSONL片26/2尾177/374 SHA另实核，34源码current/producerGit一致。生产Gitf398e40f17e37fe41924c4681384e04e955aea71。

原CPU自动04:03:39.357158—04:09:03.487536+08完成独立编码消费，passed324.13308347016573秒并真实退出。全53799 canonical ID、原prefix GPS指纹/route/support/点数/时间/失败/grammar/码本统计与来源SHA核验，35源码一致；非encoder/RQ/FMM数值重放或LLM质量。

原CPU自动04:09:27.217508—04:17:09.768146+08完成destination任务语料，completed462.55113677307963秒并真实退出，原uv2334117退出。固定TRAIN51377/VAL2422，54parquet片51/3尾177/374 SHA另实核，41源码一致；307/17失败prefix保留。所有target是road+EOS两token，TRAIN/VAL prefix均值253.4912314849057/246.3637489677952、contextmax693/655，无截断，actual_budget_matched=false。先prefix prompt再读独立road标签，不读端点坐标或全TRAIN class support；无1.7B权重forward/optimizer。

CPU recovery attempt2现48launch47成功receipt，自动worker04:17:34.400995+08启动destination任务独立终态，Git1153eb43957841e0446512885278293d61789a0a（以上消费/语料亦同Git）。04:17:39.106098+08完整snapshot真实uv2340471/python2340474、父1578424/2340471、startticks1127614105/1127614107，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；43源码current/producerGit一致。全53799行原Qwen text/token/ID/边界/统计重建进行中，无passed/receipt，不提前放行SFT。后续仍由原CPU66队列接管，不人工重复或重试。

六tokenizer全部100epoch2600updates完成退出；tokenizercontroller6launch正常退出，CPU恢复活48/47，原SFTdownstream失败退出1/0，14/70/89pin一致。8/8GPU空闲但sharedCPUslot由任务终态持有。新microtrace唯一ID仍已登记未执行；review SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52pin/原stopSHA需报告前再核。只在当前worker退出+成功receipt、无CPUworker/预留且CPUslot/GPU均闲时显式单次执行；不抢占/绕锁/隐藏argv/重建review/复跑旧诊断或恢复失败队列。rootcause/release_gate=false，无完整两轮SFT/VALraw/LLM/GPS质量；TEST封存。E5自身10%SFT/VAL兼容调度、其余阶段三四七任务/比例/实际tokencompute公平/数值gate待推进。


Notion原方案/执行页/E3-b/原prefix编码完成卡与新增prefix消费、destination语料、destination终态卡同步。分页18组+88运行=106唯一ID，has_more=false；{'已完成': 81, '失败': 5, '已取消': 1, '运行中': 1}；工程85，pilot10运行65。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-b 10% given_route终态与CPU预检完成，prefix80编码接管

<date start="2026-11-15" start-time="03:47" time-zone="Asia/Shanghai" />

Porto E3-b given_route任务独立终态03:25:26.547437—03:34:24.118025+08 passed537.5709590408951秒并真实退出，固定TRAIN51377/VAL2422全53799行原Qwen text/token/ID/边界/统计重建；43源码current/producerGit一致。非encoder/RQ/FMM数值重放或LLM质量。

原CPU自动03:34:42.399740—03:37:16.323820+08完成given_route SFT CPU预检，153.92726850882173秒并退出，Gitf398e40f17e37fe41924c4681384e04e955aea71；48源码current/producerGit一致。102 reader边界、canonical后seed42+epoch两轮完整51377ID，各803组尾49；监督12160277/轮、24320554两轮，context25988446/轮。1606更新仍仅未来预算；无1.7B forward/optimizer，actual_budget_matched=false。

原CPU recovery attempt2现45launch44成功receipt，自动worker03:37:35.886805+08启动Porto E3-b prefix80编码，Gitf398e40f17e37fe41924c4681384e04e955aea71。03:47:11.786271+08完整snapshot真实uv2309272/python2309275、父1578424/2309272、startticks1127374243/1127374245，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1，34源码current/producerGit核验。固定TRAIN51377/VAL2422先选trip再原点[0:floor(4N/5)]，自己的100epoch10%E3-b CPU1 FP32batch1重编码开放尾块，旧独立prefix matching按SHA复用，失败保留，2048+尾177/374。仍running、无完成receipt/独立消费，不提前放行或人工重复。

六tokenizer全100epoch2600updates完成退出；tokenizercontroller6launch正常退出，CPU恢复活45/44，原SFTdownstream失败退出1/0，14/70/89pin相同。8/8GPU闲置但CPUslot被prefix编码持有；microtrace唯一新ID仍已登记未执行、无output/launch，finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52pin/原stopSHA不变。当前worker退出+成功receipt、无CPUworker/预留且CPUslot/GPU均闲时才显式单次执行，不抢占/绕锁/隐藏argv/重建review/复跑旧诊断或恢复失败队列。rootcause/release_gate=false；无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。


Notion原方案/执行页/E3-b/原任务终态完成卡与新增CPU预检、prefix80编码卡同步。分页18组+85运行=103唯一ID，has_more=false；{'已完成': 78, '失败': 5, '已取消': 1, '运行中': 1}；工程82，pilot10运行62。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-b 10%语料完成，独立任务终态接管

<date start="2026-11-15" start-time="03:27" time-zone="Asia/Shanghai" />

Porto E3-b given_route语料03:17:19.888747—03:25:05.272076+08 completed，465.38379742205143秒；原uv2291521/python2291524已退出。固定TRAIN51377/VAL2422，54parquet片51/3尾177/374 SHA另实核，41源码current/producerGit一致。TRAIN target平均236.68717519512623/max703、contextmax1335；VAL target平均230.8918249380677/max660、contextmax1210，无截断。actual_budget_matched=false，无1.7B权重/forward/optimizer。

原CPU自动03:25:26.547437+08启动Porto E3-b given_route任务独立终态，producerGit26e0b9f5e25b3ae7965ffd5c7572c202afb1508c。实际uv2298042/python2298045、父1578424/2298042、startticks1127301313/1127301315，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1核验；43源码current/producerGit一致。全53799行原Qwen text/token/ID/边界/统计逐行重建；当前running，无passed/receipt。非encoder/RQ/FMM数值重放或LLM质量。

原CPU恢复队列43launch42成功receipt仍活；六tokenizer全完成退出，tokenizercontroller6launch正常退出、原SFT下游失败退出1/0，14/70/89pin相同。8/8GPU闲置但CPUslot为任务终态持有；microtrace已登记未执行，reviewSHA/52pins/原stop未改，同ID无output/launch；不抢占/绕锁/恢复失败队列，rootcause/release_gate=false。没有完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

Notion原方案/执行页/E3-b/原编码完成卡与新增编码消费、任务语料卡同步。分页18组+83运行=101唯一ID，has_more=false；{'已完成': 76, '失败': 5, '已取消': 1, '运行中': 1}；工程80，pilot10运行60。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### Porto E3-b 10%编码与消费完成，原CPU自动交接任务语料

<date start="2026-11-15" start-time="03:20" time-zone="Asia/Shanghai" />

full_native编码 started 2026-11-14T18:41:25.547829+00:00，status completed，finished 2026-11-14T19:12:21.191391+00:00，elapsed 1855.6440299805254秒。固定TRAIN51377/VAL2422全部encoded，missing_match_input=0；原点2211241/101905，RQ tuples1299317/59792；28JSONL片26/2、尾177/374全部SHA另实核。full_native仅视图名，仍10%。 34源码current/producerGit一致。exit0成功receipt及真实producer退出已核。

full_native编码独立终态 started 2026-11-14T19:12:41.847681+00:00，status passed，finished 2026-11-14T19:16:50.832734+00:00，elapsed 248.98785891756415秒。全部53799条canonical ID/原GPS指纹/route/点数/时间/块支持/失败/grammar/码本统计及来源SHA核验；非encoder/RQ/FMM独立数值重放，不是LLM质量。 35源码current/producerGit一致。exit0成功receipt及真实producer退出已核。

given_route任务语料 started 2026-11-14T19:17:19.888747+00:00，status running，finished 尚未完成，elapsed 未完成秒。原CPU队列自动接管；固定TRAIN51377/VAL2422，公开route desc不读旧answer、自己的10%codes目标，原Qwen tokenizer、1024+尾177/374。真实uv2291521/python2291524、ROOTcwd/父/startticks/实际--output/空CUDA/OMP MKL OPENBLAS1核验。未完成、无任务独立终态；无1.7B权重/forward/optimizer。 41源码current/producerGit一致。当前无完成receipt。

六tokenizer全100epoch2600updates完成退出；原tokenizercontroller6launch正常退出，CPU恢复队列42launch41成功receipt仍活，原SFT下游失败退出1/0，14/70/89pin相等。8/8GPU空闲，但sharedCPUslot已被任务占用。microtrace新ID已登记未执行，52pin/reviewSHA与原stop未改；不抢占或重复派发。rootcause/release_gate=false；没有完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

Notion原方案/执行页/E3-b/原编码完成卡与新增编码消费、任务语料卡同步。分页18组+82运行=100唯一ID，has_more=false；{'已完成': 75, '失败': 5, '已取消': 1, '运行中': 1}；工程79，pilot10运行59。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。


---

### 10% destination终态/预检完成与Porto E3-b编码交接

Ch E3-b destination CPU预检02:35:38.210410—02:39:21.934102+08 completed 223.72697383351624秒且真实退出。48源码current/producerGit一致；102 reader边界、canonical后seed42+epoch两轮完整51653ID，各808组尾5通过。每轮监督103306/context10272659，两轮监督206612；1616更新仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。Git `a07897c0d2da08ed90bcbef6592280b76c8859d7`；runSHA `2595471646fda84ed422510b11af42019f07ddba7d29a3df9152a97001cb9d7c`；exit0receiptSHA `ac30f9cc88984c3156b94ed96313cb17c92af90442d6087980ffd7b87f36a206`。

Porto E3-b tokenizer CPU终态，started 2026-11-14T18:39:39.624755+00:00；status passed，finished 2026-11-14T18:41:06.886345+00:00，elapsed 87.2620628233999秒。exit0且真实argv退出receipt已核；100epoch2600updates自己的10%模型认证通过。 本轮另核4显式源码current/producerGit一致；不把显式checker数量冒称完整来源闭包。

Porto E3-b full_native编码，started 2026-11-14T18:41:25.547829+00:00；status running，finished 尚未结束，elapsed 未完成秒。当前真实uv/python及ROOTcwd/父/startticks/--output/空CUDA/CPU1均已核；自己的passed100epoch10%模型，全53799trip原点重编码，尚无完成receipt或独立编码消费。 本轮另核34显式源码current/producerGit一致；不把显式checker数量冒称完整来源闭包。

Ch E3-b destination语料与任务终态均已完成（全54258行，42失败保留）。CPU recovery 40launch39成功receipt，六tokenizer全完成退出；原tokenizercontroller6launch正常退出，原SFTdownstream失败退出1/0，14/70/89pin未改。8/8GPU空闲，CPUslot由Porto编码持有；已登记microtrace新ID仍未执行，52pin/原stopSHA未改，不抢占、不重试、不恢复旧队列。完整两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。


模型终态实际核验238源/产物文件，100epoch/2600updates、每epoch1299317 RQ支持，final model=epoch100；真实615个FP32参数、613 AdamW槽/2无槽及100epoch LR通过。前99 checkpoint仅SHA/metadata、CUDA RNG仅格式，native-cache历史未单独pin局限保留。

---

### Chengdu E3-b 10% prefix80编码及独立消费完成，destination语料接管

<date start="2026-11-15" start-time="02:15" time-zone="Asia/Shanghai" /> prefix80编码于02:08:04.629512+08 completed1581.8801413532346秒并真实退出，Git1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae。固定TRAIN51653/VAL2605；TRAIN51611 matched+42 unmatched_disconnected、VAL2605 matched，失败全部保留。前缀点2356595/117750、RQ tuples888979/44512。26/2共28JSONL片尾453/557另核SHA，34源码current/producerGit一致。

原CPU自动02:08:22.936042—02:14:58.733699+08完成prefix80独立消费，passed395.8004623167217秒并退出，Gitc774abfa587e46255a5f25b62d6383a04f5df489。全54258 canonical ID、原prefix GPS指纹/route/support/时间/失败/grammar/码本统计与SHA核验，35源码一致；不是encoder/RQ/FMM数值重放或LLM质量。

CPU recovery attempt2现36launch35成功receipt，自动worker02:15:20.444287+08启动destination语料，Gitc774abfa。02:15:52.329431+08完整snapshot真实uv2239208/python2239211，父1578424/2239208、startticks1126880697/1126880699、ROOTcwd/实际--output、空CUDA/OMP MKL OPENBLAS1；41源码current/producerGit一致。只固定TRAIN51653/VAL2605，prefix prompt先构造再读独立road标签，不读端点坐标/全TRAIN class support，42失败保留；原Qwen tokenizer、road+EOS两token、1024+尾。仍running，无完成receipt或任务终态，无1.7B权重forward/optimizer。

六tokenizer全部100epoch2600updates完成退出；tokenizercontroller6launch正常退出，CPU恢复活36/35，原downstream失败退出1/0，14/70/89pin一致。8/8GPU符合空闲门槛，但CPUslot由destination语料占有。已登记microtrace唯一ID仍无output/launch/执行，review SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码pin和原stopSHA不变。只在当前worker退出+receipt落盘、无其他CPUworker/预留且CPUslot/GPU均闲置时显式单次执行，不抢占/隐藏/绕锁/重建登记/复跑旧诊断或恢复失败队列。原根因和release_gate仍false。无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存；E5兼容调度及其余阶段三四、实际tokencompute公平仍待推进。


---

### Chengdu E3-b 10%任务终态、CPU预检完成，prefix80编码接管

<date start="2026-11-15" start-time="01:45" time-zone="Asia/Shanghai" /> Ch E3-b given_route任务独立终态于01:37:16.794887+08 passed570.5953938178718秒并真实退出，固定TRAIN51653/VAL2605全54258行原Qwen text/token/ID/边界/统计重建；43源码current/producerGit一致。不是encoder/RQ/FMM数值重放或LLM质量。

原CPU自动01:37:39.051917—01:40:58.589814+08完成given_route SFT CPU预检，199.5411520525813秒并退出；48源码current/producerGit一致，102 reader边界、canonical后seed42+epoch两轮完整51653ID、每轮808组尾5通过。每轮监督8449765/context18893119，两轮监督16899530；1616更新仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。

CPU recovery attempt2现34launch33成功receipt，自动worker01:41:42.749839+08启动Ch E3-b prefix80编码，Git1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae。01:45:12.938400+08完整snapshot真实uv2207595/python2207598、父1578424/2207595、startticks1126678940/1126678942、ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS1；34源码current/producerGit一致。固定TRAIN51653/VAL2605先选trip再[0:floor(4N/5)]，自己的100epoch10%E3-b CPU1 FP32 batch1重编码开放尾块、旧独立prefix匹配带SHA复用，失败保留，2048+尾453/557。仍running，尚无completed或独立消费receipt，不重复派发。

六tokenizer均完成并退出，原tokenizercontroller退出6launch、CPU恢复存活34/33、原downstream失败退出1/0，14/70/89pin一致。当前8/8 GPU符合空闲门槛，但共享CPUslot非阻塞检查被prefix编码占用。已登记microtrace唯一ID仍无output/launch/执行，finalreview SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52pin与原stopSHA不变。只有当前worker退出+receipt落盘、无CPU预留且CPU/GPU均闲置时显式单次执行，不抢占/绕锁/恢复旧失败队列或复跑旧诊断。根因和release_gate仍false；无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。


---

### Chengdu E3-b 10%语料完成，独立任务终态接管

<date start="2026-11-15" start-time="01:30" time-zone="Asia/Shanghai" /> Ch E3-b given_route语料01:19:36.425735—01:27:26.591210+08完成，470.16596166975796秒，uv2159911/python2159914已退出。固定TRAIN51653/VAL2605，51/3共54parquet片、尾453/557，54片SHA另实核；41源码current/producerGit一致。TRAIN target均值163.5871101388109/max717、contextmax1176；VAL target均值162.93320537428022/max755、contextmax1144，无截断，actual_budget_matched=false。只公开desc+自己的10%codes目标，无1.7B权重/forward/optimizer。

原CPU自动01:27:46.199914+08启动Ch E3-b given_route任务独立终态。01:30:12snapshot真实uv2167280/python2167283，父1578424/2167280，startticks1126595261/1126595263，ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS1已核，43源码current/producerGit一致。将原Qwen tokenizer逐行重建全54258条text/token/ID/边界/长度/统计及来源SHA；当前running、无passed或receipt。非encoder/RQ/FMM数值重放或LLM质量。

原CPU recovery活32launch31成功receipt；六个tokenizer均100epoch2600updates完成退出，原tokenizercontroller6launch正常退出、旧SFTdownstream失败退出1/0，14/70/89pin一致。GPU0/4/5/6/7空闲，共享CPU槽由任务终态持有。

新microtrace唯一ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1` 已登记但仍未执行；final review a46677ac5a13738224035aee4218a99b4fe2e3c3/SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码pin与原stopSHA实核不变，同ID历史输出为空。CPU槽非阻塞检查被占用，不抢占；待当前worker真实退出且receipt落盘、无CPU预留及CPU/GPU均闲置再显式单次执行。旧diagnostic attempt1已完成，不复跑。根因和release_gate仍false，无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。


---

### Ch E3-b 10%编码与消费均完成，原CPU自动启动语料

<date start="2026-11-15" start-time="01:20" time-zone="Asia/Shanghai" /> Ch E3-b固定10% native编码于01:13:45.263908+08 completed，1845.2018134705722秒，原uv2126857/python2126860真实退出。TRAIN51653/VAL2605全部encoded，missing_match_input0；原点2971708/148462、RQtuples1075831/53928；28JSONL分片26/2尾453/557 SHA另实核，34源码current/producerGit一致。自己的100epoch10%模型，全原点CPU1 FP32 batch1；full_native是视图名。无LLM生成或质量结果。

Ch E3-b native编码独立终态01:14:22.783121—01:19:09.741997+08 passed，286.9617694467306秒并真实退出。完整固定TRAIN51653/VAL2605共54258条canonical ID/原GPS指纹/route/点数/时长/块支持/失败/grammar/码本统计与来源SHA核验；35源码current/producerGit一致。非encoder/RQ/FMM独立数值重放或LLM质量。

原CPU自动worker01:19:36.425735+08开始Ch E3-b given_route语料构建，01:19:58snapshot真实uv2159911/python2159914，父1578424/2159911、startticks1126546297/1126546299、ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；41源码current/producerGit一致。固定TRAIN51653/VAL2605，公开route desc不读旧answer，自己的10%codes→原Qwen tokenizer，1024+尾、失败保留。当前running，无完成receipt或独立任务终态；无1.7B权重/forward/optimizer。

原CPU recovery活31launch30成功receipt，六个tokenizer均100epoch2600updates完成退出；原tokenizercontroller6launch正常退出，原downstream失败退出1/0，14/70/89pin一致。无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

新逐micro诊断仅登记，尚未执行：`configs/stage2_pilot10_sft_microtrace_review_20261115.json`已审阅提交 `a46677ac5a13738224035aee4218a99b4fe2e3c3`，配置SHA `2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077`；唯一新ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`，输出 `artifacts/diagnostics/<ID>`。绑定当前52源码、原失败run/state/停止审计/原controller冻结文件及已完成旧诊断run/exit0receipt/3comparisonJSON/producerGit；metadata审阅未构建模型、未加载.pt数值、未forward/optimizer/CUDA初始化。登记初稿598bebd继承的旧命令/测试字段已在任何执行前更正，保留Git历史，未产生实验attempt。已有登记不得重建同ID；当前没有output/launch或GPU执行。

review明确允许在现CPUworker退出且receipt已落盘、无其他CPUworker/预留、sharedCPUslot和GPU闲置时显式单次执行；整个诊断公开ROOTcwd/argv并持CPUslot，会短暂延后原CPU后续派发，不能抢占、隐藏、绕锁或自动重试。原backend/dropout/dtype/容差不变，旧完成diagnostic attempt1不再执行，原SFT仍failed/原downstream stopped，rootcause/release_gate=false。GPU0/4/5/6/7空闲不能绕过当前CPU消费或E5兼容限制。

---

### 独立逐 micro 梯度取证组件已实现，尚未生产执行

<date start="2026-11-15" start-time="01:10" time-zone="Asia/Shanghai" /> 新增独立 `diagnose_pilot10_sft_microtrace`、测试和协议3文件，实现Git `fe4ce504c171d36ae1abbcf56a6b64f2c3c6a857`；86项相关CPU测试19.44秒通过、无warnings，CLI帮助通过（首轮31项14.52秒）。原14/70/89队列pin、旧诊断51pin和原stopSHA均未改。

新入口仍fresh seed42、2逻辑/最多3物理更新。保留原backend/dropout/dtype/容差/样本顺序；step1用原core，两个step2路径记录每micro真实canonical ID、padding后input/labels SHA、RNG、loss及全部trainable累计梯度摘要，保存clip前后完整梯度与optimizer前后named参数/槽/scheduler。name→slot由实际参数对象与序列化group建立一一映射，拒绝shape猜测。按观察顺序区分raw gradient、clip与optimizer阶段；hash/搬运/I/O改变时序，最早记录差异不是已证明首个因果算子。

测试是真实tiny-Qwen2层40词表、3合成token行CPU FP32/BF16，原core与插桩两步state/RNG/metrics exact，自有step1恢复第三步及文件消费；分别注入gradient/clip/optimizer差异、NaN/部分失败、SHA/顺序/新review/旧凭据。生产人口与真实1.7B/CUDA整链未执行；旧完成凭据测试为临时Git/文件且exit stub。没有新reviewed ID、新GPU执行、queue或运行卡；旧诊断attempt1已完成且不重跑，旧工程仍失败、原downstream停止退出1/0，rootcause/release_gate=false。

01:10实查六个tokenizer均已训练完成/退出。原CPU recovery活29launch28成功receipt，唯一worker仍Ch E3-b full_native编码（自己的固定10%TRAIN51653/VAL2605），真实uv2126857/python2126860 ROOTcwd/父/startticks/空CUDA/CPU1和34源码current/producerGit已复核。GPU0/4/5/6/7空闲但sharedCPUslot由编码持有。下一步须独立新ID明确review并提交、允许CPU/GPU交接后才执行新取证；不绕过原CPU链或E5兼容限制。无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。


---

### 六个10% tokenizer训练全部完成，CPU链继续

<date start="2026-11-15" start-time="00:44" time-zone="Asia/Shanghai" /> 实查两城E3-b各100epoch/2600updates完成，8个历史uv/python/loader PID全部退出；100epoch逐行完整TRAIN51653/51377覆盖与epoch100 checkpoint SHA通过（SHAonly）。Ch末TRAIN loss1.3859474086560881、Po1.2034904620108695仅诊断；GPUh3.864996001381013/3.8207088777531557。两城E3-a/b/c六模型训练完成，不代表阶段二选择或生成质量完成。

Ch E3-a given_route任务终态passed472.783949秒，全54258行原Qwen text/token/ID/边界/统计重建通过。原CPU随后优先接管新完成Ch E3-b：模型终态passed105.129047秒、1075831RQ支持/epoch、615参数613AdamW槽/238文件；00:43已启动自己的native编码，CPU1 FP32 batch1，TRAIN51653/VAL2605全部原点。Ch E3-a预检和Porto E3-a/b终态仍待原队列，不能人工重复。

CPU recovery attempt2活29launch28成功receipt，实际唯一worker是Ch E3-b编码；tokenizercontroller6launch正常退出，原SFTdownstream失败退出1/0；14/70/89源码pin相同。GPU0/4/5/6/7空闲，sharedCPUslot被编码持有，不绕过旧CPU兼容约束启动E5或重跑诊断。原独立GPU诊断已完成replay_difference、根因未定，release_gate=false；两轮SFT/VALraw/LLM/GPS质量仍0、TEST封存。


### 两城E3-b 10%模型完成补记

Chengdu E3-b固定10% tokenizer完成100epoch/2600updates，原uv/python/两个loader均已真实退出；100行epoch日志逐行核每epoch完整51653trip。elapsed13944.259140312672秒、GPU13913.985604971647秒/3.864996001381013GPUh。末TRAIN loss1.3859474086560881、reconstruction1.3762306953364931、RQ0.009716713850715162仅训练诊断，不是VAL/重构质量结论；同epoch非实际token/compute公平。16源码current/producerGit一致。finalmodel SHA ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0；epoch100 training.pt SHA 05b5e8a20a025f44db17afbfc62f6cd12ce668c243b8f645ca7e639b1000c476 passed（本次SHAonly无tensorreload/resume）。run没有finished_utc，完成和退出在00:44实查确认，不把观测时刻当精确训练结束时刻。

ID `stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1`；run SHA `cbf80185b772ac6ee95c491f8b01aae87accafe07a6939aaf0ed5d86fc41fbbb`；epochs.jsonl SHA `b0c33ddbd7ed263194c1a0e3d35b363c964199cb11e700dea07f3e349f8420c9`。单seed42独立初始化，TRAIN51653/VAL2605同城固定population、先整trip抽样再native全原点，TEST封存。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' c h e n g d u ' ' - - v a r i a n t ' ' E 3 - b ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ c h e n g d u _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 4 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / c h e n g d u / s t a g e 2 _ c h e n g d u _ e 3 b _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




自己的100epoch模型终态由原CPU队列接管：Ch已passed，Po仍待原队列；无人工重复派发/自动重试，旧SFT工程和原downstream仍failed/stopped，release_gate=false。

### 两城E3-b 10%模型完成补记

Porto E3-b固定10% tokenizer完成100epoch/2600updates，原uv/python/两个loader均已真实退出；100行epoch日志逐行核每epoch完整51377trip。elapsed13781.181130867451秒、GPU13754.551959911361秒/3.8207088777531557GPUh。末TRAIN loss1.2034904620108695、reconstruction1.1202738082538142、RQ0.08321665540885372仅训练诊断，不是VAL/重构质量结论；同epoch非实际token/compute公平。16源码current/producerGit一致。finalmodel SHA 647e0c9fb6e8f16af729966713ca49a01cd0ea653d282e881beb4f7a460292df；epoch100 training.pt SHA 5b537f15a46071181c21f178f12fdee6a06af12f0fe565fd13d44e8418c7373d passed（本次SHAonly无tensorreload/resume）。run没有finished_utc，完成和退出在00:44实查确认，不把观测时刻当精确训练结束时刻。

ID `stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1`；run SHA `6102c5f1c627fb1ad1e82800264ec09bb6ba51d461fc1d61357fa2ae569c1b15`；epochs.jsonl SHA `8346d55ffec1dbf82f02ac06347c8bfe2e3549f2092334ef476cc5462d6ffc88`。单seed42独立初始化，TRAIN51377/VAL2422同城固定population、先整trip抽样再native全原点，TEST封存。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' p o r t o ' ' - - v a r i a n t ' ' E 3 - b ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ p o r t o _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 5 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / p o r t o / s t a g e 2 _ p o r t o _ e 3 b _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




自己的100epoch模型终态由原CPU队列接管：Ch已passed，Po仍待原队列；无人工重复派发/自动重试，旧SFT工程和原downstream仍failed/stopped，release_gate=false。

### 任务独立终态完成

Ch E3-a given_route任务终态于00:40:23.664193+08 passed，472.7839491441846秒并真实退出。固定TRAIN51653/VAL2605全54258条原Qwen prompt/answer/text/token/边界/ID/统计重建通过，43源码current/producerGit相同；不是encoder/RQ/FMM数值重放或LLM质量。原CPU随后优先接管新完成的Ch E3-b模型链；Ch E3-a预检仍未派发，不能手动重复。

Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；terminal SHA `eaed96cb5cd14125e7e3212002d5dc674a82e4046dc1d31a0a1b5e78075b74ea`；exit0且真实argv消失receipt SHA `6069fed94c98db4ccf5023b1c63ede44473ee5ae233ac30f00d34350c1a7cc91`。输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json`。此前12项方法/命令不变，原SFT暂停状态不变。

### 10% tokenizer CPU终态完成

原CPU自动于00:40:38.856500—00:42:23.985127+08完成模型终态，passed105.1290469225496秒并真实退出。100checkpoint SHA/metadata/coverage、100epoch2600updates及每epoch1075831有效RQ支持通过；最终model=epoch100、615FP32参数、613AdamW槽/2无槽、step2600/finite及100epoch LR核验，worker核238来源/产物。本次另核4显式checker源码current/producerGit一致，不是声称完整闭包只有4文件。前99checkpoint仅SHA/metadata，CUDA RNG格式不代表GPU恢复/resume，旧native-cache训练时未单独pin局限保留。

ID `stage2_chengdu_e3b_pilot10_tokenizer_terminal_seed42_attempt1`；producer Git `c0713516c4b73beccc6cfe5f16b8e5cb9a32c5b6`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_tokenizer_terminal_seed42_attempt1.json`；run/terminal SHA `509a21bcf74a7ab11df80dc44069e935e8e4083e92d973f6ba5d671bf24a3a99`；receipt SHA `e0f03ade556d4bbbe8333ca37ee4aa6334c4d514cbdda93fb86c4f634d9acc65`。来源finalmodel SHA `ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_tokenizer_terminal_seed42_attempt1.json
```

以下12项是来源模型的完整定义；本工序仅冻结认证/编码，不再实施训练loss或更新。

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




本工序不训练/无optimizer，不执行GPS解码或1.7B forward。编码逐canonical ID保留原route/GPS指纹/点数/时间及tuple；消费阶段将独立重核语法/统计/来源SHA但不重跑encoder/RQ。种子42、单CPU、空CUDA、sharedCPUslot，由原队列receipt自动接续。

### 10% full_native编码启动

原CPU自动00:43:00.062564+08启动编码，00:44实查uv2126857/python2126860、父1578424/2126857、startticks1126326662/1126326664，ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS均1；34源码current/producerGit一致。自己的100epoch10%E3-b+passedCPU终态，固定TRAIN51653/VAL2605，native全部原点、CPU1 FP32 batch1全冻结encoder/RQ，2048+尾453/557、失败保留；full_native不是全量。尚无completed/独立消费/receipt。

ID `stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1`；producer Git `c0713516c4b73beccc6cfe5f16b8e5cb9a32c5b6`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1/run.json`；run/terminal SHA `531d8ef69d5dd127e14bcac783ed260f9f1c6fe13586d5305ebb7cf3f34ee3f4`（running快照）；receipt SHA `尚无`。来源finalmodel SHA `ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1
```

以下12项是来源模型的完整定义；本工序仅冻结认证/编码，不再实施训练loss或更新。

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




本工序不训练/无optimizer，不执行GPS解码或1.7B forward。编码逐canonical ID保留原route/GPS指纹/点数/时间及tuple；消费阶段将独立重核语法/统计/来源SHA但不重跑encoder/RQ。种子42、单CPU、空CUDA、sharedCPUslot，由原队列receipt自动接续。

Notion原方案/执行页/E3a/E3b组、两城E3b完成卡与ChE3a任务终态卡及2新实际CPU工序卡已同步；分页18组69运行=87唯一ID，has_more=false，62完成5失败1政策取消1运行；工程标签66/pilot10运行46。无源码修改、手动实验派发、新queue或SFT释放。


---

### Chengdu E3-a 10% 编码与任务交接

<date start="2026-11-15" start-time="00:33" time-zone="Asia/Shanghai" /> 实查：自己的native编码完成1089.575836秒、独立消费passed248.120305秒；TRAIN51653/VAL2605全部保留，28分片SHA通过，RQtuples393926/19671。given_route语料也完成385.135986秒、54parquet片SHA通过，TRAIN/VAL target均值65.011132/64.409981，max204；只是token账目，不是公平预算或LLM质量。

原CPU队列自动接续任务独立终态，真实uv2116034/python2116037，ROOTcwd/父/startticks/实际--output/CPU1空CUDA已核，当前27launch26成功receipt。100epoch模型、编码、消费和任务全部来自同城固定10%自己的E3-a；没有人工重复派发、重试或源码修改。

00:33:00+08完整snapshot：Ch E3-b96epoch2515updates、Po E3-b97epoch2535updates，最新checkpointSHA通过（只SHA、未tensorreload）。CPU恢复队列仍活；tokenizercontroller6launch正常退出，SFT下游失败退出1launch0receipt；14/70/89 pin一致。GPU0/6/7空闲，CPUslot被任务终态持有。已完成独立GPU诊断仍replay_difference，release_gate=false，不能重跑或放行两轮SFT/VAL。TEST封存；无LLM/GPS质量结论。


### 10% full_native编码完成

编码于00:20:16.395346+08完成，1089.5758363679051秒并真实退出；TRAIN51653/VAL2605全encoded、missing_match_input=0；原点2971708/148462，RQ tuples393926/19671。26/2共28 JSONL分片、尾453/557，28片SHA另实核。来源自己的100epoch10%E3-a、全冻结CPU1 FP32 batch1重新encoder forward；full_native仅视图名不是全量。34源码current/producer Git一致；exit0且真实argv消失receipt通过。

ID `stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1`；Git `fe18c4ecb512d667e9cd56889049f3b218494d82`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1/run.json`。run/terminal SHA `a4aa19f0a4ba9eae97ac6ffbd4e036a3f57d5674407ce1808a8defadd2679e61`，exit0 receipt SHA `68408cbffda1662fe218aa79beeca3e462d8ea03b388ad0474330978fbc9e962`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


### 10% full_native编码独立消费

编码独立消费00:20:49.160062—00:24:57.277619+08，passed248.12030528485775秒，实际producer/consumer均退出。核验全54258条canonical IDs、原GPS指纹、点数/route/support/时间、grammar、码本统计和来源SHA；35源码current/producer Git一致。非独立encoder/RQ/FMM数值重放，不是生成质量。

ID `stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1`；Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1.json`。run/terminal SHA `ec730ec442721392ab849b5ec160a519a5b2c0f4f2b1b91b6867d5fedf90141a`，exit0 receipt SHA `3a379a9f8f86731d673cde31caa9b58dabc9ac9b6cb0a9fabec72028f29426be`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


### 10% given_route任务语料

任务语料由原CPU自动00:25:29.937349—00:31:55.072874+08执行，completed385.1359858289361秒且退出。TRAIN51653/VAL2605、51/3共54 parquet片，尾453/557，全部54片SHA另实核，41源码current/producer Git一致。TRAINtarget mean65.01113197684549/max204、contextmax707；VALtarget mean64.40998080614203/max204、contextmax624，无截断。只有tokenizer文本处理，无1.7B forward/optimizer，actual_budget_matched=false。

ID `stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1`；Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1/run.json`。run/terminal SHA `5c61a599a7eba9b0087fdbd4dc0c419c6abc2fd1a41afed58573d9a3fed1a9eb`，exit0 receipt SHA `7e226e78795e268e41ef767029ccfb11a510b96866f7686ec6f836417d55e587`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


### 10% given_route任务独立终态

原CPU自动于00:32:30.880648+08开始任务独立终态，00:33snapshot仍running，尚无passed/receipt。uv2116034/python2116037，父1578424/2116034、startticks1126263723/1126263725，ROOTcwd/真实--output已核验；空CUDA，OMP/MKL/OPENBLAS均1。43源码current/producer Git一致。将逐行重建全54258条text/token/边界/ID/统计；不能提前放行SFT。

ID `stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1`；Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json`。run/terminal SHA `f19f651a6bb5ce334b7bac74603fbb8f0f6c0609b836e3858687438d1a98f38e`（running快照），exit0 receipt SHA `尚无`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


Notion原方案/执行页/E3-a及4真实工序状态已同步；分页18组67运行=85唯一ID，has_more=false，58完成5失败1政策取消3运行；工程标签62，pilot10运行44。仅新增3条实际工序卡。无源码修改、手动派发/重试/新队列或SFT释放。


---

### 2026-11-15 00:16 只读重放差异分解

本次只读已完成独立诊断的4个JSON和当前源码；未加载任何.pt张量、未构建模型/optimizer，0 forward、0 optimizer更新、无新attempt/队列。原唯一诊断已结束，不重试；原工程仍失败，SFT/VAL gate=false。诊断ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`，producer Git `78497c2a613b0248266aaaf383d455500f74c0d8`；本次报告基于Git `797e330f96c0592006d88830a11b0f2ae4f82abc`。

| 张量类别 | 总数 | 连续/重放非逐值相等 | 超原容差张量/元素 | 与第二步前SHA比较 |
|---|---|---|---|---|
| LoRA A | 196 | 0 | 0 / 0 | 连续和重放两条路径的全部196张量都保持不变 |
| LoRA B | 196 | 196 | 22 / 27 | 两条路径全部196张量都发生更新 |
| 新增token参数 | 1 | 1 | 1 / 9331 | 两条路径都发生更新 |

合计仍为23张量/9358元素超原rtol2e-4、atol2e-6，未改变阈值。optimizer的197个exp_avg和197个exp_avg_sq非exact；唯一超同容差的optimizer叶是 `/optimizer/state/0/exp_avg`，shape[40024,2048]FP32，44个元素、maxabs1.3325363397598267e-5、maxratio3.164488574280436。其shape与新增token参数相同；现有JSON未保存parameter-name到optimizer slot的独立映射，不能只凭shape把slot0身份当已认证结论。

`train_update`在 `optimizer.step()`之前计算并记录clip_grad_norm_返回值。连续第二步57.61838912963867、重放57.61996841430664；所以观测分歧已经到达optimizer.step之前的norm结果。它仍不能区分原始累计梯度不同、norm归约不同或更早forward/backward差异，不能把原因定为AdamW加载或某个CUDA算子。已有loss标量一致不证明逐样本logits或梯度一致。196个A未改变同样不是完整梯度回放证明；当前PEFT源码默认LoRA B零初始化、原首步lr=0与此模式相容，这只是代码解释，不是对生产初值张量重新核验。

源码检查：`src/htp_reproduction/stage2_sft_core.py` 当前SHA与producer Git及诊断pin一致。每update先model.train与zero_grad(set_to_none=True)，同64行按micro2固定顺序，完整update监督token作归一化；逐micro BF16 autocast和loss.backward后clip1，再AdamW.step/scheduler.step/zero_grad。restore装载adapter/optimizer/scheduler后还原Python/NumPy/CPU/CUDA RNG；已保存的立即恢复4930数值叶exact与更新后RNG/frozen/buffer/mode/layout相等维持原结论。

当前安装PEFT0.17.1、Transformers4.57.6、Torch包metadata2.7.1（诊断实际torch2.7.1+cu126）。PEFT trainable-token路径把FP32 trainable rows `.to(W)` 转为base权重dtype再index_copy组装W，输入用F.embedding、tied head用F.linear；LoRA标准路径为B(A(dropout(x)))。这里只读取源码并记录SHA，没有比较实际BF16有效权重、逐micro激活/梯度、checkpoint反向重算或kernel选择，不能据index_copy/embedding/SDPA名称定根因。uv.lock已pin，当前安装文件SHA不补证诊断时包文件历史不变。

下一步诊断设计尚未实施/登记：新增独立模块和明确新ID前，保留本次原run与停止证据。维持原backend/dropout/dtype/容差和样本次序，采集第二步每micro的输入/labels与RNG、loss及关键梯度hash/finite/范数，在clip前保存对齐的累计梯度和参数名→optimizer slot映射，再分离clip输出与optimizer更新。这样才能判断首个差异出现在forward/backward、梯度累计/clip还是optimizer；若进一步改变backend或确定性设置，作为另一个显式变量记录，不能替代原协议结果。采样/拷贝本身改变时序必须保留局限。任何实际新GPU运行仍须先提交、测试、明确审阅新attempt和空闲GPU/CPU交接；本次没有创建或执行新attempt，也不释放两轮SFT/VAL。

00:14:13.220487+08完整snapshot：Ch E3-b88epoch/2288更新，Po E3-b89epoch/2314更新，最新checkpoint SHA通过（仅SHA，无tensor reload/resume）；原CPU恢复队列活24launch23receipt，Ch E3-a编码持续运行。00:16:18另实核uv2089184/python2089188 ROOTcwd、父1578424/2089184、startticks1126081351/1126081353和真实--output；不得把它的--tokenizer来源引用当a训练存活。tokenizer controller6launch正常退出、downstream已停并退出1/0，14/70/89pin未变，GPU0/6/7空闲但不绕过CPU兼容约束启动E5。TEST封存，无两轮SFT/VALraw/LLM/GPS质量。E5自身10%SFT/VAL与兼容调度、阶段三四七任务/比例/实际tokencompute公平和数值gate仍待推进。

只读输入SHA：

- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/run.json`：`3546b997e3d654d67831e9ceb0eaaa9261ccb6815587e2294cd355d7cb2a8301`
- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/immediate_restore_comparison.json`：`9f17755be48d53b3a3bc58870e80bd2f81e86bb9724be983f154b4193533505c`
- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/replay_all_state_comparison.json`：`0c4385ab5e0ffc12d2309c2a647b47d53f8f9d729182f9c097a5acf668fdefc6`
- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/replay_adapter_comparison.json`：`0fecc21ea1d9398ee7f71c40da492303f4abaa9f4aa2eaeb1b568ae787b8697e`

共享core SHA `e13e3244bddd7766b83c0b7c1a239e8b0823e236d478c66888ceed6c9e155e02`；uv.lock SHA `7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2`。

当前安装源码（只证明本次读取）：

- `/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/lib/python3.12/site-packages/peft/tuners/lora/layer.py`：`39e2f6908c9f3faf4d2de2b6ecfdf44c96d2cae67b8155ed1b51bc67fb25b734`，行256–272
- `/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/lib/python3.12/site-packages/peft/tuners/trainable_tokens/layer.py`：`c712382e1de4929844258832cbc0d18141f14f2336989603098015834459bc68`，行193–240

复核命令（在远端ROOT；只读JSON，不读取GPS或.pt）：

```sh
uv run --frozen python - <<'CHECK'
import json, pathlib, collections
p=pathlib.Path('artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1')
a=json.loads((p/'replay_adapter_comparison.json').read_text())['leaves']
f=json.loads((p/'replay_all_state_comparison.json').read_text())['leaves']
for name in ['lora_A','lora_B','trainable_tokens_delta']:
    rows=[x for x in a if name in x['path']]
    print(name,len(rows),sum(not x['exact'] for x in rows),sum(not x['within_tolerance'] for x in rows),sum(x['violating_elements'] for x in rows))
print([x for x in f if x['path'].startswith('/optimizer/') and not x['within_tolerance']])
CHECK
```

以上命令供重读，不是已执行新的模型或验证attempt。生产诊断完整命令、配置、样本选择与12项方法保留在 `reports/stage234_pilot10_diagnostic_launch_transition_20261114_2350.json/md`；完成证据在 `reports/stage234_pilot10_diagnostic_completion_transition_20261115_0003.json/md`。本分析无新实验卡。


Notion原方案/执行页/E3-c/独立诊断/原工程失败卡已同步；分页18组64运行=82唯一ID、has_more=false，55完成5失败1政策取消3运行；无新增实验卡。


---

### 2026-11-15 00:03 交接补记

两城E3-a各自固定10%模型均100epoch/2600updates完成并真实退出；Ch终态已passed97.580374秒（393926RQ支持/epoch、615FP32参数/613AdamW槽、238文件），原CPU队列已启动Ch E3-a全原点native编码，TRAIN51653/VAL2605、CPU1 FP32 batch1。Porto E3-a自己的终态仍待原队列接管，不能人工重复。

独立已审阅GPU诊断完成取证，3物理更新均returned；立即restore已检查4930数值叶exact，但重放后23adapter张量/9358元素超原容差、maxabs9.7081e-6；loss通过。根因仍未定，不放宽阈值，不放行两轮SFT/VAL、不宣称resume。原SFT失败与停止队列保持原状态。

00:02:30+08完整snapshot，Ch E3-b83epoch/2158更新、Po E3-b84epoch/2184更新，最新checkpoint SHA通过（仅SHA未tensorreload/resume）。CPU恢复24launch/23receipt存活；tokenizer controller6launch正常退出，downstream失败退出1/0；14/70/89与诊断51源码pin不变。实际仅两训练+Ch E3-a CPU编码，诊断已退出。TEST封存；无两轮SFT/VALraw/LLM/GPS质量、实际token/compute公平未成立。


### 独立GPU诊断完成：保存到重放差异，SFT不放行

<date start="2026-11-15" start-time="00:03" time-zone="Asia/Shanghai" /> 更新。既有已审阅ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1` 单次执行已结束：23:51:18.525103—23:59:25.361920+08，elapsed486.8370444942266秒、GPU312.14965707995秒/0.08670823807776389GPUh；status `diagnostic_completed`、diagnosis `replay_difference`，exit0且真实uv2078508/python2078511及wrapper2078507消失。看板完成只表示诊断取证完成，不表示工程回放通过。原工程失败卡仍失败、downstream仍stopped_requires_review/1launch0receipt并退出；完整两轮SFT/VAL不放行。

producer Git `78497c2a613b0248266aaaf383d455500f74c0d8`；诊断实现 `7dc3322dd0ef274dd7466fe6faac80478181703c`、review commit `45dcdc37802c93fc6ec3f1d48f967c792602d4db`，51源码SHA相等。原review SHA `b1a24cda3498a8170e4beaae06e11b41981b302b8062a866df5d61e0711948c1` 与原stop SHA `b077d8bd170cd795926feb25d0aa77197f872ccc8670b7ec4f751ef017376ca7` 不变；11个证据文件SHA另实核通过。

run `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/run.json` SHA `3546b997e3d654d67831e9ceb0eaaa9261ccb6815587e2294cd355d7cb2a8301`；机械exit0/实际退出receipt SHA `3ff26d7408944379dc7b99153f52a87d430384d1932a363aebb03e8630ec6b60`。原张量/六阶段state仅远端，报告仅小型统计与SHA。

| 检查 | 实际结果 | 能支持的结论 |
|---|---|---|
| 立即restore数值状态 | 4930叶全部exact；raw mode另外记录不一致，train_update本来会model.train() | 已检查数值保存/装载相等；不能据raw mode单独定根因 |
| 三次真实更新 | continuous1/continuous2/restored2均entered并returned | 3物理更新，不是0更新或全两轮SFT |
| Loss | 20.720826983451843 / 20.66938054561615 / 20.66938054561615 | 原loss rtol2e-4/atol2e-4通过，不代表adapter通过 |
| Adapter | 393张量中197非bitwise；23张量/9358元素超原rtol2e-4、atol2e-6 | maxabs9.708106517791748e-6、maxratio4.452307558680435；原阈值未改 |
| 最大差异 | added-token delta [40024,2048]FP32，9331超阈值元素 | expected SHA af144f2a180c1c1d28df214e4e20b870a0a0e65321229cc09d717727b22a00ef；actual 2846911498446604092a3ff88de586c22ced1d935ef1c4cc63a1a1e4582d55fb |
| 后更新完整状态 | optimizer1585叶中394非exact、1超同容差；scheduler/Python/NumPy/CPU/CUDA RNG、冻结参数hash、buffers、mode、trainable布局均exact | 不能把已核状态相等扩展为整个GPU计算确定或原失败根因 |
| 梯度范数 | step2连续57.61838912963867 / restore57.61996841430664 | 捕获真实数值差异，未实施backend/dropout/dtype修改 |

监督token36873/37337/37337，每步64trip、32micro；step1 lr0、step2/replay lr6.172839506172839e-6。两组最长context64+target64，重叠49、唯一79个selectedTRAIN trip。新seed42独立初始化，原失败step1只证据绑定；不从旧失败权重继续训练。原12项方法与具体完整命令保留；六阶段adapter/optimizer/scheduler/RNG和冻结参数/buffer byteSHA落盘。

环境torch2.7.1+cu126/CUDA12.6/cuDNN90501，deterministic_algorithms=false、cudnn_deterministic=false、benchmark=false、matmul TF32=false、cudnn TF32=true、SDPA flash/math/memory-efficient均true、CUBLAS_WORKSPACE_CONFIG未设、CPU threads2、RTX4090。仅记录，没有改backend或放宽阈值。snapshot/hash/I/O会改变时序；现证据没有确定原失败根因，不宣称随机误差、CUDA确定性原因或resume。release_gate/sft_release_allowed/original_failure_root_cause_established均false。禁止重跑此attempt或恢复旧队列。

资源交接：诊断启动前原CPU22launch22receipt、所有CPU worker已退出，GPU0为1MiB/0%；共享GPU锁/CPUslot及worker CUDA前复查。ROOTcwd/argv公开，诊断持CPUslot短暂推迟E3-a终态，无抢占。结束后原CPU恢复队列自行接管Ch E3-a终态与编码，现24launch23成功receipt；未新增queue或改pin源码。


### 模型CPU终态完成

Chengdu E3-a模型终态于23:59:44.921319—次日00:01:22.501276+08 passed，97.58037382736802秒，worker已退出。独立CPU认证100epoch/2600updates、每epoch51653trip及393926有效RQ支持；100checkpoint SHA/metadata/覆盖、final model=epoch100，615个FP32参数张量、613AdamW槽/2无槽、槽step2600/finite与100epoch LR通过。worker核238来源/产物；本次另核4个显式checker源码current/producerGit一致（不是声称只有4个完整依赖）。前99checkpoint仅SHA/metadata、CUDA RNG只格式，无GPU恢复/resume；原训练未单独pin native-cache manifest，当前cache SHA不能补证历史不变。

ID `stage2_chengdu_e3a_pilot10_tokenizer_terminal_seed42_attempt1`；producer Git `78497c2a613b0248266aaaf383d455500f74c0d8`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_tokenizer_terminal_seed42_attempt1.json`。record SHA `7e20cbb01d417d51b2b476e7dd0b71618682ec21cb90283aa7ef1815b0c43706`；receipt SHA `6e3c260a49ef99cdb68db3c8688ad29907363e2cdc35373a69c85ae036ee80f9`。来源模型 `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_tokenizer_terminal_seed42_attempt1.json
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |


### 真实10%编码启动

原CPU recovery attempt2在上一终态exit0/真实producer退出后自动接管编码，worker于2026-11-15 00:02:06.820015+08启动；实际uv2089184/python2089188，父1578424/2089184，startticks1126081351/1126081353，ROOTcwd与真实--output已核；实际environ CUDA_VISIBLE_DEVICES为空、OMP/MKL/OPENBLAS=1。34源码current/producerGit一致。只固定Chengdu TRAIN51653/VAL2605，自己的100epoch10%E3-a+passed终态，CPU1 FP32 batch1重新encoder forward；不复用旧全量codes。2048+尾453/557，原点全部保留、失败保留；尚无整人口completed/消费/receipt。后续仍由原CPU队列独占接管，禁止手动重复或重试。

ID `stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1`；producer Git `fe18c4ecb512d667e9cd56889049f3b218494d82`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1/run.json`。record SHA `0d58e436cc05381599d7f9258f047e7ab9a4bcae1e33911a3baf5e74d9b37650`（running快照，非最终SHA）；receipt SHA `尚无`。来源模型 `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |


Notion分页18组64运行=82唯一ID，has_more=false；55完成5失败1政策取消3运行。仅新增Ch E3-a终态与编码两条实际记录；诊断完成但重放差异和SFT gate=false保留。仅工程验证标签59条，pilot10运行41条；组件不新增卡。无源码修改、新自动队列或SFT释放。


---

## Porto预检完成、E3-a交接与独立回放诊断

实查时间 `2026-11-14T15:57:52.907915+00:00`。Porto destination任务终态passed574.708944秒，完整53799行text/token/边界/ID/统计重建；CPU预检completed173.898137秒，102 reader边界、两轮51377完整ID排列，每轮803组尾49通过。每轮监督102754/context13103918，两轮监督205508；1606更新仅未来预算，没有1.7B forward/optimizer。原CPU恢复队列22launch/22成功receipt。

已按commit45dcdc登记的唯一新ID单次启动 `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`，生产Git `78497c2a613b0248266aaaf383d455500f74c0d8`，worker于23:51:18.525103+08开始。真实uv2078508/python2078511/ROOTcwd/--gpu0/--output及running run已核。GPU0启动前1MiB/0%、CPU槽空闲、无原CPU worker；共享锁和worker CUDA前再核由现已提交模块执行。当前仍running，未终态；完整更新/差异证据留远端，SFT始终不放行。原engineering/downstream保持failed/stopped退出1launch0receipt，不能当自动retry或resume。

诊断持CPU槽期间，原CPU控制器仍存活并等待；自己完成模型的终态由原CPU队列在诊断退出后接管，不手动重复派发。14/70/89pin及51诊断源码不变。两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。继续既有训练/CPU链，等待真实差异后再审阅独立修复；E5 SFT/VAL兼容调度、其余阶段三四及实际tokencompute公平和数值gate仍待推进。

chengdu E3-a已completed100epoch2600updates并真实退出，最终model SHA `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`；CPU终态尚未执行。

porto E3-a已completed100epoch2600updates并真实退出，最终model SHA `d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334`；CPU终态尚未执行。

| 方法组成 | 来源/Baseline | 本次方法 | 差异/局限 |
|---|---|---|---|
| 1. 样本单元 | 固定seed42整trip10% Porto人口 | TRAIN51377/VAL2422全canonical ID；原用户隔离；TRAIN307/VAL17失败prefix保留 | 同人口、不缩分母、TEST封存 |
| 2. 视图/对齐 | 同一prefix80任务链 | 先选trip再取[0:floor(4N/5)]，独立匹配/open tail重新编码已完成；任务终态逐行重建；预检两轮canonical后seed42+epoch排列 | 不使用未来GPS/endpoint坐标；不重新构造视图 |
| 3. 输入单位 | 原token IDs/answer边界 | 原Qwen tokenizer及所有text/token/长度/ID/来源；没有新GPS物理输入 | 父文件物理读取后按ID选中，非仅10%磁盘字节 |
| 4. Encoder/downsampling | own100epoch10% E3-c；hidden64/ch[1,2,2,4]、3次ceil/2、2ResBlocks/级、2头2层因果块attention | 本次不重跑encoder；只认证模型与来源 | 架构不变，非encoder数值重放 |
| 5. token支持 | 每非空road occurrence四级RQ，空road显式empty；dur固定17边界秒分箱 | destination由已认证prefix构造prompt，再读独立road标签，target road+EOS两token | 原失败prefix保留，不借助端点修复 |
| 6. Quantizer/codebooks | 四级32/64/128/256×64，beta.25/EMA.99 | 仅来源认证，无RQ更新/重放 | 不使用旧全量权重或codes冒充10% |
| 7. Decoder/GPS | 原任务语法 | 未执行decoder/GPS生成、LLM forward或optimizer | 无oracle/LLM/目的地质量结果 |
| 8. 初始化/冻结 | ownfreshseed42 100epoch10%模型passedCPU终态；原Qwen tokenizer | 不新训练1.7B；词表151669+11058=162727，验证原子邻接/完整answer EOS | 未来SFT须freshseed42，禁止工程warmstart |
| 9. reconstruction/VQ loss | 原模型训练诊断另存 | 本次不计算重建/VQ loss | 不适用 |
| 10. 新loss/权重 | 原完整assistant prefix masked | answer+EOS两token；未来CE为整个逻辑update实际监督token mean，本次只边界/账目 | 未实测CE/梯度，无新loss |
| 11. 数据/超参数 | CPU1空CUDA共享CPU槽 | 全53799任务终态；预检102 reader边界、两轮51377 ID，每轮803组尾49；监督102754/轮、205508两轮、context13103918/轮 | 未来micro2/有效64、1606步；lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup-linear、LoRA16/32/.05、BF16baseFP32trainable/nonreentrant；本次无训练更新 |
| 12. 评价/局限 | 来源Git/SHA/实际producer退出 | 全text/token/边界/ID/统计重建passed、预检覆盖与账目通过；exit0 receipt | 非RQ/FMM数值重放、实际tokencompute公平、SFT放行或resume。旧nativecache未历史单独pin、前99checkpoint仅SHA/metadata及CUDA RNG格式局限继承 |

### Porto destination任务终态完成

ID `stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1`；status `passed`；Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:36:18.945525+00:00`；finished `2026-11-14T15:45:53.654099+00:00`；elapsed `574.7089442238212秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json`；record SHA `bc446ec14a79c82f380648cf5d75f0dba936db8c8034486606f6f3ac15ef9993`（running仅快照）；源码43项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `c00eda667a031bf6a85cdc5026623b43af4f48698bc4865251bf0f6774a9aa1a`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

### Porto destination SFT CPU预检完成

ID `stage2_porto_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `78497c2a613b0248266aaaf383d455500f74c0d8`；started `2026-11-14T15:46:17.957043+00:00`；finished `2026-11-14T15:49:11.851952+00:00`；elapsed `173.898137178272秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1/run.json`；record SHA `d23426f1090f2ecdc2d2328c52b6a47eb85d932f7d1f377efdc394648ce8682b`（running仅快照）；源码48项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `0d960d1c9941ed0ac9ed3e9ad48a1aedf46d2cf988b2c212d8f97936098a8027`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1
```

### Chengdu E3-c 独立回放诊断单次启动

ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`；status `running`；Git `78497c2a613b0248266aaaf383d455500f74c0d8`；started `2026-11-14T15:51:18.525103+00:00`；finished `run未提供完成时间或仍运行，见elapsed与实查`；elapsed `尚未终态秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/run.json`；record SHA `63aa2fcaa1c39600fe4cacf0bd6ff9c67a276ee0b67f93384ba3edc45ddefbf7`（running仅快照）；源码51项current/producer Git一致。实际producer PIDs `[2078508, 2078511]`；receipt SHA `不适用/尚无`。

```sh
uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_replay --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_sft_replay_diagnostic_review_20261114.json --failed-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1
```

GPU0，启动前1MiB/0%，worker持sharedGPU锁与CPU槽；真实uv2078508/python2078511、父2078507/2078508、startticks1126016452/1126016454，ROOTcwd。登记review SHA `b1a24cda3498a8170e4beaae06e11b41981b302b8062a866df5d61e0711948c1`，51源码一致。原失败/停止冻结凭据未改。启动时CPU22/22成功receipt、无活CPU worker；此短诊断会暂缓新完成模型CPU终态，已在review中明确，不抢占。

命令环境CUDA_VISIBLE_DEVICES=0，OMP/MKL/OPENBLAS=2。机械launch/observation/log/exit位于 `artifacts/queues/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`；实际state/checkpoint仅远端。当前状态以run与update entered/returned日志为准，尚无终态或原失败根因结论；release_gate=false。

| 项 | 本诊断的可复现方法 / 与原工程的差异 |
|---|---|
| 1. 样本单位与分母 | 固定 seed42 城市 10% 整 trip 人口。重新认证原 failed run 绑定的 own100epoch tokenizer、人口、编码、任务和 passed task terminal；只从 selected TRAIN 选择 64 个最长 context 与 64 个最长 target，canonical index 稳定打破并列，分组 index/ID SHA 必须与旧工程一致。Ch 原工程两组重叠49、唯一79，非全人口训练。 |
| 2. 视图与对齐 | 消费原 given_route native 或 destination prefix 任务链，来自先抽 trip 后构建视图；没有新 GPS 重采样或增删点。两连续 update 与恢复后第二 update 使用完全相同 token 行和顺序。 |
| 3. 输入与单位 | 已认证 Qwen token IDs、attention mask、answer+EOS labels；GPS物理特征不再次计算。selected TRAIN token 分母保持原任务；不读取 TEST，不做 VAL 生成。 |
| 4. Encoder/downsampling | RQ encoder 不参与诊断训练，自己的100epoch10%模型仅作为任务来源认证；继承原 E3 variant，不引入新编码架构。 |
| 5. Token support | 原共享 vocabulary，road/stride/n/dur/RQ tokens 及原 EOS/边界；不截断。沿原长序列两组，非新数据缩减策略。 |
| 6. Quantizer/codebooks | 不更新 RQ codebook；已有 own10% 编码真实来源链仍必需。非 encoder/RQ/FMM 数值重放。 |
| 7. Decoder/GPS | Qwen3-1.7B 仅监督训练与工程 eval；无生成 GPS、端点评分或轨迹修复。 |
| 8. 初始化与冻结 | 每次 build_model 采用原 fresh seed42 BF16 base、FP32 LoRA/added token 参数；r16/alpha32/dropout.05，原 q/k/v/o/gate/up/down targets、原 nonreentrant checkpoint。重建后只恢复本诊断自己的 step1，不把旧失败权重 warm-start 为生产训练。 |
| 9. Loss | 原 answer+EOS 的整个逻辑 update 实际监督 token mean；micro2/有效64、clip1。两例 dense/answer-only eval 延续原方法。诊断不改 dropout/backend/dtype/损失或随机数策略。 |
| 10. 优化与预算 | 原 AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8，5%warmup线性scheduler，保留 Ch1616/Po1606 的原预算参数，但只2逻辑/最多3物理 update。不是两轮10%训练，也不是公平预算实验。 |
| 11. 数值评价 | 每个 adapter 记录 dtype/shape/SHA、exact、finite、max abs、原 asymmetric atol2e-6+rtol2e-4×abs(expected) 超阈值元素数及最大比率；loss沿原rtol/atol均2e-4。立即restore用数值状态exact比较；原始module training flags另存，因为原 train_update 自己调用 model.train()。 |
| 12. 同时变化与局限 | 唯一执行改变是添加CPU snapshot/hash/磁盘写入与比较，可能改变wall-time与kernel时序；不声称与旧失败逐位相同。冻结参数/全部buffer只有逐张量byteSHA，adapter/optimizer/scheduler/Python/NumPy/CPU/CUDA RNG完整状态留远端。诊断发现或未发现失配均不能证明原根因或放行SFT/resume。 |


### chengdu E3-a 100epoch真实完成

ID `stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1`；status `completed`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；started `2026-11-14T12:49:02.418695+00:00`；finished `run未提供完成时间或仍运行，见elapsed与实查`；elapsed `11317.325908841565秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1/run.json`；record SHA `60aee4c8a04ffb5470ad845d241d56e4edd366b79a5117f58181a2962a91c30e`（running仅快照）；源码16项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `不适用/尚无`。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' c h e n g d u ' ' - - v a r i a n t ' ' E 3 - a ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ c h e n g d u _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 7 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / c h e n g d u / s t a g e 2 _ c h e n g d u _ e 3 a _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

100epoch/2600updates，每epoch完整51653 TRAIN、freshseed42。elapsed 11317.325908841565秒，GPU秒11283.27154356055，GPU小时3.134242095433486。末TRAIN loss/recon/RQ=1.475150771618176/1.179188302997772/0.2959624672222325，仅训练诊断。final model SHA `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`，最终checkpointSHA `1877fab27d5a70b1ffd55c3eb2abc3c7f5492045e6c920f625d21a9fb5a76943`。真实worker/loader均退出；自己的CPU模型终态尚未执行，等待诊断释放CPU槽，非生成质量、数值训练重放或resume。

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |



### porto E3-a 100epoch真实完成

ID `stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1`；status `completed`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；started `2026-11-14T12:55:35.680644+00:00`；finished `run未提供完成时间或仍运行，见elapsed与实查`；elapsed `10688.427999725565秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1/run.json`；record SHA `b47f97cb898ed2e7127d933e9b5f4122d2b90b91d635917eaa093da5d8e4c2c0`（running仅快照）；源码16项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `不适用/尚无`。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' p o r t o ' ' - - v a r i a n t ' ' E 3 - a ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ p o r t o _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 6 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / p o r t o / s t a g e 2 _ p o r t o _ e 3 a _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

100epoch/2600updates，每epoch完整51377 TRAIN、freshseed42。elapsed 10688.427999725565秒，GPU秒10662.226219370961，GPU小时2.9617295053808226。末TRAIN loss/recon/RQ=1.1240463364296234/0.9950287801996274/0.12901755498059608，仅训练诊断。final model SHA `d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334`，最终checkpointSHA `637abf3c0c639b03a6c5bc82409a516c9a5fc1b4d5594c982898f8c1f4cb5883`。真实worker/loader均退出；自己的CPU模型终态尚未执行，等待诊断释放CPU槽，非生成质量、数值训练重放或resume。

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




诊断进展截至 2026-11-14T15:57:52.907915+00:00：GPU执行始于 2026-11-14T15:54:13.212229+00:00；continuous_step1与continuous_step2均returned，loss20.720826983451843/20.66938054561615、监督36873/37337。已保存initial/before_continuous_step2/after_continuous_step2三个状态及SHA；正在重建/恢复，尚无立即恢复或第三步比较结论。原failed权重未用于warmstart，release_gate仍false。


Notion分页18组62运行=80唯一ID，has_more=false；53完成5失败1政策取消3运行。仅新增Porto预检与真实独立诊断两卡，未新增组件卡；无源码修改、新自动队列或SFT释放。


---

## Porto 10% prefix与destination交接

<date start="2026-11-14" start-time="23:39" time-zone="Asia/Shanghai" /> 实查：Porto prefix80编码completed1664.139694秒、独立消费passed347.457458秒，均已真实退出并取得exit0 receipt。固定TRAIN51377/VAL2422中，TRAIN51070 matched+307 unmatched_disconnected、VAL2405 matched+17 unmatched_disconnected全部保留。前缀点1748456/80547，RQ tuples1066949/48455；28 JSONL分片及来源Git/SHA另实核。

destination语料于23:35:44+08 completed494.583847秒并真实退出；全53799行、54 parquet片及来源SHA通过。所有target为road+EOS两token，TRAIN/VAL prefix均值253.0541682075637/245.89099917423616，context max693/650，无截断。不是1.7B训练或目的地预测质量。

原CPU recovery attempt2已21launch/20成功receipt，自动23:36:18.945525+08启动destination任务独立终态：uv2065711/python2065714，父1578424/2065711，startticks1125926560/1125926562，实际ROOTcwd/--output/空CUDA、OMP/MKL/OPENBLAS1已核。当前running，尚无passed/receipt，不提前放行。tokenizer控制器6launch正常退出；四训练Cha90epoch2345updates、Chb73epoch1905、Poa91epoch2380、Pob73epoch1920，最新checkpoint SHA通过（仅SHA无tensorreload/resume）。CPU控制器仍活，downstream已失败退出1launch0receipt，14/70/89pin相同。

GPU0空闲但共享CPUslot由任务终态占用。已审阅独立诊断ID仍无history/output/launch，51pin与原stopSHA一致；未抢占、未启动、不恢复旧队列。原SFT工程失败根因仍未知，两轮SFT/VALraw/LLM/GPS质量均0、TEST封存。E5自己的10% SFT/VAL与兼容调度、其余阶段三四及实际token/compute公平和数值gate仍待推进。

| 方法组成 | Baseline/来源 | 本次具体方法 | 是否变化 |
|---|---|---|---|
| 1. 样本物理单元 | 同城固定seed42整trip10%人口 | Porto TRAIN51377/VAL2422 canonical ID，保持原TRAIN/VAL用户隔离；TEST封存 | 人口不变，失败不丢弃；只缩trip数，不额外缩原轨迹点数 |
| 2. 视图与覆盖 | own100epoch10%模型、旧独立prefix matching带SHA | 先选trip再取原点[0:floor(4N/5)]前缀，不强制保留原终点；开放尾块重新forward。destination先构造prefix prompt，再加载独立road标签 | prefix是任务定义视图；不使用未来GPS/端点坐标/全TRAIN class support修复 |
| 3. 输入与单位 | 原GPS及时间戳；冻结Porto MBR | FP32按lon[-8.69,-8.55]/lat[41.13,41.19] MBR归一化；encoder接GPS/有效长度/块ID；秒数用于support/duration | 不用全TRAIN拟合统计；父文件物理读取后按固定ID选择，不宣称只读10%磁盘字节 |
| 4. encoder/downsampling | 自己freshseed42训练100epoch/2600步的E3-c | 块内conv、当前及历史块causal attention；hidden64/ch_multi[1,2,2,4]，3次ceil/2，每级2resblocks、2头/2层attention，非空块masked pool；编码CPU1 FP32 batch1 | 架构不变；语料/独立终态不重新执行encoder |
| 5. token时间/空间支持 | 每非空road occurrence一个完整四级RQ tuple，空road显式empty | 原点0 incoming interval为0秒，后续点拥有前一采样区间；dur用expm1(linspace(0,log1p(3600),17))固定分箱；失败prefix保留显式状态 | 支持语义不变，开放尾块重新编码，不借助未来点 |
| 6. quantizer/codebook | RQ维度64、4级、base256整除[8,4,2,1] | 真实码本32/64/128/256，beta.25/decay.99；全冻结并恢复codebook_hit；统计用实际encoded tuple分母 | 不学习RQ，不把旧全量codes当10%模型产物 |
| 7. decoder与GPS | 来源模型decoder未调用 | 编码、消费、任务语料及任务终态均未执行decoder/GPS生成，也未执行1.7B权重forward/optimizer | GPS/端点评分不适用；没有oracle或LLM轨迹质量结果 |
| 8. 初始化/冻结模块 | 自己100epoch10%模型及passedCPU终态 | 模型eval全冻结；任务writer/终态使用原Qwen3-1.7B tokenizer，151669基础+11058新增=162727词表，原子邻接验证 | 无新模型初始化训练；未来SFT必须独立seed42，禁止工程权重warmstart |
| 9. reconstruction/VQ loss | 源模型训练诊断已记录 | 本次无重建/VQ loss，不更新参数 | 不适用；源TRAIN loss不当VAL质量 |
| 10. 新增loss与权重 | 原answer+EOS边界合同 | destination target为独立road token+EOS共2token；完整assistant prefix masked，无截断；本次不计算CE | 仅构建/核验监督目标，无新增loss或优化 |
| 11. 数据与超参数 | 同人口/同源码合同/seed42 | CPU1空CUDA，共享CPU槽；编码2048+尾共26/2片，任务1024+尾51/3片，尾177/374。TRAIN51070matched+307失败，VAL2405matched+17失败全部保留 | 无GPU训练；actual_budget_matched=false，同人口/epoch/cap不是token或compute公平证明 |
| 12. 评估对齐与指标 | 完整canonical人口及各自来源Git/SHA | prefix消费核53799 ID/原GPS指纹/route/点数/时间/块支持/失败/grammar/码本统计；任务终态从原Qwen tokenizer逐行重建prompt/answer/token/边界/ID/统计 | prefix终态passed；任务终态运行中未放行。非独立encoder/RQ/FMM数值重放；前99checkpoint仅SHA/metadata、CUDA RNG格式、旧nativecache历史未单独pin局限继承；无resume/正式结论 |

### prefix80真实编码

ID `stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1`；status `completed`；producer Git `a7edb3f69f7894e8e8239794510811efb4a18013`；started `2026-11-14T14:52:53.512641+00:00`；finished `2026-11-14T15:20:37.651829+00:00`；elapsed `1664.139693569392秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1/run.json`；record SHA `239f8b972e8c832b8fea4fbd35929af91feaa472e41aae4cc9fe38bd31c5a7cb`（running仅快照SHA）；receipt SHA `423544ad864ee4e675dfb03922986c43e6374976b457b95fbcb34c662f2b2f99`。源码34项当前文件/producer Git一致；产物分片28项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1
```

### prefix80编码独立消费

ID `stage2_porto_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1`；status `passed`；producer Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:21:02.423653+00:00`；finished `2026-11-14T15:26:49.878162+00:00`；elapsed `347.4574578013271秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1.json`；record SHA `d2f8e29f01e33b097c6c7c9f866747497f92187ebbb838bc3aa169a23e07d36f`（running仅快照SHA）；receipt SHA `4f0d5a9f275c14d3bc1fd75f1c783e59b69c44c642dabe05365f68391d0d9d39`。源码35项当前文件/producer Git一致；产物分片0项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1.json
```

### destination任务语料

ID `stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1`；status `completed`；producer Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:27:29.913450+00:00`；finished `2026-11-14T15:35:44.496795+00:00`；elapsed `494.58384745568037秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1/run.json`；record SHA `59a79e8b2a7d3b985cff5093add6ce686430636817cd8f93fa5e0238de9bab55`（running仅快照SHA）；receipt SHA `9e4f949a598bf64f754692f0e58f2b0f097facfff412c1a89a24aabeffb9e2ba`。源码41项当前文件/producer Git一致；产物分片54项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1
```

### destination任务独立终态

ID `stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1`；status `running`；producer Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:36:18.945525+00:00`；finished `尚未结束`；elapsed `未完成秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json`；record SHA `e0b83df86f3c30798b4148a2b530a538bcf69f2c6fbf4be634835527c3997492`（running仅快照SHA）；receipt SHA `尚无`。源码43项当前文件/producer Git一致；产物分片0项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

真实uv2065711/python2065714、ROOTcwd/实际--output及环境已核验；尚无终态成功结论。


Notion分页：18组+60运行=78唯一ID，has_more=false；49完成/5失败/1政策取消/5运行。新增三项实际运行卡，没有组件卡。当前仅报告变更，无源码修改、手动实验派发或新队列。


---

## Porto 10%任务终态、预检完成与prefix编码交接

<date start="2026-11-14" start-time="22:55" time-zone="Asia/Shanghai" /> 实查：Porto given_route任务终态passed574.644975秒，完整TRAIN51377/VAL2422共53799行重建；CPU预检completed154.719155秒，两轮完整TRAIN排列、每轮803组尾49、102 reader边界通过。每轮监督12108002/context25936171，两轮监督24216004；1606更新仅未来预算，无1.7B forward/optimizer。

原CPU recovery attempt2已18launch/17成功receipt，自动22:52:53+08启动Porto E3-c pilot10 prefix80编码。真实uv2000075/python2000078，父1578424/2000075，ROOTcwd、CPU1空CUDA，实际--output与running记录一致；尚无完成或独立消费。先选固定trip后取[0:floor(4N/5)]前缀，自己的100epoch10%模型重新编码，开放尾块重算、失败保留；不手工重复派发。

22:54:59+08四训练Cha66epoch1730步/Chb54epoch1410步/Poa66epoch1735步/Pob54epoch1420步，最新checkpoint SHA通过（仅SHA，无tensor重载/resume）。tokenizer控制器6launch正常退出、CPU恢复队列存活、downstream失败退出1launch0receipt；14/70/89pin一致。GPU0空闲，但共享CPUslot被prefix编码持有；已审阅诊断ID仍无output/launch，51源码与原stopSHA一致，继续等待窗口，不抢占、不重启旧队列。无两轮SFT/VALraw/LLM/GPS质量，TEST封存。

| 方法项 | 本次具体方法 | 与源模型训练/旧全量的差异 |
|---|---|---|
| 1. 样本物理单元 | Porto固定seed42整trip10%，TRAIN51377/VAL2422，canonical ID；原TRAIN/VAL用户隔离，TEST封存 | 只缩trip数，不缩原单trip点数；所有组共用人口 |
| 2. 视图与覆盖 | given_route终态/预检消费native任务；prefix编码先选trip再取原点[0:floor(4N/5)]，开放尾块重新forward，不强制保留原终点 | prefix任务定义的前80%视图不是额外抽样；旧独立prefix matching只按SHA复用 |
| 3. 输入与单位 | 原GPS转FP32按Porto MBR lon[-8.69,-8.55]/lat[41.13,41.19]归一化；encoder接GPS/有效长度/块ID；秒数仅用于support。预检使用已认证token ID及answer边界 | 不用全TRAIN拟合统计；读取父文件再按固定ID选择，不声称只读10%磁盘字节 |
| 4. encoder/downsampling | own100epoch10% E3-c：块内conv、当前及历史块causal attention，hidden64/ch_multi[1,2,2,4]，3次ceil/2、每级2resblocks、2头/2层attention；非空块masked pool | prefix真实CPU1 FP32 batch1重新编码；task终态/预检不重跑encoder |
| 5. token支持 | 每非空road occurrence一个四级RQ tuple，空road显式empty；原点0的incoming interval0秒，其他点拥有前一采样区间；dur用expm1(linspace(0,log1p(3600),17))固定分箱 | 失败prefix保留原人口分母，开放尾块重新编码；不从终点/未来点修复 |
| 6. quantizer/codebook | RQ64维、四级32/64/128/256，base256整除[8,4,2,1]，beta.25/decay.99；全冻结并恢复codebook_hit | 不更新RQ，不复用旧全量codes冒充10% |
| 7. decoder/GPS | 三项均未执行decoder/GPS生成；预检未执行Qwen权重forward或optimizer | 不适用生成质量/端点评价；没有oracle或LLM轨迹结果 |
| 8. 初始化/冻结 | 编码用自己freshseed42训练100epoch/2600步且passedCPU终态的冻结模型；task终态重建原Qwen tokenizer；预检只认证base/vocab/来源 | 未来SFT须重新seed42初始化，不能继承工程权重；本次无新LLM初始化训练 |
| 9. reconstruction/VQ loss | 编码/终态/预检不计算重建或VQ训练损失，不更新参数 | 不适用，不能将来源TRAIN loss当新质量 |
| 10. 新loss/权重 | 本次无新loss。未来原SFT合同为answer+EOS CE总和除整个逻辑update实际监督token；prefix标签mask，无截断 | 仅账目和边界验证，不是CE实测/梯度等价证明 |
| 11. 数据/超参数 | CPU1空CUDA/sharedCPUslot；编码2048+尾。预检检查102 reader边界、canonical后seed42+epoch完整排列两轮，各803组尾49；micro2/有效64，未来1606update。原lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性，LoRA16/32/.05，BF16base/FP32adapter/nonreentrant | 预算仅未来值；没有实际1606更新。每轮监督12108002/context25936171，两轮监督24216004；actual_budget_matched=false |
| 12. 评估/局限 | 任务终态全53799行重建text/token/边界/ID/统计/sourceSHA；预检两轮覆盖/reader与账目；prefix尚未完成，无独立消费receipt | 非encoder/RQ/FMM数值重放；nativecache历史未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG格式限制继承。无resume/正式结论/VAL质量，原SFT失败门槛关闭 |

### given_route任务独立终态

ID `stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1`；status `passed`；Git `0f7a8e1503af154093ec610aa67942cb72ad2814`；started `2026-11-14T14:39:24.123036+00:00`；finished `2026-11-14T14:48:58.767623+00:00`；elapsed `574.6449754685163秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；record SHA `d7ef671f0fd6e3af5ff0cb5900d025d8c0361fadf710736ab099e19fbbfc4cf8`（运行中记录是快照SHA）；receipt SHA `10bf17c71a3155a9d6f4716f1b59312461123c1d13fec3296f975c934106a77c`；源码43项对当前文件及producer Git一致。实际producer匹配严格使用module/--output，不把consumer来源路径当producer存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

### given_route SFT CPU预检

ID `stage2_porto_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `a7edb3f69f7894e8e8239794510811efb4a18013`；started `2026-11-14T14:49:57.122730+00:00`；finished `2026-11-14T14:52:31.838637+00:00`；elapsed `154.7191547062248秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json`；record SHA `0db3a3a22f61d051866a8f484fde0b9f91961dde73c1ea059aade3f356cb025c`（运行中记录是快照SHA）；receipt SHA `7c12da295b16f2f7dd2529615b5b62c9a9f1ab48859546cb072f19412d64cff3`；源码48项对当前文件及producer Git一致。实际producer匹配严格使用module/--output，不把consumer来源路径当producer存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

预检两轮监督token24216004，context25936171/轮；sampler两轮完整51377行，不是实际1.7B训练。

### prefix80真实编码

ID `stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1`；status `running`；Git `a7edb3f69f7894e8e8239794510811efb4a18013`；started `2026-11-14T14:52:53.512641+00:00`；finished `尚未结束`；elapsed `未完成秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1/run.json`；record SHA `d0ba55a2f7c53b2c965c9592c45c1c4cd3345425ed56f38c4b313f8f47bec814`（运行中记录是快照SHA）；receipt SHA `尚无`；源码34项对当前文件及producer Git一致。实际producer匹配严格使用module/--output，不把consumer来源路径当producer存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1
```


Notion分页：18组+57运行=75唯一ID，has_more=false；46完成/5失败/1政策取消/5运行。新增两项实际运行卡，不新增组件卡。当前记录仅报告变更，没有源码修改、手动实验派发或新队列。


---

## 2026-11-14 22:40+08追加｜given_route语料已完成，独立终态已接管

此段覆盖上文22:34语料仍running状态。`stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1` 于22:38:51+08 completed，耗时494.778237182647秒，原uv1981158/python1981161已真实退出；生产Git `0f7a8e1503af154093ec610aa67942cb72ad2814`。TRAIN51377/VAL2422完整canonical ID，51/3个parquet片共54片、尾177/374，分片SHA另实核通过，41源码对current及producer Git一致。run SHA `92aa90a4d92d12874f7a2a363e76bc7ffda7d2d6441da47112457e9bc5e2e750`；exit0 receipt SHA `846cb941a10010717205529b878d466392892d97bb94892da66a1d77c57d76e5`。TRAIN target平均235.66969655682504/max698、context max1335；VAL target平均229.88852188274154/max655、context max1205，未截断/未配平实际token预算；无1.7B权重/forward/optimizer。

原CPU恢复attempt2现16launch/15成功receipt，自动22:39:18+08派发 `stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1`，worker22:39:24.123036+08开始，生产Git `0f7a8e1503af154093ec610aa67942cb72ad2814`。真实uv1988734/python1988737、父1578424/1988734、startticks1125585054/1125585057、ROOT cwd/CPU1空CUDA，实际`--output`与该terminal文件一致。将用原Qwen tokenizer独立重建全部53799行prompt/answer/token/边界/ID/长度/统计及来源SHA。当前running，未passed/未receipt，不提前放行。

22:40完整snapshot：Cha59epoch1534更新、Chb48epoch1250、Poa58epoch1525、Pob48epoch1260，四训练进程及最新checkpoint SHA通过（仅SHA）。CPU原队列存活；tokenizer controller正常退出；SFT downstream仍stopped/退出。GPU0空闲、CPUslot被任务终态持有，已登记独立诊断未执行。所有原14/70/89源码pin一致。仍无两轮SFT/VAL raw/LLM/GPS质量，TEST封存。

实际终态命令（cwd/CPU环境同上）：

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

## 2026-11-14 22:34+08｜Porto 10% native编码完成、消费通过与任务交接

`stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1` 已于22:25:21+08 completed，耗时2042.2797443773597秒并真实退出，生产Git `45dcdc37802c93fc6ec3f1d48f967c792602d4db`。TRAIN51377/VAL2422全部encoded，missing_match_input=0；TRAIN/VAL原点2211241/101905、RQ tuples1288862/59306。26/2个JSONL片（共28片，尾177/374）SHA另实核全部通过；34源码对当前文件及producer Git一致。run SHA `1b84397f27163c0b4d3554a2ae8d9b32c7bc21adfadfa3cf962631bc317b55f4`，exit0 receipt SHA `675ac5dc208c8634e04f242f48f027be1c8d291097d53a280d68bf3563c85241`。full_native仍为固定10%整trip视图。

`stage2_porto_e3c_pilot10_full_native_encoding_terminal_seed42_attempt1` 于22:25:54至22:30:21+08 passed，耗时266.5554466750473秒并真实退出，Git `0f7a8e1503af154093ec610aa67942cb72ad2814`。逐行核验全部53799 canonical IDs、原GPS指纹/route/点数/时间/块支持/失败分母/codes语法/码本统计和来源SHA；35源码对current/producer Git一致。terminal SHA `5180d0b94bf1b4f242756354b80aa35094932e7d17f6c1fdd54cb110aad75680`，exit0 receipt SHA `d040cfae4560fbc5d95f69d4200f10ea8bc21dd2e8a7cdc604b99d0b3d1f7239`。这不是encoder/RQ/FMM数值重放或生成质量。

原CPU恢复attempt2已15launch/14成功receipt，22:30:30自动派发 `stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1`，worker22:30:36+08开始，Git `0f7a8e1503af154093ec610aa67942cb72ad2814`；实际uv1981158/python1981161、父1578424/1981158、startticks1125532250/1125532252，ROOT cwd、空CUDA/CPU1已核。固定TRAIN51377/VAL2422，canonical1024+尾；只读取旧公开desc而不读取旧answer，answer使用自己的10%真实编码，原Qwen tokenizer分词，不加载1.7B权重/forward。22:34 snapshot仍running，未完成或独立终态，不提前放行SFT。

四项10% tokenizer继续：Cha55epoch1440更新、Chb45epoch1180、Poa55epoch1435、Pob45epoch1185；最新checkpoint SHA均passed，仅SHA未tensor重载。tokenizer控制器6launch正常退出；CPU recovery存活；SFT downstream继续stopped_requires_review并退出，1launch0receipt。14/70/89源码pin不变，GPU0为1MiB/0%空闲，sharedCPUslot由语料worker占用。已登记独立GPU诊断仍无output/launch，不抢占CPU任务、不自动retry。两轮SFT/VAL raw/LLM/GPS质量仍0，TEST封存。

**方法记录更正**：21:55 Porto交接报告中RQ码本大小写错。权威`third_party/htp/model/rq_quant.py:70`按256整除[8,4,2,1]得到**32/64/128/256**，实际编码统计一致；先前2048/1024/512/256是文档乘除误读。更正远端历史小报告与相关Notion方法表，保留此说明；未改训练/编码源码、配置、产物或任何实际分母。

| 方法项 | 本次 Porto E3-c 固定10%编码、消费和given_route语料 | 与旧全量/训练的差异 |
|---|---|---|
| 1. 样本单位 | seed42固定整trip，TRAIN51377/VAL2422，canonical ID完整覆盖；原用户隔离，路网可共享；TEST封存 | 仅trip数10%，不缩单trip点数 |
| 2. 视图/对齐 | 先选trip再native全部原点，独立历史匹配按SHA复用；每road occurrence为一个块，空road保留 | full_native是视图名，不是全量；无重新抽样 |
| 3. 输入/单位 | GPS先FP32再按Porto MBR lon[-8.69,-8.55]、lat[41.13,41.19]归一化；encoder只接GPS、有效长度、块ID。原秒数仅用于support；given_route只读取旧公开desc的route/name/length/start/time/cadence，不读取旧answer | 不拟合新统计；物理读取父TRAIN/VAL文件后按ID选择，不声称只读10%磁盘字节 |
| 4. 编码器/downsampling | 自己100epoch模型：块内conv、当前及历史块causal attention，hidden64/ch_multi[1,2,2,4]、3次ceil/2、每级2resblocks、2头/2层attention；每非空块masked pool一向量。编码CPU1 FP32 batch1，autocast关 | 架构不改；消费/任务工序不重新执行encoder |
| 5. Token support | 非空road occurrence一个完整四级RQ tuple，空road显式empty；第0点incoming interval0秒，其他点拥有[t前,t当前]，块时长求和，以expm1(linspace(0,log1p(3600),17))固定分箱为dur_0..15；失败保留 | 不从参考轨迹补点/补时；native全部原点 |
| 6. Quantizer | RQ64维，4级码本32/64/128/256；base_n_embed256整除rq_multi[8,4,2,1]，beta.25/decay.99；编码后恢复codebook_hit，无参数更新 | 更正21:55报告误写2048/1024/512/256；实现和本次模型从未改变 |
| 7. Decoder/GPS语义 | 本次三工序均不执行decoder，不生成GPS，不用真实长度重建宣称LLM质量 | 不适用 |
| 8. 初始化/冻结 | 源模型为自己seed42独立10%训练100epoch/2600update并passed CPU终态；编码全冻结；消费/任务仅认证来源。任务仅加载原Qwen3-1.7B tokenizer、共享新增词表 | 不复用旧全量权重/codes/answer，不加载1.7B权重或forward |
| 9. Loss/边界 | 无reconstruction/VQ/CE损失计算、无optimizer；given_route answer取自己的native input_text，prefix全部mask，仅answer+im_end EOS为未来监督 | loss数值/权重不适用；prefix+answer分词边界精确核验、无截断 |
| 10. 工序参数 | seed42人口/模型；CPU1空CUDA，编码2048行JSONL+尾，任务1024行parquet+尾；canonical顺序，sharedCPUslot，独占新输出 | 不缩epoch/架构；本次无训练预算，actual_budget_matched=false |
| 11. 核验/评价 | 编码消费重读选中原GPS/ID/指纹/route/点数/秒数/块support/失败状态，检查codes文本语法、逐码本统计、Git/SHA；given_route公共route须与编码一致，最后请求统一为Generate the trajectory tokens for this trip using the trained representation. | 不独立重跑encoder/RQ/FMM；任务仍需自己的逐行原Qwen重新分词终态和CPU预检 |
| 12. 局限/结论 | 53799条完整选中人口；质量/正式结论0。历史native-cache未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG仅格式局限继承；SFT工程失败及下游停止保持 | 不宣称resume、同token/compute预算、阶段二赢家、VAL/LLM/GPS质量 |

## 实际命令与环境

权威cwd `/workspace/guozuyu/HTP-full-reproduction-20261113`，每项环境 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1
```

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1
```

---

## 2026-11-14 21:55+08｜Porto E3-c 10%完成与CPU编码交接

Porto E3-c tokenizer attempt2 已completed100epoch/2600updates并真实退出，生产Git `33fcd0b18fc8f22d543ac469d5fd3e67c692e3b3`。每epoch完整51377条固定TRAIN、原点不缩；elapsed16810.523288710043秒，GPU16783.083765830845秒/4.661967712730791 GPUh。最终model SHA `f3140a578b21dca3b11ecfbd4870d277971e469693ad100d585c218d64db91b6`；epoch100 training.pt SHA `f5aa9055e56f60c9c215c90f5b6c3b0faaf50205b56113a060f00f807c73042b`；末TRAIN loss1.1642875355901197、recon1.1119850674415146、RQ0.05230246939233367，仅训练诊断，无VAL/生成质量。原uv1558688/python1558691和两个loader真实退出。

原CPU恢复队列自动完成 `stage2_porto_e3c_pilot10_tokenizer_terminal_seed42_attempt1`，Git `cbcd0fc280077fdefc2de2f3bf3681a1f7a75ab5`，21:49:31至21:50:58+08，87.2288726028055秒passed并退出，exit0 receipt有效。100epoch/2600步、每epoch1288862RQ支持、最终model=epoch100、615参数FP32、613optimizer槽/2无槽及LR通过；238源/产物由实际worker核验。terminal SHA `36c061170112c76ce335e6e47af4e8de7ff6bc5f3af99c28c347430252d3db08`，receipt SHA `38fef3bc3562c43aaa51b7a067d6964bc436227d5b9ed155cfcfae478e49e972`。13:50:53Z snapshot捕获真实uv1948574/python1948577的argv/cwd/parent/startticks，之后二者消失。前99checkpoint仅SHA/metadata、CUDA RNG格式；native-cache历史未pin局限仍在，不是数值训练重放或resume。

队列13launch/12成功receipt，已自动启动 `stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1`，Git `45dcdc37802c93fc6ec3f1d48f967c792602d4db`，worker21:51:19+08开始；uv1950084/python1950087，父1578424/1950084，startticks1125296550/1125296552、cwd ROOT、CPU1/空CUDA已核验。只本次own100epoch10%模型，TRAIN51377/VAL2422、native全点、CPU FP32batch1、2048+尾；当前running，无完成receipt或编码独立消费，不能提前放行。完整真实命令、来源/配置/SHA在同名JSON和两运行卡。

独立GPU诊断新ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1` 已审阅登记并提交 `45dcdc37802c93fc6ec3f1d48f967c792602d4db`，review配置 `configs/stage2_pilot10_sft_replay_diagnostic_review_20261114.json` SHA `b1a24cda3498a8170e4beaae06e11b41981b302b8062a866df5d61e0711948c1`，51源码SHA和旧失败/停止凭据验证。**尚未启动诊断、没有输出attempt或新诊断卡**：GPU0虽空闲，实际共享CPUslot被上述encoding持有，未抢占/绕过。下一次以当前/proc、history、lock与idle重新审阅启动时机，不重建登记、不自动retry。原SFT engineering仍failed，downstream仍退出/stopped_requires_review、1launch0receipt，SFT/VAL门槛关闭。

21:54:35+08完整snapshot：四个tokenizer继续，Cha34epoch895、Chb28epoch735、Poa32epoch850、Pob28epoch740，最新checkpointSHA通过（仅SHA）；CPU原队列存活，14/70/89pin不变，GPU0空闲、其余7卡忙。现4GPU训练+1CPU编码，生产两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。此次仅新增review配置和记录，无源码修改或手动实验派发。

---

## 2026-11-14 21:43+08｜独立GPU回放诊断组件，尚未派发

实现 `7dc3322dd0ef274dd7466fe6faac80478181703c`，只新增独立模块、测试和方法文档3文件；原14/70/89pin逐项相同。52项相关CPU测试10.97秒通过，无warnings，CLI帮助通过（首轮37项11.34秒通过）。无新reviewed ID、GPU诊断执行、生产attempt、实验卡或队列。

新 diagnose_pilot10_sft_replay 具备显式review准入，重新认证旧失败所绑定的完整own10%来源/固定TRAIN两组/任务/模型/base/合同及停止审计。以freshseed42执行连续两步，再恢复本诊断自己的step1做第三次回放；原failed step1只绑定证据，不写入或恢复旧attempt。原容差rtol2e-4/atol2e-6不变。六阶段远端状态保存adapter/optimizer/scheduler/Python、NumPy、CPU、CUDA RNG；冻结参数/全部buffer逐tensor byteSHA、layout/raw training flags。立即恢复的数值状态不exact则先保存差异再停止，raw mode另存，因为原train_update会model.train()；回放逐tensor保存maxabs、超阈值元素数、maxratio、actual/expected SHA，先写证据再报告。每次update进入/返回分别记账。

未来运行必须先审阅并提交明确新ID及全部sourceSHA，原failed/controller退出、冻结失败/停止凭据不变，sharedGPU锁+真实argv预留+启动/首次CUDA前闲卡复查；整个诊断持有共享CPUslot、真实ROOTcwd可见，可能暂缓E3CPU队列，须审阅交接时机。没有自动派发或SFT放行，无resume；诊断未发现失配也不能证明原GPU根因或恢复成功。snapshot/hash/I/O改变时间安排是明确局限。

测试是2层40词表tinyQwen、3合成token序列的FP32/BF16 CPU真实两步保存恢复第三步，六文件读回/SHA/状态一致；adapter/optimizer/scheduler/RNG/冻结参数/dtype篡改和第三步失配保存通过，异常entered日志保留。GPU预留用真实/proc子进程，idle为stub；review/停止绑定为临时夹具。无生产人口→1.7B/CUDA整链测试，未重复实际CPU审计。原工程attempt1仍failed，downstream仍stopped_requires_review/1launch0receipt且退出，不放行两轮SFT/VAL。

21:43:18+08完整snapshot：PoE3c97/100epoch2540更新（epoch97 SHA d1a4889236415349e04e6e9e2c4a8a42f8a5607701554b817aa7b12c20033a25通过）；Cha28epoch740、Chb23epoch610、Poa26epoch680、Pob23epoch610。五真实训练worker和最新checkpointSHA均核验，仅SHA不tensor重载。tokenizer controller6launch正常退出，CPUrecovery11launch11receipt仍活，downstream已停，0/8idle，Gitclean时采样。生产两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。Notion仍18组+50运行=68唯一ID，39完成/5失败/1取消/5运行，分页has_more=false。

---

## 2026-11-14 21:25+08｜失败SFT checkpoint只读CPU审计

独立实现 `c6f5ff584fdcb0052b70b98b83c6feb65eb7de0f`，18项相关CPU测试7.20秒通过，无warnings，CLI帮助通过。只新增audit模块、测试和方法文档，原14/70/89pin未改；无新队列、GPU派发、自动重试或实验卡。

对原失败Ch E3-c given_route engineering attempt1的step1 state执行真实CPU审计：先Git提交，CPU1/空CUDA/共享CPU槽flock，21:22:05启动，21:24:53完成并真实退出（uv1924555/python1924558），168.031511秒、exit0。实际本地Qwen3-1.7B BF16 base+FP32 adapters构建；393个adapter张量、393组step1 AdamW状态及scheduler全部逐值/dtype一致，Python/NumPy/CPU RNG在独立对象中格式可加载。CUDA RNG仅1个16byte uint8向量格式，未初始化CUDA/恢复GPU状态。0 forward、0 optimizer更新、0真实样本行读取。

原48源码对producer Git/当前SHA、base文件、绑定词表、checkpoint合同与run/state SHA核验；audit SHA `89102f3ec251825a7a4f7a0c4dfc9db695db8009720bbc6f217281805a30b55d`，原run SHA8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8、step1 state SHA90af626d1b4337377a6c73d3bdfa025cb00f1bf0d30f0f3c3b5b7518cdd0c2dc不变。详细路径、完整实际命令、sourceSHA及proc证据在同名JSON；方法12项表见docs/stage2_pilot10_sft_checkpoint_audit_protocol.md。

新增tiny-Qwen测试只用2层/40词表/3合成序列，FP32和BF16 base/FP32 adapters、dropout.05/nonreentrant checkpoint、1616warmup预算，CPU step1保存/step2与restore后step2精确相同；篡改dtype/NaN/slot shape/step/CUDA字节格式拒绝。这不是生产1.7B forward、GPU重放或质量结果。

结论仅为本次CPU精确加载检查通过。原GPU失败没有保存失配tensor或最大误差，根因仍未定，不可归因随机噪声/阈值；也未证明原始frozen resized base或CUDA kernel/RNG数值一致。原downstream依旧stopped_requires_review、1launch/0receipt且退出；禁止原attempt重试或两轮SFT/VAL放行。下一步应新增独立、可审阅的GPU诊断，持久化加载前后与回放参数/optimizer/scheduler/RNG及具体误差，须空闲卡和明确新ID；不能冒充已验证resume。

21:25:02+08 snapshot：PoE3c90epoch2365步；Cha18epoch485、Chb15epoch400、Poa16epoch416、Pob15epoch405。五项真实worker存在，最新checkpoint SHA均通过（仅SHA，未tensor重载）。原tokenizer controller6launch正常退出，CPU recovery11launch/11receipt仍活着，原downstream已停；14/70/89pin一致、0/8idle。仍无生产两轮SFT、VAL raw/LLM/GPS质量，TEST封存。

---

## 2026-11-14 21:05+08｜四项10% tokenizer启动与GPU工程失败

原tokenizer队列自动启动Ch/Po E3-b（GPU4/5）及Ch/Po E3-a（GPU7/6），全为新独立seed42/固定10% TRAIN；启动前与CUDA前均1MiB/0%。现在六项均派发，tokenizer控制器以all_jobs_dispatched_or_existing结束并真实退出，五个worker继续训练，uv父进程转为1属正常脱离已完成控制器。CPU恢复队列仍11launch/11成功receipt，70pin一致，等待后续模型100epoch。

Ch E3-c given_route首个1.7B工程于20:48:43启动、20:55:09失败（385.881823秒，GPU214.068949秒）。64最长context+64最长target重叠49，唯一79trip；两条更新loss20.72082698/20.66938055、监督36873/37337，第三次回放已执行后adapter/token参数一致性检查失败，具体张量和误差未保存，根因未定。dense/answer-only eval损失同为20.40130234通过；不能记0更新，不能宣称通过或两轮训练完成。run SHA8a72dfae642bf713d50f039c451ca306dd4fdb85e6e163aa2f0222940cf931b8；step1 state SHA90af626d1b4337377a6c73d3bdfa025cb00f1bf0d30f0f3c3b5b7518cdd0c2dc。

原downstream attempt1在20:55:44记录worker_exit_1，stopped_requires_review，uv1624317/python1624321及worker1897631/1897641均已退出，1launch/0成功receipt。保留全部失败输出，禁止恢复原队列/自动重试attempt1；两轮SFT/VAL被关闭。14/70/89源码pin均一致。工程真实GPU forward/优化已发生，但生产两轮SFT、VAL raw、LLM/GPS质量仍0，TEST封存。

21:02完整snapshot Po E3-c82/100epoch2145updates，epoch82 SHA0103e44ce32cb08c3b881e85479e3aeee6b6f471d6da537046bf915716fd6989通过（仅SHA无tensor重载/resume）。21:05四新训练分别Chb6epoch180步/Pob6epoch175步/Cha8epoch215步/Poa4epoch125步，GPU0/4/5/7/6忙，0/8idle。完整实际命令、Git93dc055、来源/配置/SHA/进程与12项方法表见各运行卡和reports/stage234_pilot10_gpu_transition_20261114_2105.json/md。

- <mention url="https://app.notion.com/p/418c24a261be81e68298f87f0c1e59f1">Chengdu E3-b｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be8123bb87d37c6534baf9">Porto E3-b｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be81d6adb5de28b569c746">Chengdu E3-a｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be81a0a982c23787718253">Porto E3-a｜10% tokenizer seed42 attempt1</mention>
- <mention url="https://app.notion.com/p/418c24a261be81b8b666ebccf3f3ccff">Chengdu E3-c｜10% given_route SFT工程失败 seed42 attempt1</mention>

下一步优先只读定位checkpoint回放失配；需要修复时用独立模块，先提交并验证，明确审阅新attempt后才运行，禁止修改已pin源码/放宽门槛冒充通过。维持CPU队列和五个训练worker；E5自有SFT/VAL与兼容调度、阶段三四其余10%适配继续待办，未新增E5队列或重复工序。


---

独立E5 10%任务语料/消费/终态组件 62ce97c4bd1bc986e616ffc2007ad1f4fcd78ceb 已提交；104相关测试120.1秒通过、3既有Transformer提示，两CLI帮助通过。新增5文件，既有14/70/89pin未改。五layout自己的100epoch模型+passed模型/编码终态，canonical1024+尾、先prefix prompt后独立road标签、原Qwen tokenizer逐行text/token核验。无生产E5任务/SFT/VAL或新队列/卡。Porto 76/100epoch、1976updates，epoch76 SHA 911f9e2e5ad8d96ba4e1fabfd36c964d8945a6ccb611e853434e90a328466387 passed（仅SHA，无tensor重载/resume）；三队列2/11/0launch、CPU11receipt、0/8idle。看板18组+45运行=63唯一ID、has_more=false。

最新完整方法/12项差异：docs/stage3_e5_pilot10_task_corpus_protocol.md。E5安全调度存在既有CPU控制器识别约束，尚无新队列；实际训练、自己的SFT/VAL仍待推进。

20:26+08：独立E5 10%编码/消费组件 9a4404141cc8a506c34046f829639f77b9e85ce6 已提交；122相关测试45.77秒通过、22既有Transformer提示，两CLI帮助通过。新增5文件，既有14/70/89pin未改。五layout自己的100epoch10%模型+passedCPU终态，CPU1FP32batch1真实native/prefix新编码、独立原输入/Git/SHA消费；只有组件测试，无生产E5训练/编码/终态或新队列/卡。Porto 69/100epoch、1795updates，epoch69 SHA ef18475bf6f3b2b2fddd68821055732aa676e9e43ef5bf7a359cd20dda660a8c passed（仅SHA，无tensor重载/resume）；原三队列2/11/0launch、CPU11receipt、0/8idle。看板18组+45运行=63唯一ID、has_more=false；无SFT/VAL raw/LLM/GPS质量。

最新完整方法/12项差异：docs/stage3_e5_pilot10_encoding_protocol.md。E5安全调度/实际训练、自己的任务语料/SFT/VAL仍待推进；已有worker/模型来源/编码不重复开发。

20:10+08：独立 E5 10% 训练/CPU模型来源/终态组件 856a2a144dd5f024152b24e9d9e97cbc81015488 已提交。147测试40.53秒通过、8条既有Transformer提示，两CLI帮助通过；仅新增7文件，原14/70/89源码pin未改。支持road_only与0/15/30/60秒规则，各自freshseed42、selectedTRAIN100epoch/2600更新，自己的成本和passed终态绑定、新训练开始时native-cache pin（生产尚未执行）。生产E5训练/模型终态仍0，无新队列/实验卡。Porto 63/100epoch、1640updates，epoch63 SHA d8957b1a4db2f9c431b7435718f8a1e2ce9221df83a7561c8fe0c5c22b2cc47d passed（SHAonly，无tensor重载/resume）；三队列2/11/0launch、CPU11receipt、0/8GPUidle。看板18+45=63唯一ID；无生产SFT/VAL raw/LLM/GPS质量。

最新方法/12项差异：docs/stage3_e5_pilot10_training_protocol.md；结果限于组件检查，后续E5独立安全调度和编码/SFT/VAL待适配。

# 最新编码和任务语料交接

## 独立消费已通过

2026-11-14 18:04 +08 完成，303.689630秒。TRAIN51653/VAL2605完整canonical ID、原GPS指纹/点数/路由/时间支持、codes/text语法、逐层统计和SHA核验通过；实际uv1632539/python1632542退出，既有CPU队列exit0同源receipt通过。terminal SHA `699760364859df8c38fd477de4f50db1111d876eddd0348425b95c0d6fc1076e`，receipt SHA `14d927751ef7154e44cea5bbd762319cf283ddd9c0b324ca7058ff9a8f681ecf`。

这是实际10%编码的数据终态，不是encoder/RQ独立数值重放、重构或LLM质量结果，无resume证明。原队列随后自动启动given_route任务语料；未手动派发。

2026-11-14 18:05 +08 已自动启动 [10% given_route任务语料](https://app.notion.com/p/418c24a261be81f29b98eccca52cd022)：Git4b0ae68，uv1636921/python1636924，实际argv/cwd/ppid/start_ticks与running run.json通过。固定TRAIN51653/VAL2605；只读旧公共desc、不读旧answer，答案来自自己的10%编码，原Qwen tokenizer构建文本/token，未加载1.7B权重或进行SFT。

原CPU队列4launch/3receipt，新下游仍0launch。更新后的看板18组+34运行=52唯一ID：27工程/数据完成、4工程失败、1政策取消、2运行（Porto训练、Ch任务语料）。无生产SFT/VAL/LLM/GPS质量结论，TEST封存。


详细证据：`reports/stage234_pilot10_encoding_transition_20261114_1800.json/md`。

---

# Pilot10 下游调度组件及等待队列

实现 `3460a0629d830f46462aea5e39c09d26c1ed82fc`；记录时间 2026-11-14T09:51:54.789983+00:00。166项测试36.56秒通过，14条既有Transformer优化提示，CLI帮助通过。详细方法/12项差异/完整命令见 `docs/stage2_pilot10_downstream_pipeline.md`；测试真实CPU边界与替代范围见JSON，非1.7B/CUDA生产结果。

`queue_stage2_pilot10_downstream_20261114_attempt1` 已启动等待：uv1624317/python1624321，实际argv/cwd/父进程/start_ticks核验，89源码/配置SHA一致，66阶段（36GPU/30CPU）、0派发。原tokenizer队列和CPU恢复队列继续拥有原任务；无重复、重试、resume、TEST或全量派发。GPU共享逐卡锁与两次worker空闲复查；CPU共享槽，最多各1worker。只有原CPU队列各任务六个同源成功receipt且实际worker退出才放行工程，随后freshseed42两轮10%SFT→CPU终态→selectedVAL raw→GPS/目的地评价。任何新失败/孤儿/未知残留停止。

2026-11-14T09:50:15.132079+00:00 Porto E3-c 13/100epoch、360updates，最新checkpoint SHA通过（未tensor重载/resume）；Chengdu E3-c已100epoch并passedCPU终态，当前编码 {"train": {"status": "running", "expected": 51653, "samples": 43008, "chunks": 21}}。0/8GPU空闲。新组件/等待队列不新增实验卡；无生产SFT/VAL/LLM/GPS质量结论。

监控修正训练liveness：仅匹配stage2_pilot10_train真实--output；编码消费者的--tokenizer引用不再被记作已完成训练仍存活。未修改运行中的训练/CPU队列/编码或已认证源码。

后续：维持三队列；阶段三四10%来源适配、阶段二选择及实际token公平预算/数值gate仍待实施。

---

# 最新状态 2026-11-14 17:30+08

## 2026-11-14 17:26+08｜10%训练完成并进入真实编码
Chengdu E3-c（stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2）已完成100epoch/2600updates，每轮51,653条固定TRAIN；训练进程已退出，生产Git07f1ae13910b315a8b9ccc34ab61fe66c643c4b5，耗时17865.706秒/4.954026GPU小时。末轮loss1.380952/recon1.361036/RQ0.019916仅为训练诊断，无VAL质量结论。最终模型SHA c9f6a97b40464fd7767f70ce2045ab8204f1604529c602e0c5da10f295d4b0a9；epoch100训练状态SHA 7df15069cad3cc6a5abc7dfce5cbd478600251360cdcbb9d4fce854487e5e557。
原tokenizer队列自动将GPU0交给[Porto E3-c pilot10 attempt2](https://app.notion.com/p/418c24a261be81459605c70a0bc26113)：自己的51,377条TRAIN、seed42独立初始化；生产Git33fcd0b18fc8f22d543ac469d5fd3e67c692e3b3。实际uv1558688/python1558691，启动两次idle核验均1MiB/0%；目前0/8可用卡，另外四个a/b训练继续等待。
[Chengdu CPU终态attempt1](https://app.notion.com/p/418c24a261be814880bdd9a962c29bab)因来源软链接路径key与Evidence真实路径key比较失败，27.334秒exit1，旧CPU队列停止。完整源SHA匹配，失败文件/日志/队列state均保留；不是训练失败。修复Git f7bf31e59446c2618607386862b196693bdab9a3只统一Path.resolve()查询，保留完整SHA/producer Git/100epoch合同；真实symlink及错误目标/SHA拒绝测试、相关182测试82.54秒通过（7条既有Transformer提示）。
显式新CPU队列queue_stage2_pilot10_cpu_20261114_attempt2已接管（uv1578421/python1578424，独立queue_stage2_pilot10_cpu_recovery模块）。只对5文件SHA冻结的已审阅旧失败，指定Ch终态attempt2；其余65个阶段ID不变，任何未知历史/新失败立即停止，无自动重试或resume。旧队列勿恢复，新队列勿重复。
[CPU终态attempt2](https://app.notion.com/p/418c24a261be812c8e23f5c3b641ec53)已passed：105.052秒，238来源/产物SHA、100轮覆盖及每轮1,030,270 RQ支持分母通过，final model=epoch100；615参数tensor真实CPU FP32加载，613optimizer槽/2无槽及LR检查通过，child exit0/真实argv退出后receipt通过。前99checkpoint仅SHA/metadata，CUDA RNG仅字节格式，无训练数值重放/GPU恢复/full resume。
队列现已启动[Chengdu full_native真实编码attempt1](https://app.notion.com/p/418c24a261be8104b159f00e7eff1a0d)，uv1599462/python1599465，Git f7bf31e；仅固定TRAIN51653/VAL2605，CPU1线程FP32 batch1、2048分片+尾。17:24实查首个TRAIN2048条已编码，未宣称全人口完成。用自己的10%模型与选中TRAIN归一化，full_native表示完整原始视图，不表示全数据。
看板分页18组+32运行=50唯一ID，has_more=false：25工程/数据完成、4工程失败、1政策取消、2运行；没有SFT/VAL/生成质量结论。方法与12项差异、完整命令/配置/源SHA和事件证据保存在 reports/stage234_pilot10_transition_20261114_1711.json/md、docs/stage2_pilot10_cpu_recovery_20261114.md。
后续维持现有tokenizer+CPU66阶段队列；独立GPU工程/两轮10%SFT/CPU SFT终态/selectedVAL raw/GPS调度仍待实现。阶段三四10%来源、阶段二选择、实际token公平预算和数值gate继续待办；TEST封存。


以下为历史记录，不代表当前存活进程。

# 阶段二、三、四切换为10%小样本

用户最新确认：后续每个实验只跑10%，暂不做全量。18个原表实验组统一使用configs/stage234_pilot10.json；新协议docs/stage234_pilot10_protocol.md包含完整方法和12项差异表。所有旧全量队列已主动停止，旧ChE3c全量训练取消于21/100epoch、5435更新；epoch21 checkpoint已核验保留，非工程失败、非完成。

固定seed42整trip SHA256抽样，Chengdu TRAIN51653/VAL2605；Porto TRAIN51377/VAL2422。全变体/任务/视图共用同城ID，保留原TRAIN/VAL用户隔离；TEST封存。归一化仅fit选中TRAIN。manifest生产6bcf6aa，两城各15个文件SHA与确定性抽样重放通过，耗时15.017/14.569秒；TRAIN统计覆盖2971708/2211241点。原GPS/数组/权重均留远端。

实际执行：stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2，生产Git07f1ae13910b315a8b9ccc34ab61fe66c643c4b5，GPU0；51653条TRAIN、100epoch/2600更新预算，快照2026-11-14T04:13:57.546017+00:00时20更新。新队列queue_stage2_pilot10_20261114_attempt2真实Python PID1193009，launch1，剩余5个tokenizer等待空闲卡；现0/8空闲（GPU0为本任务）。其余阶段的10%适配仍待完成，不代表全部实验已实现。

工程失败保留：两城E3-c pilot10 attempt1在配置深度guard处失败，耗时23.199/21.477秒，均CUDA前、0更新。修复真实Encoder.num_resolution检查并增加两城配置回归，07f1ae1；28测试12.96秒通过、5条原Transformer优化提示。显式E3-c attempt2，其余E3-a/b attempt1；队列遇新失败停止派发，不自动重试。没有覆盖失败输出、继承旧全量权重或声称小样本质量通过。

下一步：持续监控真实10%训练；继续适配自己的10% tokenizer编码、SFT、VAL和阶段三/四，沿原科学比较与泄漏控制。SFT预期Ch1616/Po1606更新，两轮micro2/有效64；并未实际启动。相同epoch或cap不表示相同实际token成本。Notion新看板18组+28运行=46唯一ID，23工程/数据完成、3工程失败、1全量取消、1pilot训练运行；正式假设结论0。

终次核验：2026-11-14T04:15:29.549682+00:00，已完成1/100epoch、30更新；epoch1 producer完整覆盖51653条，实际checkpoint SHA与manifest一致；本次未独立重放训练/重载tensor或验证resume。


### 2026-11-14T10:18:41.551921+00:00：given_route任务语料完成与独立核验启动

Chengdu E3-c固定10% TRAIN51653/VAL2605任务语料完成498.638344秒；54分片SHA及exit0 receipt通过，旧构建进程退出。原CPU恢复队列自动启动stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1，uv1644248/python1644251，producer e132b232898b20323ff41289bf8d25e66ad31991；running JSON/argv/cwd/parent一致。CPU队列5launch/4receipt，下游0launch。Porto 23/100epoch、600updates（仅checkpointSHA，未tensor重载/resume）。Notion18+35=53唯一ID；没有SFT/VAL/LLM质量。方法/12项差异/命令与来源见reports/stage234_pilot10_encoding_transition_20261114_1800.md。


## 2026-11-14 18:35+08真实交接

任务终态600.363秒passed，SFT CPU预检198.314秒完成，原CPU队列7launch/6receipt自动进入prefix80编码；tokenizer2launch/downstream0launch，0/8idle。新E5 10%来源/成本组件315d8a0，75测试通过但未生产派发，无新队列。详见 reports/stage234_pilot10_preflight_transition_20261114_1835.json/md 与 reports/stage3_e5_pilot10_cost_component.json/md；无SFT训练/VAL/LLM质量，原政策不变。


## 2026-11-14 19:10+08真实交接

Chengdu prefix80编码1803.355829秒完成，固定TRAIN51653/VAL2605，28片SHA实核，TRAIN42匹配失败保留、VAL0；独立消费413.712991秒passed并退出。原CPU队列9launch/8receipt自动启动destination语料uv1732915/python1732918，尚未完成/终态。Porto41/100epoch1080updates（checkpoint SHAonly）；三队列2/9/0launch，0/8idle，14/70/89源码pin一致。Notion18+39=57唯一ID；无代码改动/新queue/人工派发/生产SFT或质量结果。详见 stage234_pilot10_prefix_transition_20261114_1910.json/md。


## 2026-11-14 19:25+08真实交接

Chengdu destination语料571.043774秒完成、真实退出，固定TRAIN51653/VAL2605，54片SHA另实核，TRAIN42失败prefix保留、VAL0；target均2、context最大665/666，不配平实际预算。原CPU队列10launch/9receipt自动启动独立任务终态uv1742893/python1742896，尚running，无passed。Porto46/100epoch1215updates（epoch46 SHAonly）；三队列2/10/0launch，0/8idle，14/70/89pin一致。Notion18+40=58唯一ID；无代码改动/新queue/人工派发/生产SFT或质量。详见 stage234_pilot10_destination_transition_20261114_1925.json/md。


## 2026-11-14 19:40+08检查及E5真实成本推进

Ch destination终态682.275172秒passed、CPU预检230.071096秒完成；103306监督token/轮、206612两轮，context10143644/轮。CPU队列11/11receipt，无SFT训练。共享CPU槽空闲且历史无冲突后先提交d4776f7登记，再显式逐项执行两城E5选中TRAIN成本与原输入重放核验，四项completed/passed并exit0、真实argv退出。不是自动队列/训练/独立规则算法/质量/实际计算公平预算。Notion18+45=63唯一ID；39完成/4失败/1政策取消/1运行。详细完整方法、命令、Git、人口、SHA/凭据、统计与限制见 stage234_pilot10_e5_cost_transition_20261114_1940.json/md。
