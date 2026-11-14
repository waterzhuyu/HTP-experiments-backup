# Porto E3-c pilot10实际交接

## 2026-11-14 21:55+08｜Porto E3-c 10%完成与CPU编码交接

Porto E3-c tokenizer attempt2 已completed100epoch/2600updates并真实退出，生产Git `33fcd0b18fc8f22d543ac469d5fd3e67c692e3b3`。每epoch完整51377条固定TRAIN、原点不缩；elapsed16810.523288710043秒，GPU16783.083765830845秒/4.661967712730791 GPUh。最终model SHA `f3140a578b21dca3b11ecfbd4870d277971e469693ad100d585c218d64db91b6`；epoch100 training.pt SHA `f5aa9055e56f60c9c215c90f5b6c3b0faaf50205b56113a060f00f807c73042b`；末TRAIN loss1.1642875355901197、recon1.1119850674415146、RQ0.05230246939233367，仅训练诊断，无VAL/生成质量。原uv1558688/python1558691和两个loader真实退出。

原CPU恢复队列自动完成 `stage2_porto_e3c_pilot10_tokenizer_terminal_seed42_attempt1`，Git `cbcd0fc280077fdefc2de2f3bf3681a1f7a75ab5`，21:49:31至21:50:58+08，87.2288726028055秒passed并退出，exit0 receipt有效。100epoch/2600步、每epoch1288862RQ支持、最终model=epoch100、615参数FP32、613optimizer槽/2无槽及LR通过；238源/产物由实际worker核验。terminal SHA `36c061170112c76ce335e6e47af4e8de7ff6bc5f3af99c28c347430252d3db08`，receipt SHA `38fef3bc3562c43aaa51b7a067d6964bc436227d5b9ed155cfcfae478e49e972`。13:50:53Z snapshot捕获真实uv1948574/python1948577的argv/cwd/parent/startticks，之后二者消失。前99checkpoint仅SHA/metadata、CUDA RNG格式；native-cache历史未pin局限仍在，不是数值训练重放或resume。

队列13launch/12成功receipt，已自动启动 `stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1`，Git `45dcdc37802c93fc6ec3f1d48f967c792602d4db`，worker21:51:19+08开始；uv1950084/python1950087，父1578424/1950084，startticks1125296550/1125296552、cwd ROOT、CPU1/空CUDA已核验。只本次own100epoch10%模型，TRAIN51377/VAL2422、native全点、CPU FP32batch1、2048+尾；当前running，无完成receipt或编码独立消费，不能提前放行。完整真实命令、来源/配置/SHA在同名JSON和两运行卡。

独立GPU诊断新ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1` 已审阅登记并提交 `45dcdc37802c93fc6ec3f1d48f967c792602d4db`，review配置 `configs/stage2_pilot10_sft_replay_diagnostic_review_20261114.json` SHA `b1a24cda3498a8170e4beaae06e11b41981b302b8062a866df5d61e0711948c1`，51源码SHA和旧失败/停止凭据验证。**尚未启动诊断、没有输出attempt或新诊断卡**：GPU0虽空闲，实际共享CPUslot被上述encoding持有，未抢占/绕过。下一次以当前/proc、history、lock与idle重新审阅启动时机，不重建登记、不自动retry。原SFT engineering仍failed，downstream仍退出/stopped_requires_review、1launch0receipt，SFT/VAL门槛关闭。

21:54:35+08完整snapshot：四个tokenizer继续，Cha34epoch895、Chb28epoch735、Poa32epoch850、Pob28epoch740，最新checkpointSHA通过（仅SHA）；CPU原队列存活，14/70/89pin不变，GPU0空闲、其余7卡忙。现4GPU训练+1CPU编码，生产两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。此次仅新增review配置和记录，无源码修改或手动实验派发。

| 方法项 | Porto E3-c 10%训练 / CPU终态 / native编码 |
|---|---|
| 1. 样本单位/人口 | seed42在冻结TRAIN/VAL中按整trip抽floor(N/10)，固定TRAIN51377、VAL2422；100训练epoch每轮51377，编码两个split全canonical IDs，不读TEST。 |
| 2. 视图/对齐 | 先固定trip再native全部原GPS点，独立匹配静态来源带SHA复用；按原road-run块支持。full_native只是视图名，不是全量数据。 |
| 3. 输入/单位 | 输入原lon/lat按冻结Porto MBR lon[-8.69,-8.55]/lat[41.13,41.19]归一化，原时间/匹配road决定支持；target为整条route累计progress增量和以度为单位dx/dy，以选中TRAIN统计归一化，非local-road比例。 |
| 4. 编码器/downsampling | E3-c块内卷积、跨当前及历史块因果attention；hidden64/ch_multi[1,2,2,4]、3次ceil除2下采样、每级2残差块、2头/2层attention，masked pooled到每非空块1向量。road context128维/4层；CPU终态615张量FP32加载，编码CPU1 FP32 batch1冻结。 |
| 5. Token support | road-run原点全保留，E3-c每非空块一个4级残差码组，每epoch支持1288862；编码逐trip保留route/点数/时长/块支持/失败状态，2048分片加尾，不丢失败分母。 |
| 6. Quantizer | RQ latent64维，4级码本大小32/64/128/256（256整除[8,4,2,1]；22:34更正文档误读，实际实现/权重未改），beta.25/decay.99。seed42独立初始化，无旧全量warmstart；terminal核每epoch hit/support分母；编码只用自己的本次100epoch模型。 |
| 7. Decoder/GPS | 块向量repeat到该块下采样后长度，再按odd-length bits逐级upsample、padding置零，percent/dxy heads重建原点对应的route进度增量与度偏移；训练使用真实块点数。终态仅状态加载，native仅编码；不把真实长度重建当LLM生成。 |
| 8. 初始化/冻结 | 新tokenizer独立seed42全部训练参数；静态路网数据带SHA复用。terminal和编码全冻结CPU，不更新模型或codebook。 |
| 9. Loss/权重 | 每logical rank：MSE(percent)+MSE(dx,dy)按有效原点均值，再加RQ块均值loss，三项外层权重均1；最多4rank等权平均；最终loss1.16428753559=recon1.11198506744+RQ0.05230246939仅TRAIN诊断。 |
| 10. 超参/预算 | 100epoch/2600updates，FP32参数/BF16计算、logical512×4=2048有效batch、micro≤64、尾保留，AdamW1e-4/wd.01/betas.9,.999/eps1e-8，cosine最低1e-5/前10epoch warmup从1e-6，无梯度裁剪；不把同epoch视作实际token/compute配平。 |
| 11. 验证/评价 | 100checkpoint SHA+metadata/coverage、最终model=epoch100；615参数FP32、613AdamW槽/2无槽、step2600/LR100epoch，RNG格式。编码后仍需原队列独立逐行消费；当前没有编码终态、VAL生成或质量指标。 |
| 12. 差异/局限 | 10%仅缩trip数、不缩原点/epoch/架构。前99checkpoint没有tensor重载；CUDA RNG字节格式不等于GPU恢复；原训练未独立pin native-cache manifest，当前cacheSHA不证明历史不变；不宣称独立训练/encoder/RQ/FMM数值重放、resume或正式科学结论。 |

## 实际工序命令

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_tokenizer_terminal_seed42_attempt1.json
```

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1
```



2026-11-14 22:34方法勘误：第6项先前误把vocab_multi当乘数。源码rq_quant.py:70与实际统计均为256整除[8,4,2,1]；仅更正方法文字，原模型、实验、结果和SHA不变。
