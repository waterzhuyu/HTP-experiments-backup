# 数据读取口径澄清

prepare.py对原始混合train/test的Parquet执行逐batch列扫描，再按预选的official-train row indices过滤。低层batch包含test行，但它们从未进入缓存、训练、初始化、验证指标或模型选择。

早期manifest中的 `official_test_gps_read=false` 和文档“未读test GPS”过于宽泛：正确说法是“未使用official test记录参与实验”。不改历史manifest或cache，不改变哈希和实验split。新代码将字段改为 `official_test_records_used=false` 与 `parquet_batch_scan_contains_official_test_rows=true`。此文档是对早期审计记录的口径更正；不涉及重跑或改变任何结果。
