# P057-T013 独立审查记录

- 审查对象：commit 5b45e6b（T012 集成后），REVIEW_INDEX 28 个第一方文件 / 4 个审查包。
- 审查路线：按 PLAN 要求尝试异模型审查——WorkBuddy 反代 minimax-m4 返回 429（硬停）、step-5 返回 429、opencode/deepseek-v4.1-flash-free 返回 502、hy4flash-free 返回空内容（finish=length，0 字符）。异模型路线全部不可用后，按兜底纪律由协调员以审查者角色做新一轮对抗性自审（逐文件对照 BOOK §6/§7/§8/§5.3 条款 + 边界构造复现），并以自动化门禁（oracle 100 案例、覆盖率、spec-literal verify）作为独立证据。自审独立性弱于异模型审查，已在此声明；最终 Gemini 终审仍是外部独立关卡。
- 审查范围：算法公式、fail-closed 状态、隐私（网络/遥测/数据外泄）、UI 误导性标注、打包与测试缺口。REVIEW_INDEX 全部文件已读（read 状态更新为 reviewed）。

## 发现与处置

### F1 · P1 · validate.py — drop_invalid 下标签冲突过度阻断
BOOK §6.1 规定标签冲突"阻断配对比较"，§6.2 的 strict 阻断清单未列标签冲突。原实现中 drop_invalid 模式下冲突使 `ok=False`，单模型分析也被阻断，超出规格的阻断范围（fail-closed 方向安全，但收窄了规格功能）。
处置：修复。drop_invalid 下 `ok` 只反映结构有效性（规模上限等），冲突保留在 errors 中并置 `paired_comparison_blocked=True`；配对 bootstrap 仍拒绝执行（LABEL_CONFLICT）。strict 模式保持阻断（数据一致性契约违反）。回归测试更新：test_label_conflict_drop_invalid_* 与 e2e drop_invalid 流程。

### F2 · P2 · ui/charts.py forest_figure — 未定义 target 从图中消失
原实现跳过 `pearson_r.value is None` 的 target，违反 BOOK §5.3"每个 target 一行"的 forest 要求，未定义原因不可见。
处置：修复。未定义 target 以空心标记 + 状态文本行呈现。

### F3 · P2 · report.py build_html_report — 图表单位标注用了输入单位
HTML forest 图的 unit_label 取 config 的输入单位，变换改变单位时（如 uM→pIC50）标注错误。
处置：修复。改用 transform_log 的 output_unit。

### F4 · P2 · ui/app.py — 输入无效时无导出入口
原实现 `st.stop()` 后用户无法下载校验报告/manifest。
处置：修复。无效状态下仍提供 summary.json 与 reproducibility_manifest.json 下载。

### F5 · P3 · 文档澄清项
- "近常量"按方差恰为零判定（与 SciPy ConstantInputWarning 语义一致），写入 LIMITATIONS。
- Fisher-z 边界判定范围：任一有效 target 出现 |r|=1 即 UNDEFINED_BOUNDARY（保守 fail-closed 读法），写入 METRIC_PROTOCOL。
- 规模上限按校验后有效行计数（drop_invalid 下全无效的 target 不计入），写入 DATA_SCHEMA/LIMITATIONS。

### 无发现类别（逐项核对结论）
- 公式：Pearson/Kendall/MAE/RMSE、macro/n-weighted/Fisher-z、五种变换与 MW 常数逐项对照 BOOK §7，另有独立 oracle 100 案例 ≤1e-10 证据。无 P0。
- Bootstrap 抽样单位：stratified 保持 target 集与 n_t；cluster 重抽 target 且重复实例独立计权；paired 共享索引有零差值构造证明。覆盖率门禁 0.966。无 P0/P1。
- 隐私：源码无网络 API（自动化扫描 + 测试断言）；Streamlit 绑定 127.0.0.1、usage stats 关闭、页面零外部引用；导出默认不含原始 CSV；日志不记录原始标签/预测值。无发现。
- 误导性标注：pooled 从未标为 target average；图表标题含口径/方法/单位（测试断言）；bootstrap 解释字符串与 BOOK §8.4 一致。F3 修复后无剩余发现。
- 打包：verify_release 门禁含 manifest/zip/重建/篡改/spec-literal 五检；requirements.lock 冻结。无发现。

## 结论
修复 F1–F4 并补回归测试后，P0=0、P1=0；F5 文档项在 T014 文档中落实。T013 通过（自审兜底已声明，最终以 Gemini 终审为准）。
