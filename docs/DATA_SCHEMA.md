# AffinityRepro 数据契约（T002 冻结）

本文冻结三套版本化契约：输入 `affinityrepro.input/v1`、配置 `affinityrepro.config/v1`、报告 `affinityrepro.report/v1`（BOOK §6、§10.3）。下游任务不得自行更改字段名或状态码。

## 1. 输入契约 affinityrepro.input/v1

本地 CSV/TSV 文件。必需字段：

| 字段 | 类型 | 约束 |
|---|---|---|
| `target_id` | string | 非空（去除首尾空白后） |
| `pair_id` | string | 非空 |
| `label` | float | 有限数值 |
| `prediction` | float | 有限数值 |

可选字段：

| 字段 | 类型 | 缺省 | 约束 |
|---|---|---|---|
| `model_id` | string | `model_1` | 空单元格同样按缺省处理 |
| `run_id` | string | `run_1` | 空单元格同样按缺省处理 |
| `molecular_weight` | float（Da） | 无 | 列存在时每行必须为有限数值；`boltz2_mw_v1` 预测变换启用时必需且 > 0 |

唯一键为 `(model_id, run_id, target_id, pair_id)`。同一 `(target_id, pair_id)` 在不同模型/运行中可以出现多行，但实验标签必须一致，否则 `LABEL_CONFLICT` 并阻断配对比较（BOOK §6.1）。

规模上限（BOOK §4.3）：50,000 行、200 个 target、5 个 model/run 组合。超出时明确报错并提示分批处理，永不静默截断。上限按校验后的有效行计数；`drop_invalid` 下全部行均无效的 target 不计入 target 上限。

### 纳入策略

- `strict`（默认）：任一行级问题（缺失、非数值、非有限、空 ID、重复键）使校验失败，分析不得进行；报告列出全部问题行。
- `drop_invalid`：仅用户明确启用时可用；问题行被排除，每条排除记录行号、target/pair 与原因码；重复键保留首次出现行；无有效行剩余时 `NO_VALID_ROWS` 失败。规模超限在两种模式下都阻断；标签冲突在 `strict` 下阻断分析，在 `drop_invalid` 下只阻断配对比较（`paired_comparison_blocked=true`），单模型分析可继续，但冲突仍记录在校验结果中。
- 不提供静默 `dropna()`；不对重复测量自动求均值；不对模型间缺失 pair 做隐式填补。

### 校验错误码

| 代码 | 含义 |
|---|---|
| `MISSING_COLUMN` | 必需列缺失（两种模式都阻断） |
| `EMPTY_INPUT` | 空文件或无数据行 |
| `EMPTY_TARGET_ID` / `EMPTY_PAIR_ID` | ID 为空 |
| `MISSING_VALUE` | 必需数值单元格为空 |
| `NON_NUMERIC` | 数值单元格不可解析 |
| `NON_FINITE` | 数值为 inf/nan |
| `DUPLICATE_KEY` | 唯一键重复 |
| `LABEL_CONFLICT` | 同一 (target,pair) 标签跨模型/运行不一致 |
| `MISSING_MW` | MW 变换需要 molecular_weight 列但缺失 |
| `NON_POSITIVE_MW` | MW 变换下分子量 ≤ 0 |
| `TOO_MANY_ROWS` / `TOO_MANY_TARGETS` / `TOO_MANY_MODELS` | 超出 MVP 规模上限 |
| `NO_VALID_ROWS` | 校验后无有效行 |

变换阶段另有 `LOG_NON_POSITIVE`（log 类变换输入 ≤ 0，见 transforms 文档）。

## 2. 配置契约 affinityrepro.config/v1

`AnalysisConfig.to_dict()` 输出的 JSON 对象，字段：

| 字段 | 默认 | 说明 |
|---|---|---|
| `schema` | `affinityrepro.config/v1` | 契约标识 |
| `target_col` / `pair_col` / `label_col` / `prediction_col` | 同名字段 | 输入列映射 |
| `model_col` / `run_col` / `mw_col` | `model_id` / `run_id` / `molecular_weight` | 可为 null 表示无此列 |
| `label_transform` / `prediction_transform` | identity | `{name, params, output_unit}` |
| `label_unit` / `prediction_unit` | `UNKNOWN` | 输入单位声明；未知不推断 |
| `missing_policy` | `strict` | `strict` 或 `drop_invalid` |
| `aggregations` | 五口径全开 | 子集 of pooled/per_target/macro/n_weighted/fisher_z |
| `bootstrap` | stratified/2000/20261129/0.05 | `{method, resamples(500–5000), seed, alpha}` |
| `inference_metadata` | {} | BOOK §7.5 元数据；缺失项在 manifest 中记 `UNKNOWN` |

变换名（公式与单位约束见 BOOK §7.4 与 transforms 实现）：`identity`、`log10`、`negative_log10`、`pIC50_from_M`、`pIC50_from_uM`、`pIC50_from_nM`、`affine`（必须显式给出 a、b，禁止拟合）、`boltz2_mw_v1`（仅预测侧，默认关闭，需要 molecular_weight > 0）。log 类变换要求输入 > 0。

示例：

```json
{
  "schema": "affinityrepro.config/v1",
  "target_col": "target_id",
  "pair_col": "pair_id",
  "label_col": "label",
  "prediction_col": "prediction",
  "model_col": "model_id",
  "run_col": "run_id",
  "mw_col": "molecular_weight",
  "label_transform": {"name": "pIC50_from_uM", "params": {}, "output_unit": "pIC50"},
  "prediction_transform": {"name": "identity", "params": {}, "output_unit": "pIC50"},
  "label_unit": "uM",
  "prediction_unit": "pIC50",
  "missing_policy": "strict",
  "aggregations": ["pooled", "per_target", "macro", "n_weighted", "fisher_z"],
  "bootstrap": {"method": "target_stratified_pair", "resamples": 2000, "seed": 20261129, "alpha": 0.05},
  "inference_metadata": {}
}
```

## 3. 报告契约 affinityrepro.report/v1

顶层字段（完整结构由 T009 的 report 实现冻结，T014 仅校正本文描述）：`schema`、`status`（`OK` / `INPUT_INVALID` / `TRANSFORM_INVALID`）、`dataset`（synthetic 标志、输入 SHA-256、行数、target 数）、`config`（配置快照）、`validation`（校验摘要、错误、排除记录、标签冲突与 `paired_comparison_blocked`）、`transform_log`、`transform_excluded`（变换域排除记录；失败时另有 `transform_errors`）、`models`、`warnings`、`manifest`、`result_fingerprint`。`models` 以 `"<model_id>/<run_id>"` 为键；每项含 `aggregate`（`per_target`、pooled Pearson/Kendall/MAE/RMSE、`macro_r`、`n_weighted_r`、`fisher_z_r`、target 计数、排除 target 与权重）和非 paired 方法下的 `bootstrap`（method、interpretation、status、CI、有效重抽样比例、distribution hash）。paired 方法的结果位于顶层 `paired_bootstrap`，含共同 pair 计数、未匹配计数、点差值与差值 CI。指标状态码：`OK`、`INSUFFICIENT_N`、`CONSTANT_INPUT`、`NON_FINITE_INPUT`、`UNDEFINED_BOUNDARY`、`NO_VALID_TARGETS`、`UNITS_MISMATCH`、`CI_UNRELIABLE`、`CLUSTER_CI_UNAVAILABLE`、`LABEL_CONFLICT`、`NOT_COMPUTED`。警告码：`LOW_N_STRONG`（n<10）、`LOW_N_CAUTION`（10≤n<30）、`FEW_CLUSTERS_WARN`、`CONDITIONAL_ON_TARGETS`。

MAE/RMSE 仅当标签与预测在变换后的声明单位一致（且非 UNKNOWN）时给出数值，否则状态为 `UNITS_MISMATCH`（BOOK §7.3）。
