# P057-T001 先例矩阵与 S0 硬门禁裁决

- 核查时间（UTC）：2026-12-20T16:34–16:38Z
- 门禁定义（BOOK §0.1、PLAN T001）：若社区 `affinity-eval` 的**可核实代码**已同时实现四项核心差异——① target-aware 聚合、② 显式变换、③ 分层 bootstrap、④ 可复现协议收据/manifest——则 `SCOPE_COLLISION`，停工上报；公开代码不可访问则 `NOT_VERIFIED`，不得推断缺失；仅 `CLEAR` 可进入 T002。
- 方法：GitHub API 读取 PR #231 元数据、提交列表与关键提交的文件清单，并逐字读取 `tools/affinity-eval/` 全部 9 个文件（commit `226e0bb034ff62d7dae3bf616c4fa520532dcb27`）；公开页面以浏览器文本抓取核对（抓取日期 2026-12-20）。所有结论均附 URL / commit / PR 编号，可复核。

## 裁决：CLEAR（可核实代码依据；附一项残余 NOT_VERIFIED 子项，见文末）

可核实代码对四项的覆盖为：① 部分、② 缺失、③ 部分（抽样单位不同）、④ 缺失。② 与 ④ 是在完整读过源码后确认的**阳性缺失证据**（无变换管线、无 manifest 生成代码），不是由不可访问推断的缺失。四项未同时成立，不构成 `SCOPE_COLLISION`。残余风险：affinity-eval 被移出时提交信息称其属于"a separate private benchmark repo"，该私有后续仓库不可访问，其现状记为 `NOT_VERIFIED` 子项；门禁按 BOOK §0.1 原文以"可核实代码"为准，故 S0 判 CLEAR 并继续施工，同时把该子项显著上报主聊（见 T001_handoff.md）。

## 1. Boltz PR #231 社区 `affinity-eval`（核心门禁对象）

- PR 本体：https://github.com/jwohlwend/boltz/pull/231 —— 标题 "Running on Apple Silicon GPU with Metal Performance Shader"（作者 fnachon，2025-04-14 创建，状态 open、未合并；head `fnachon:main` @ `3bed652fee3c0f7820150109e58d8ed5cbd2b6ec`，共 153 个提交）。`affinity-eval` 是该长寿命社区分支中途加入又移除的评测基础设施，不是 PR 的主题。
- 加入提交：`226e0bb034ff62d7dae3bf616c4fa520532dcb27` "Add evaluation infrastructure for structural and affinity benchmarks"，新增 `tools/affinity-eval/`（README、pyproject.toml、`src/affinity_eval/{__init__,cli,datasets,metrics,parsers}.py`、2 个测试文件）与 `scripts/eval/` 结构评测脚本。
- CI 提交：`d15e312e464baeda17e104934a984512c9d64ad9` "Add CI workflow for affinity-eval package"。
- 移除提交：`4e0bd864c33678e2672d4bf2c028d025e137c378` "Remove benchmark/eval infrastructure (not part of boltz core)"，提交信息原文："scripts/eval/, tools/affinity-eval/, and the affinity-eval CI workflow were accidentally committed to this repo. They belong in a separate private benchmark repo."（18 个文件全部 removed）。
- 当前维护状态：PR head `3bed652f` 上 `tools/` 目录不存在（GitHub contents API 返回 404）；GitHub 仓库搜索 `affinity-eval boltz` 结果为 0；无 PyPI 发布证据。即：**无在维护的公开版本**，唯一可核实代码是 PR 历史中的 `226e0bb0` 快照。

### 四项逐项核对（源码逐字读取结论）

| # | 门禁项 | affinity-eval @226e0bb0 | 证据（文件:行/函数） |
|---|---|---|---|
| ① | target-aware 聚合 | **部分**：有 pooled Pearson 与 per-target 简单算术平均（macro），但无 n-weighted、无 Fisher-z；per-target 的 r 值本身不保留（只返回均值与 target 数）；无多口径并排敏感性对照；per-target CI 实际是对 target 重抽样后的 pooled r 计算（见③），标签与统计量不一致 | `metrics.py: per_target_pearson()` 返回 `(mean_r, n_targets)`；`evaluate()` 只填 `per_target_pearson_r`；全文无 weighted/Fisher 代码（关键词计数 weighted=0、fisher=0、macro=0） |
| ② | 显式变换 | **缺失**：无 label/prediction 变换选项（无 log10/pIC50 单位转换管线、无 affine、无 MW 校正）；预测与标签原样使用；`datasets.py` 仅按列名猜测选取第一个含 exp/affinity/pic50 字样的列，不做单位换算；CLI 只有列名与 Boltz 字段选择（`--value-field`） | `cli.py` 全部 click 选项无 transform 参数；`datasets.py: prepare_casp16_affinity()` 按列名启发式取列；全文 molecular/mw/transform 关键词计数为 0（log10 仅出现在字段说明文字中） |
| ③ | 分层 bootstrap | **部分（单位不同）**：有行级 bootstrap 与"重抽 target 后拼接全部 pair"的 bootstrap，但没有 target-stratified pair bootstrap（在每个 target 内重抽 pair 并保持 n_t）；没有配对模型比较的共享索引 bootstrap（`compare` 对每个模型独立 evaluate）；重抽 target 时重复 target 不赋新 cluster ID 且指标函数忽略 target_ids，故所谓 per-target CI 实为 pooled r 的 cluster-resample CI；无效重抽样（NaN）被静默丢弃，无 CI_UNRELIABLE 类阈值；seed 固定 42 但不写入输出 | `metrics.py: bootstrap_ci()`（target_ids 分支 `rng.choice(unique_targets)` 后拼接索引，`metric_fn(predicted[indices], experimental[indices])` 不传 target）；`evaluate()` 中 per-target CI 调用 `lambda p,e: pearson_r(p,e)[0]`；`cli.py: compare()` 逐模型独立调用 `_run_evaluation` |
| ④ | 可复现协议收据/manifest | **缺失**：输出 JSON 仅为指标字典（`EvalResult.to_dict()`），无输入文件 hash、无配置快照、无软件版本、无 seed 记录、无排除/纳入记录、无校验摘要 | `metrics.py: EvalResult.to_dict()` 只序列化指标字段；`cli.py` 以 `json.dump(result.to_dict())` 写出；全文 manifest/hash/sha256/receipt 关键词计数为 0 |

结论：四项中两项缺失、两项部分，未同时成立 → 不触发 `SCOPE_COLLISION`。本项目不得复制其 CLI、目录结构或实现（BOOK §3 额外先例警告）；差异化必须落在 ②④ 的完整实现与 ①③ 的口径完整性（pooled/macro/n-weighted/Fisher-z 并排、stratified pair + cluster + paired 三种抽样单位、情景敏感性矩阵）上。

## 2. Boltz 官方评测文档

- URL：https://github.com/jwohlwend/boltz/blob/main/docs/evaluation.md（2026-12-20 抓取）。
- 现状：Boltz-2 的 "updated evaluation files / setup / scripts" 三处均标 "Coming soon"；页面其余内容为 Boltz-1 结构评测（OpenStructure、`scripts/eval/run_evals.py`、`aggregate_evals.py`，CASP15/PDB test set），不含亲和力 target 聚合工具。
- 四项覆盖：① 无（结构评测脚本非亲和力聚合工具）② 无 ③ 无 ④ 无。无碰撞。

## 3. Boltz Issue #636 与社区重算（含 H200 研究仓库）

- URL：https://github.com/jwohlwend/boltz/issues/636（2026-12-20 抓取；页面显示 2026-01-10 发布的研究更新，含 2026-11-03 MW 输入澄清）。
- 内容：140 个 CASP16 pair 的独立重算——原始预测等权 0.536698、按化合物数加权 0.584715、MW 校正等权 0.595376、MW 校正加权 0.641022（与 BOOK §2.2 一致）；2,500 次 paired target-stratified bootstrap 给出 95% 区间 [0.532341, 0.731465]；明确声明区间"conditional on these predictions, not an inference-seed repeat"，且 Table 14 口径仍待维护者确认。这是问题证据与一次性重算，不是通用工具。
- 关联仓库：https://github.com/AubakirovArman/boltz-h200-research （commit `a0a0c9ca65f18aa96163bfbe985516f24fb2f1f8`，2026-11-03 创建，0 stars）。README 显示其脚本为 CASP16 专用：固定 MW 公式、uniform vs compound-weighted 两种汇总、2,500 次 paired target-stratified bootstrap（seed 20261103）、`manifests/` 与 `PUBLICATION_MANIFEST.json` 为该研究自身的发表清单。
- 四项覆盖（作为"工具"评估）：① 部分（仅 CASP16 两 target 的等权/加权对照，无 pooled/Fisher-z 情景矩阵，无任意 CSV 的 target 分组分析）② 部分（单一固定 MW 预设，无通用 label/prediction 变换系统与单位管理）③ 部分（有 paired target-stratified bootstrap，但无 target-cluster bootstrap、无通用配对模型比较接口）④ 部分（研究发表清单，非面向任意输入的协议收据生成器；无 UI、无 schema/校验状态机）。该仓库运行 Boltz 推理并绑定 CASP16 数据，与 P057"只吃已产生的预测文件、合成数据验收"的边界不同。结论：机制演示层面的部分重叠，不构成产品级碰撞；P057 不复制其脚本与数据，开发验收禁用真实 CASP16 数值（BOOK §11.1）。

## 4. Boltz-2 论文 §5 与附录 D.2.2（方法描述，非软件）

- URL：https://pmc.ncbi.nlm.nih.gov/articles/PMC12262699/（2026-12-20 抓取）；PDF：https://jeremywohlwend.com/assets/boltz2.pdf 。
- §5 原文（抓取行 L254–255）："For the affinity measurements, all cross-assay averages are weighted by the number of compounds in the assay and error bars are computed as the bootstrapping standard deviation." 附录 D.2.2 在 PMC HTML 中无对应锚文本（`D.2.2` 检索无命中），其 per-assay 加权与 kcal/mol 转换的表述由 Issue #636 与 BOOK §2.1 交叉引用；本矩阵以 §5 可核实原文为准，D.2.2 细节标为"经 issue 引用，未在 PMC HTML 独立核到原文"。
- 四项覆盖：方法层面描述了 ① 的加权口径与 bootstrap 误差棒，但无软件实现、无变换系统、无收据。无碰撞；P057 的 n-weighted 口径与之对齐并保留 macro 对照（BOOK §7.2D）。

## 5. TDC（Therapeutics Data Commons）

- URL：https://tdcommons.ai/benchmark/overview/ ；仓库：https://github.com/mims-harvard/TDC（2026-12-20 抓取 overview 页）。
- 现状：benchmark group + 数据划分 + `group.evaluate` / `evaluate_many`（多 seed 均值±标准差）+ leaderboard 提交流程；面向固定 benchmark 数据集的模型排名。
- 四项覆盖：① 无（按 benchmark 逐个出指标，无用户预测文件的 target 聚合口径对照）② 无（无标签/预测变换情景系统）③ 无（多 seed 是重训划分，不是 target 分层 bootstrap）④ 无（leaderboard 表单非协议收据）。无碰撞。

## 6. DeepChem Evaluator

- URL：https://github.com/deepchem/deepchem/blob/master/deepchem/utils/evaluate.py（2026-12-20 抓取）。
- 现状：`Evaluator.compute_model_performance(metrics, per_task_metrics, use_sample_weights)`——对 DeepChem Dataset/Model 计算 per-task 指标与样本加权指标，并自动 undo 输出变换（`dc.trans.undo_transforms`）。
- 四项覆盖：① 部分（per-task 指标与 sample weights 是任务维度加权，非 affinity target 的 pooled/macro/n-weighted/Fisher-z 口径对照）② 部分（undo_transforms 是训练管线的逆变换，非面向评测复现的显式 label/prediction 变换情景）③ 无（无 bootstrap）④ 无（无 manifest/收据）。无碰撞。

## 7. SciPy 原语（BOOK §3 已列）

- `scipy.stats.pearsonr` / `scipy.stats.bootstrap`：https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html 、https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html 。单函数原语（paired resampling、Generator seed），不含 target 分组聚合、变换管理或收据。P057 在其上实现 target 分层抽样语义（BOOK §8），不把行级 bootstrap 冒充 cluster bootstrap。无碰撞。

## 汇总表

| 先例 | ① target 聚合 | ② 显式变换 | ③ 分层 bootstrap | ④ 协议收据 | 碰撞 |
|---|---|---|---|---|---|
| affinity-eval @226e0bb0（已移除，无公开维护版） | 部分（macro only） | 缺失 | 部分（单位不同） | 缺失 | 否 |
| Boltz 官方评测文档 | 无 | 无 | 无 | 无 | 否 |
| Issue #636 / H200 研究仓库 | 部分（CASP16 专用） | 部分（固定 MW） | 部分 | 部分（发表清单） | 否（研究工件） |
| 论文 §5/D.2.2 | 方法描述 | — | 方法描述 | 无 | 否 |
| TDC | 无 | 无 | 无 | 无 | 否 |
| DeepChem Evaluator | 部分（per-task） | 部分（undo） | 无 | 无 | 否 |
| SciPy 原语 | 无 | 无 | 原语 | 无 | 否 |

## 残余 NOT_VERIFIED 子项（上报主聊）

1. affinity-eval 的私有后续仓库（移除提交 `4e0bd864` 提及）不可访问，无法核实其是否在私有状态下补齐 ②④。门禁按 BOOK §0.1"可核实代码"判定为 CLEAR；若主聊要求以"私有后续不可见即停工"的更严口径处理，应在 T002 开始前叫停——本协调员按冻结规格原文继续施工，并在最终报告首行重申此子项。
2. 论文附录 D.2.2 原文未在 PMC HTML 中独立核到（§5 原文已核）；不影响门禁结论（方法描述非软件先例）。

## 对后续施工的差异化约束（写入各任务简报）

- 不复制 affinity-eval 的 CLI 命令结构、目录布局与函数实现；P057 采用 PLAN §2 布局与 BOOK §10 接口。
- 差异化四件套必须完整落地并可验收：五口径并排（pooled/per-target/macro/n-weighted/Fisher-z）、显式变换系统（含 MW 预设默认关闭）、三种 bootstrap 抽样单位、manifest 收据（输入 hash + 配置快照 + seed + 版本 + 排除记录）。
