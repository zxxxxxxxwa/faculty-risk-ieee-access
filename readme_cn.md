# 美国高校全职师资持续收缩

风险预测、教师招聘与教学配置

[English guide](readme.md)

研究考察在全日制学生人数基本稳定或增长时，合同期限能否改善持续减员预测，后续招聘在两类职轨间有何差异，以及教学人员配置与注册学分怎样变化。分析单位为高校与基准秋季组成的校年。招聘和教学配置结果描述统计关联，不能据此识别因果关系、个人离职或续聘。

**安装后先运行 `python -B code/run.py check`。** 仓库随附最终分析所需的全部处理后输入和已有预测。该命令离线复算下游分析，生成正文 3 张表、补充材料 11 张表和全部 11 幅图。仅 `train` 会拟合预测模型。本次交付沿用原研究的方法、对照、消融及重训结果。

## 1. 目录与入口

```text
repo/
├── readme.md
├── readme_cn.md
├── requirements.txt
├── code/
│   ├── run.py  paths.py  reporting.py  compare.py
│   ├── sources.csv  sources.py  ipeds.py  02_document.py  03_build.py
│   ├── design.py  margins.py  forests.py  dtrf.py  classical.py  inference.py
│   ├── deepening/
│   ├── tables.py
│   └── figures/
├── data/
│   ├── baseline.parquet  cohort.parquet  development.parquet  development_folds.csv
│   ├── model_inputs.parquet  predictor_dictionary.csv  sample_flow.csv
│   └── deepening/
├── results/
│   ├── prediction/
│   ├── analysis/
│   └── plot/
└── work/   (generated)
```

目录树列出主要文件。`paths.py` 选择输入目录，`reporting.py` 定位图表数据。`data/` 和 `results/` 为只读参照。`data/deepening/` 补充年度台账、校年分析表、学生结构、教学活动量和集体谈判分类。`results/prediction/` 保存概率、评分、方法对比和数值核查，`results/analysis/` 保存估计、样本键、匹配和推断结果，`results/plot/` 保存散点和曲线数据。`code/deepening/` 实现扩展分析。用统一入口按依赖顺序运行，仅写入 `work/`，缓存位于 `work/tmp/`。重复执行可能覆盖生成文件。切换数据版本时从空的 `work/` 开始。

## 2. 环境与安装

以下命令都在 `repo/` 下用 Bash 执行。核查使用 Linux、Python 3.12.3 和 CPU。请保持 Python 断言开启。`requirements.txt` 中的版本来自实际分析环境。NumPy、pandas、PyArrow、SciPy、statsmodels 和 scikit-learn 用于数据处理、建模和推断，Interpret 提供 EBM。入口将每个进程的数值计算线程限制为 1。无需 GPU、外部模型、R 或 LaTeX。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

图和 CSV 标签沿用中文论文。绘图请安装 [Noto Sans SC](https://fonts.google.com/noto/specimen/Noto+Sans+SC) 常规体和粗体。`code/figures/_style.py` 注册 `~/.local/share/fonts/` 或 `FIGURE_FONT_DIR` 指定目录中的 `NotoSansSC-*.ttf`。可替代字体为 Noto Sans CJK SC、Source Han Sans SC 和 Microsoft YaHei。例如将上述 TTF 放在本地 `fonts/` 目录时，运行 `export FIGURE_FONT_DIR="$PWD/fonts"`。从源文件重建还需要 Poppler 的 `pdftotext` 和 `pdftoppm`，下载使用支持 `--remove-on-error` 的 curl。仅可选的 Access 核查需要 Linux 的 `memfd_create`、`/proc`、mdbtools，以及足以容纳单个解压数据库和数据表的内存。

## 3. 离线复现

```bash
python -B code/run.py check
```

该命令先运行 `analyze`，将新结果与存档比较，再结合复算估计和已有方法结果制作图表。分步运行时可按需选用以下命令。

```bash
python -B code/run.py tables
python -B code/run.py figures
python -B code/run.py analyze
python -B code/run.py tables --fresh
python -B code/run.py figures --fresh
```

- 单独运行 `tables` 或 `figures` 直接读取存档。`analyze` 后使用 `--fresh` 可读取最新下游输出。两种方式都沿用已有预测实验。输出为 UTF-8 格式的 `work/tables/T1_1.csv` 至 `T3_2.csv` 和 `S1_1.csv` 至 `S11_3.csv`，同表按阅读顺序逐块输出。PDF 和 SVG 位于 `work/figures/` 和 `work/figures/supplementary/`。
- `analyze` 核验预测与输入哈希，连接结局，在 `work/prediction/` 复算配对评分与聚类推断，在 `work/analysis/` 运行回归、倾向匹配、平衡、分解、多重校正与独立核查。随后 `code/figures/prepare_data.py` 在 `work/plot/` 生成六份 CSV，使用已有 DTRF 概率和固定分箱，不训练预测模型。
- 如需使用论文排版和渲染版本，在 `check` 后另建以下**独立环境**，仅用于执行绘图脚本。

```bash
python3.12 -m venv .venv-fig
.venv-fig/bin/python -m pip install -r code/figures/requirements.txt
.venv-fig/bin/python -B code/run.py figures --fresh
```

## 4. 原始来源与输入重建

没有因体积省略必要的处理后输入。原始文件放在仓库之外。可选重建使用 [code/sources.csv](code/sources.csv) 中的 `group,path,url,sha256,size,downloaded`。所有路径相对于 `IPEDS_RAW`。按清单原样下载，保留压缩包，不解压或重命名包内文件。SHA-256 对应源文件整体，清单的下载时间指研究所用副本。

**数据引用。** 美国教育部国家教育统计中心 NCES（2013–2026），[IPEDS Complete Data Files](https://nces.ed.gov/ipeds/datacenter/DataFiles.aspx?gotoReportId=7)，数据年 2012–2025。使用年度数据和配套字典。清单逐项记录了 [NCES 文件集](https://nces.ed.gov/ipeds/complete-data-files/) 及原下载地址。招聘口径参见 NCES 的 IPEDS 2021–22 人事调查 Part H 和 Changes to the IPEDS Data Collection Starting in 2022–23。请遵守各来源使用条款，本仓库不推定额外再分发权利。

研究清单仅对四个具体目录条目记录了 CC0 1.0，即 [人事](https://catalog.data.gov/dataset/ipeds-human-resources-number-of-staff-by-occupational-category-faculty-and-tenure-sta-2024), [入学](https://catalog.data.gov/dataset/ipeds-fall-enrollment-race-ethnicity-gender-attendance-status-and-level-of-student-fa-2024), [财务](https://catalog.data.gov/dataset/ipeds-finance-private-not-for-profit-institutions-or-public-institutions-using-fasb-f-2018), [填报状态](https://catalog.data.gov/dataset/ipeds-institutional-characteristics-response-status-for-all-survey-components-2024-25)。这不能推及整个仓库的许可。

| 分组和相对位置 | 文件与用途 |
|---|---|
| `study` · `{y}/` | 2012–2024 年的 `HD{y}`、`IC{y}`、`FLAGS{y}`、`EAP{y}`、`S{y}_SIS`、`EF{y}A`。2012–2021 年结束的财年从 `F1112_F1A`、`F1112_F2` 到 `F2021_F1A`、`F2021_F2`。每个文件名分别加 `.zip` 和 `_Dict.zip`，共 196 份。 |
| `study` · `deepening/{y}/` | 2012–2024 年的 `S{y}_NH`、`S{y}_OC`、`EF{y}D`、`GR{y}`，2013–2025 年的 `EFIA{y}`，以及 `HD2025`、`FLAGS2025`。同样两种后缀，共 134 份。招聘采用 2018–2024 年记录。更早年份、留存率和毕业数据用于年度台账与完整多重检验族。 |
| `study` · `deepening/sources/NEA2022.pdf` | 美国全国教育协会 [The Benefits of Collective Bargaining in Public Education](https://www.nea.org/sites/default/files/2022-01/28263%20Benefits%20of%20Bargaining%20in%20Education%20v5.pdf)，PDF 第 20 页，2021 年 7 月分州分类。`15_law.py` 将其用于校正族内的其他假设。 |
| `notices` · `metadata/announce{y}.html` | NCES 的七个 *This Week in IPEDS* 公告页，用于核对 2018–2024 年数据的发布情况。 |
| `history` · `access/` | NCES 的 `IPEDS_2018-19_Provisional.zip` 至 `IPEDS_2021-22_Provisional.zip` 共四份。2018、2019 和 2021 使用清单指定的互联网档案馆快照，2020 直接来自 NCES。 |

首次下载使用 `repo/` 外的专用空目录。文件已齐备时，将 `IPEDS_RAW` 指向已有目录并跳过下载命令。`sources.py curl` 只将配置写到标准输出，仅单独的 curl 命令写入外部原始文件。在同一终端依次执行，遇到报错先停止。

```bash
export IPEDS_RAW="$(cd .. && pwd)/ipeds_raw"
mkdir -p "$IPEDS_RAW"
python -B code/sources.py list study
download_ipeds_group() {
    python -B code/sources.py curl "$1" | (
        cd "$IPEDS_RAW" && curl --config - --create-dirs --location --fail --fail-early --retry 3 --remove-on-error
    )
}
download_ipeds_group study
python -B code/sources.py check study
python -B code/run.py build
python -B code/run.py check --rebuilt
```

`build` 先核验 331 份来源。`02_document` 和 `03_build` 读取字典、核查恒等式并连接基期、标签和开发样本。`08_vintage_check` 核对汇总量，`28_rebuild_features` 和 `folds` 重建未标准化矩阵与分校折号。`14_recheck` 写入 `work/prediction/independent_raw_check.csv`。`deepening/03_sources`、`04_ledger`、`04b_complete`、`06_demand`、`15_law` 和 `20_activity` 连接扩展数据。入口将 `work/data/` 的 20 个文件与 `data/` 逐字节比较。其他中间连接和核查保留在 `work/`。`--rebuilt` 将这些输入与原预测一起使用。

完成 `build` 后，两项可选核查可独立执行。

```bash
download_ipeds_group notices
python -B code/run.py notices
download_ipeds_group history
python -B code/run.py history --rebuilt
```

`08_availability.py` 重建并比较 `work/data/release_evidence.csv` 和 `rolling_dates.csv`。`20_access.py` 与 `22_crosswalk.py` 对比研究压缩包和内存中的暂定版数据库，写出 `work/prediction/access_*.csv`。历史 `access_sources.csv` 中的路径带 `data/raw/` 前缀，新报告改用相对 `IPEDS_RAW` 的路径。新版下载、网页变化或历史快照不可用均可能阻碍精确重建。摘要不一致时检查停止。请取得相同版本，或使用随附的处理后数据离线复算。不要替换为修订版 `_rv` 记录。

## 5. 样本、变量和时间顺序

- 以 `UNITID,year` 连接美国 50 州和华盛顿特区数据。2013–2021 年目录有 63,917 个校年，同校可重复出现，追踪期可重叠。保留正常办学、授予学位、参加 Title IV 的公立和私立非营利四年制及以上高校（`SECTOR` 1/2），要求设有终身教职制度、F ≥ 50、J、N、S 均为正。人事、入学和财务须独立填报，基期与前一年州别、类型和填报范围一致，财年连续、各满 12 个月且会计制度相同。核查状态标记和恒等式，排除插补，仅在合计唯一确定时补结构零。见 `data/` 下的 `eligibility_by_school.csv`、`sample_flow.csv`、`measurement_audit.csv`、`sis_crosscheck.csv` 和 `source_totals.csv`。
- 11 月 1 日具有教师身份的全职教学人员 F = J + N。J 为已获终身教职 T 加在轨未获终身教职 K。N 包括年度、不足一年和其他合同（多年期或无固定期限）。`share_annual` 与 `share_short` 以 N 为分母，`Q10` 为两项占比之和的 10 倍。人事采用 `EAPCAT/EAPFT`、`FACSTAT/SISTOTL`，全日制本科生和研究生总数 S 取 `EFALEVEL=21, EFTOTLT`。`tuition,state,instruction` 分别为净学杂费、州拨款和教学支出，按当年美元计。`ipeds.py` 映射 F1A/F2 与状态标记。见 `field_dictionary.csv`、`category_dictionary.csv`、`predictor_dictionary.csv`。
- `baseline.parquet` 含 1,300 所高校的 10,537 个合格校年。`cohort.parquet` 加入追踪。以秋季 b 为基期，`100 max(F₂,F₃) ≤ 95 F₀` **且** `100 min(S₂,S₃) ≥ 98 S₀` 时 Y = 1。下标为距 b 的年数。连接和填报范围检查后 278 条结局未知，保持缺失。1,284 校的 10,259 个可判定校年中，254 校的 368 个校年发生事件。回顾分析以学生达标的 4,681 个校年为基础。`F_margin,S_margin` 存的是相对变化。模型只用训练结局计算距门槛的百分点数 f = 95 − 100 Fmax/F 和 s = 100 Smin/S − 98。
- `development.parquet` 采用 2013–2015 年数据。`development_folds.csv` 固定按校互斥的五折分组（`GroupKFold`，种子 631213）。1,200 校的 3,438 条记录中，504 条满足 F 条件，1,908 条满足 S 条件，107 条同时满足。两项达标率的乘积为 8.14%，实际联合发生率为 3.11%。对 b = 2018–2021 的每批预警，预警日为 b+2 年 6 月 30 日，训练采用 2013 至 b−3 年基期中结局已知的记录。变量仅来自 b 和 b−1。4,678 次预警中 142 次缺少标签。评分覆盖 1,203 校、4,536 个校年、174 次事件。全部预警中 96.47% 来自训练期出现过的学校。未出现过的学校有 155 个可评分校年，其中 14 次事件。

## 6. DTRF、方法比较与可选训练

`design.py` 用 log1p、对称增长率、占比和以千美元为单位的反双曲正弦变换构造 38 个基础变量，再按设定加入零至两项合同占比。指定连续变量按训练样本的 0.5 和 99.5 百分位截尾，并用训练统计量标准化。`model_inputs.parquet` 是供 `29_replay_dtrf.py` 使用的独立重建未标准化矩阵。`dtrf.py`、`forests.py` 和 `margins.py` 实现双阈值联合风险森林。`Mabcd` 记录四个开关，1 表示保留。

- A 给树分支增加九项近期变化指标。B 以 Y 和 `clip(0.5 + min(f,s)/10,0,1)` 为共同目标，拟合 500 棵树，叶节点至少 30 条，候选数取特征数的平方根。预测取 Y 输出。
- C 用共同优势比连接两个边际逻辑概率，使联合概率均值匹配训练期事件率。关闭 C 时直接预测联合事件。D 平均 −5、0、+5 个百分点三个门槛的逻辑斜率，再按目标发生率重定截距。正则化参数 C = 0.01。最终概率为 0.75 倍树分支加 0.25 倍逻辑分支。门槛、种子和哈希见 `forecasts.json`。

**该分支可选且计算量大，本轮未重跑。** 下列命令使用随附数据。重建后可给两条命令同时加 `--rebuilt`。不同代码或数据版本应分开保存 `work/training/`，重训程序会校验已完成部分的版本。

```bash
python -B code/run.py train --jobs 1
python -B code/run.py check --trained
```

第一条命令写入 `work/training/`。`04_classics` 按合并折外 Brier 从 `classical.py` 的 52 组配置中选参。`07_validate` 计算含完整模型在内的 16 种消融组合、单分支和联合概率替代算法，并用同一对分支预测计算论文中的五组权重。`24_common_features` 共享 A 后重新选参。`feature_audit` 固定候选变量数。`09_forecast` 在连接标签前生成概率。`10_evaluate`、`11_diagnostics`、`16_candidates` 和 `25_method_intervals` 生成评分、校准、等候选数检验和方法区间。`12_refit` 和 `export_refits` 生成预测与抽样次数。`29_replay_dtrf` 独立重建拟合概率。第二条命令将新增训练结果用于下游核对。未测试跨软硬件重训能否精确一致。

## 7. 图表和关键数值索引

下表中 P = `results/prediction/`，A = `results/analysis/`，G = `results/plot/`。T 为正文表，S 为补充表。每幅图有独立的 `code/figures/fig<number>_*.py` 脚本，补充图编号包含 S 前缀。`code/tables.py` 生成全部表格分块。计算用结果 CSV 的完整精度，仅展示时舍入。例如查询单项结果可执行

```bash
python -B -c "import pandas as pd; d=pd.read_csv('results/analysis/paper_results.csv'); print(d.loc[d.id.eq('II1'), ['spec','n','schools','estimate','lo','hi','holm']])"
```

### 预测与损失差

| 论文 | 数据与代码 | 结果定位与解读 |
|---|---|---|
| T1 | `data/development.parquet`, P `coverage.json`, A `paper_results.csv`, `paper_samples.parquet` | 开发期加 I1、II1、IV2、III2、III1、III5 主分析行。`n` 为校年数，`schools` 为不同高校数。 |
| T2, S1 | P `training_manifest.csv`, `validation.csv`, `issued_*.parquet`, `oot_performance.csv`, `method_intervals.csv`, `11_diagnostics`, `25_method_intervals` | DTRF 合并 Brier 开发期 0.02972827，跨年 0.03674162。筛选 `period=oot`，将 R 和 `R_bonf_*` 乘 100。六项同时比较仅相对 RF 的区间排除零，0.486% [0.029, 0.962]。EBM 的 AUC 为 0.6205。DTRF 分年评分数为 1,143/1,134/1,132/1,127。 |
| T3 | P `validation_predictions.parquet`, `validation.csv`, `method_intervals.csv`, `07_validate` | `M0000`–`M1111`、`tree_only`、`expert_only`、`alt_rate_product`、`alt_symmetric_chain`。单独去掉 A/B/C/D 的 Brier 增量为 0.00007435/0.00002125/0.00005655/0.00000976。相对校准乘积的优势 0.008% [−0.090, 0.107] 为描述性开发期区间。 |
| S2 | P `classics_*`, `shared_features_*`, `fusion_grid.csv`, `fusion_oof.parquet`, `candidate_audit.json`, `04_classics`, `24_common_features`, `feature_audit` | 六类对照，两套参数网格和折外预测。共享 A 后相对 RF 的改善由 0.395% 降到 0.267%。五组混合中的 `w` 为逻辑分支权重。固定七个候选时，去掉 A 增加 0.00003787。 |
| 图 S1, S1 | P `calibration_deciles.csv`, `paired_predictions.parquet`, G `rq1_dtrf_period.csv`, `rq1_precision_recall.csv`, `rq1_calibration.csv`, `rq1_ranking.csv` | 事件率 3.84%，AP 6.20% [4.61, 8.41]，AUC 0.6173 [0.570, 0.663]。固定概率十分组，按校重抽 4,000 次，种子 631213。 |
| 图 1, S3 | P `inference.csv`, `school_bootstrap.npz`, A `I_scores.csv`, `I1`, `10_evaluate`, `inference.py`, `02_metrics` | 主分析 Brier 0.03675458 → 0.03674162，D = 0.00001296（标准误 0.00001736），R = 0.0353%，95% [−0.0572, 0.1257]，90% [−0.0439, 0.1116]。差异 p = 0.4556（S3 为 0.456），Holm 等效 p = 1.80e−22。对数损失改善 0.1733%，p = 0.196，Holm 等效 p = 4.98e−9。 |
| 图 1, 图 S2, S3–S4 | P `annual_and_ebm.csv`, `candidate_count_check.csv`, `candidate_count_predictions.parquet`, A `I_scores.csv`, `16_candidates` | `merged/enrollment100/faculty100` 的 Brier 改善依次为 0.0220/0.0275/0.0516%。在 ±0.5% 下，faculty100 的对数损失未通过等效检验（p = 0.0522）。剔除 2020 后 Brier 改善 −0.0034%。EBM 为 0.1038%，候选数同为 6 和 7 时为 0.0411% 和 0.0549%。 |
| 图 1, S4 | P `refit_replicates.csv`, `refit_summary.csv`, `refit_predictions.parquet`, `refit_samples.parquet`, `12_refit` | 生成器种子为 812000 加重复编号。1–10 更换模型种子（4 次为正），11–209 按校有放回抽样，模型种子 631213（77 次为正）。两个 Parquet 保留 977,702 行成对预测和 258,700 行学校抽样频数。 |

合同比较按 `scenario,UNITID,year` 定位，再筛选 `scorable`。`p0` 不含合同细项，`p1` 含合同信息。Brier 为校年等权平均平方误差。D = B0 − B1，R = D/B0。`R_pct` 和 `improve_pct` 已是百分数。自然对数损失用纳特计。Brier 的 95% 区间使用按校配对重抽 20,000 次，种子 631213。90% 区间和对数损失区间通过反演 `loss0 − loss1 − r × loss0` 均值的聚类检验得到。等效检验取 ±1% 或 ±0.5% 两侧单侧 p 值中较大者。主分析两项检验、三种复核各自的检验族和更广的 Holm 校正见 `inference.adjust`。`school_bootstrap.npz` 仅含五项比较的 D、R 重抽结果。

### 招聘、教学配置与复核

A 中 `paper_results.csv` 含 15 个编号各 4 种设定，按 `id,spec` 或 `role=main` 筛选。`paper_samples.parquet` 另含 `UNITID,year`。`unit`、`comparison0/1`、`g0_estimate/g1_estimate`、`estimate,se,lo,hi` 和 `p,holm,holm44,holm77` 区分单位、组别、效应和校正方式。`source` 对应 `work/analysis/` 中的生成文件，`script` 对应 `code/deepening/` 下的脚本。`30_registry.py` 使用 `all_77.csv` 记录的 13 个检验族，其中学校类型相关检验为 44 项。保留其他检验以复算校正后的 p 值。`stage` 区分预定与探索性分析。除特别说明外按学校聚类计算 CR1，使用自由度 G−1 的 t 分布和双侧 95% 区间。比例以分子分母的协方差反演 Fieller 区间。

| 论文 | 数据与代码 | 结果定位与解读 |
|---|---|---|
| 图 2, S8 | II1–II3, A `paper_ratios.csv`, `05_process`, `23_flow_audit` | 2017–2021 年，2,140 个校年、853 校、216 次事件。按每百名基期 F 计第 1–3 年调整后年均新聘。减员组 5.645，其他学生达标组 8.577。差 −2.932 [−3.472, −2.393]，其中 N −1.819、J −1.114。净减员差 5.886 中少聘差 2.932，余项 2.954，占比 49.82% [41.84, 57.80]。 |
| 图 2, 图 S4, S9 | II5–II6, A `paper_hire_components.csv`, `25_flow_change`, `08_process_follow` | 2018–2021 年相对基期的新聘变化，1,692 个校年、771 校。组差 −1.995，减员组自身 −0.466，区间跨零。N 中年度及更短与其他合同的缺口差为每百名 F 中 −1.645 − (−0.173) = −1.472。 |
| 图 3, S9 | II7, G `rq3_contract_points.csv`, `08_process_follow`, `prepare_data.py` | 三年新聘 N 至少 10 人，127 个减员校年、100 校。偏回归斜率为基期合同占比每高 10 个百分点，新聘占比高 7.126 [5.805, 8.446] 个百分点。 |
| 图 4, S10 | II4, IV1–IV2, G `rq3_paired_rates.csv`, `05_process`, `16_groups`, `18_group_follow` | 两轨基期各至少 10 人。按本轨每百人计，196 个减员校年、153 校，N 12.945 − J 3.802 = 9.143。调整年份后，博士类（卡内基 15–17）差 −6.714，1,968 个校年、786 校，改用 CCBASIC 为 −6.619。私立非营利相对公立差 +4.345，1,972 个校年、787 校，另按 50 个州级簇聚类。 |
| 图 S3, S5 | A `III_*`, `IIIc_*`, `matching.py`, `10_balance`, `11_events`, `21_activity_match`, `26_rebalance` | 见 `*_support.csv`、`*_balance.csv`、`*_pairs.parquet`、`*_weights.parquet`、`III_event_paths.csv` 和 `IIIc_paths.csv`。匹配后减员/对照校年数分别为人员构成 358/1,026、生师比 318/942、学分 163/491。三个主样本加权后最大绝对标准化均差均 < 0.001。 |
| 图 5, S6–S7 | III2–III4, A `III_parts.csv`, `paper_ratios.csv`, `11_events`, `12_mechanisms` | 1,384 个校年、720 校。兼职折算份额增幅差 +3.661 个百分点 [2.583, 4.739]。全职分量取两种替换顺序（2.719、2.882）的均值 2.800，占 76.49% [60.50, 104.81]。兼职分量 0.861。N/F 降幅差 +2.737 个百分点。 |
| 图 6, S6 | III1, III5, A `paper_results.csv`, `11_events`, `22_activity_effects` | 官方 `STUFACR` 每名折算教学人员对应的折算学生数增幅差 +0.649 [0.397, 0.901]，1,260 个校年、684 校。5,381 个学分可比校年中主比较纳入 654 个校年、378 校。+10.320 对数点 [7.719, 12.920] 经 100 × (exp(estimate/100) − 1) 换算为 +10.87%。 |
| 图 S5, S11 | A `influence_values.csv`, `influence_summary.csv`, `audit_estimates.csv`, `audit_memberships.csv`, `audit_ratios.csv`, `31_independent`, `32_identity_check`, `44_influence` | 15 项主分析共逐校删除 10,434 次，固定预测、入选样本与匹配权重。最大绝对偏移出现在 III3，为全样本标准误的 0.615 倍。 |
| S11 | P `independent_raw_check.csv`, `access_*.csv`, `independent_model_check.csv`, `independent_probabilities.parquet`, `reproduction_check.csv`, `independent_inference_check.csv`, `bootstrap_recheck.json` | 源数据核查、历史模型独立复算与原文件比较、配对损失核查。各项检查状态见下文。 |

**招聘。** `SNHCAT/HRTOTLT` 记录符合常设岗位条件的新聘，排除学术休假后返岗和不足九个月的合同。2022 年起还要求在 11 月 1 日工资册上。其他学生达标校年包括仅一个秋季达到减员门槛者。`models.py` 实现年份、地区、公私类型、医学、规模、人员、合同和财务控制，组别水平在合并样本协变量均值处计算。`two_year` 缩短到两年，`strict` 要求学生不降，`large20/large` 要求 F ≥ 100 且各轨 ≥ 20/10，`min20` 要求各轨 ≥ 20。`bounded` 限制两个目标秋季学生数都不超过基期 105%，`two_pre` 取两期基准新聘均值，`twenty` 要求新聘 N 至少 20 人。

**匹配。** 对照两个目标秋季的 F 都高于基期的 95%。要求前一年、基期和两个目标期的指标可观测。在同年同公私类型内，使用倾向对数几率（L2，C = 0.2）、0.25 个标准差的卡钳和标准化欧氏距离，有放回选至多五个最近邻。每个减员校年权重为一，其对照均分该权重。最大绝对标准化均差超过 0.10 时，用惩罚系数 0.0001 做熵平衡，保持层内总权重。以分层固定效应比较 (X₂ + X₃)/2 − X₀。`all_controls` 对全部合格对照重加权，`growth` 纳入实际学生增长，仅用于回顾检查。第 1 年路径为描述性结果。

教学人员含无教师身份者，W 取 `all_FT`，P 取 `PT`。台账字段 `P` 本身表示变化量。折算人数 E = W + P/3，兼职折算份额为 100 P/(3W + P)。秋季生师比采用官方发布口径。7 月至次年 6 月 EFIA 的 `CDACTUA` 与 `CDACTGA` 注册学分连接起始秋季，要求学制一致、仅按学分计量、专业实践博士折算人数为零、学分与折算学生数相符。学季制学分乘 2/3，随后使用 100 ln(学分/E)。

## 8. 已完成的核查与限制

**本轮实际执行**

- `build`、`notices` 和 `history` 只读访问本地原始存档。清单 342 项摘要全部一致。20 个分析输入和两个发布文件与随附数据逐字节一致。独立原始字段核查 346,609 项，差异为零。32 张 Access 表共 7,316,605 对字段值全部一致，其中 6,140,195 对有值，1,176,410 对共同缺失。
- 运行了离线和重建输入两条流程，包括 `check` 与 `check --rebuilt`。`compare.py` 检查覆盖范围、按校分折、配对评分、32 份下游结果表、独立重抽核查和按校重抽数组。默认数值比较使用相对容差 1e−8、绝对容差 1e−10，另对 p 值和抽样结果做检查。独立复算 100,000 对重抽统计量和 20 个得分区间端点，最大差分别为 4.74e−17、2.43e−13。60 项分析的样本键一致，独立数值复算最大差为 5.78e−12。已运行逐校删除和 Fieller 核查。
- 按报告精度对照 `main.tex` 和 `supplementary_material.tex` 的 43 个表格分块（338 行）。直接比较的 2,275 个数值项一致。S2 的 CSV 展开参数名称。S11 给出小于论文上界的误差实值和一致文件的明确数量。2020 年对数损失改善 0.520472…% 在正文舍入为 0.520%，在 S4 为 0.5205%。未改动原值。
- 图 3 偏回归残差的最大差为 1.92e−13，符合浮点计算波动。使用论文环境（Matplotlib 3.11.2 和 Noto Sans SC）时，11 幅重绘 PDF 在 125 dpi 栅格化后与论文图件逐像素一致。分析环境中的 Matplotlib 3.10.3 有轻微渲染差异。与论文的比对在本地完成。随附的 `check` 将数值输出与 `results/` 比较并重新生成图表，无需论文源文件。

**沿用的结果和未核查步骤**

- 未重跑预测训练、调参、方法比较、消融、候选数重拟合、重复训练或模型独立复算。使用这些数值的表格通过读取原有结果与论文核对。S11 的 41 次拟合、43,394 个概率（最大差 2.8011441236e−8）和 307 份逐字节一致的文件属于历史核查。`reproduction_check.csv` 的路径指向当时的核对对象，不代表本次交付文件清单。S2 去掉 A 并固定七个候选的历史诊断仅保留合并评分、各折评分和概率摘要哈希。可选训练代码在以后运行时还会导出 `candidate_dev_predictions.parquet`。
- 已检查下载地址与路径的映射，未测试重新联网下载和从零安装环境。2018、2021 年暂定版快照晚于相应预警日，2019 年快照早于预警日，2020 年直接下载文件无快照日期。文件时间不能证明发布日期。见 `data/vintages.csv`、`rolling_dates.csv` 和 P 中的 `access_sources.csv`。无法保证精确还原预警日填报状态。
