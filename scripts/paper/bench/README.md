# paper/bench

评测已有的微生物组基础模型（MGM、Waypoint、MGM2）在口腔任务上的表现，并说明它们的不足（论文图 1，任务清单中的 A 部分）。

**主评测用 MGnify 自己处理的 SSU 属水平丰度表**（ENA 中的口腔 16S run，MGnify 已有分析），这样读者不需要先了解我们的预处理。MGnify 表只用于评测，不用于训练。我们自己的 16S 表（preprocess 模块输出）留到 B 部分作对照。

分五步：
- **A1** 建评测集：任务规则沿用我们自己表上的 OralMicro-Bench v0，纳入标准改为：分类任务只保留有 ≥100 个 run、出现在 ≥3 个 study 的类别，剩下 ≥2 类且 ≥3 个 study 才纳入；年龄要 ≥300 个 run、≥3 个 study。MGnify 上纳入 perio、caries、site（去掉只有 2 个 study 的 buccal_mucosa，剩 4 类）、sex、age 五个任务；其他疾病任务的 case/control study 太少，见 04 notebook。
- **A2** 经典基线：CLR 属丰度 + 逻辑回归，相对丰度 + 随机森林 / XGBoost。
- **A3** 已有模型：冻结嵌入 + 线性探针，以及全量微调。
- **A4** 不足：任务覆盖、只到属、流程版本混杂、词表覆盖、批次信号、学习曲线、与预训练数据的重叠。
- **A5** 汇总成表和图。

**稳定性和可复现**：
- 探针在 5 个按 study 分组的划分上跑（`fold_grp` 用种子 20261029，`fold_grp1..4` 用种子 +1..+4），报告均值 ± 标准差；另报告 `grp` 划分上按 study 重抽样的 95% 置信区间。
- 微调只在固定的 `grp` 划分上跑一次（耗时原因）。
- 计算全部在脚本里完成；`notebooks/` 中的 4 个 notebook 只读取脚本输出，做检查和画图，在所有计算步骤之后执行一次，连同输出一起保存。环境快照和模型权重 md5 在 `notebooks/env/`。

## 1. 环境和目录

- 代码就是本文件夹 `scripts/paper/bench/`，在该目录下执行。
- 输入数据（任务表、特征）由 `paths.bench_data` 决定：`BENCH_DIR` 以 `/bench` 结尾时读 `data/preprocess/bench/`，`/bench/<名字>` 读 `data/preprocess/bench_<名字>/`。嵌入、结果、日志写在 `BENCH_DIR` 下的 `emb/`、`results/`、`logs/`。
  - MGnify 主评测：`BENCH_DIR=~/OralMicro-FM/bench/mgnify`（`run_mgnify_bench.sh` 默认值）。
  - 我们自己的表（B 部分对照）：不设 `BENCH_DIR`，默认 `~/OralMicro-FM/bench`。
- `ORALFM_HOME`（默认 `~/OralMicro-FM`）下要有 `data/preprocess/bench/mgnify_oral_analyses.tsv` 和 `data/preprocess/metadata/{run,sample,region_inferred}_metadata.tsv`。
- 模型在 `$ORALFM_HOME/models/external/`：`MGM/`、`MGM2/`、`waypoint/`（代码，固定 commit）、`MGM2_hf/`（权重和 fallback 嵌入）、`Waypoint_hf/Waypoint-{6m,45m,170m}/`。MGM 权重随 `microformer-mgm` 包安装。版本和 md5 在 `notebooks/env/models.tsv`。

四个 conda 环境，每个脚本开头注明用哪个：

| 环境 | 用途 |
|---|---|
| `fm-bench` | numpy、pandas、scikit-learn、xgboost；建任务、建特征、探针、汇总 |
| `fm-mgm` | MGM（`microformer-mgm` 包，GPT-2） |
| `fm-waypoint` | Waypoint（`waypoint-bio` 包，transformers `trust_remote_code`） |
| `fm-mgm2` | MGM2 官方代码 |

安装：`bash scripts/paper/install.sh mgm mgm2 waypoint`（版本取自 `scripts/VERSIONS.md`）。下载评测集和模型：`bash scripts/paper/download.sh`，测试用 `--test`。见 `scripts/README.md`。

`fm-bench` 另装了 ipykernel、nbconvert、matplotlib，用来执行 notebook。环境快照：`notebooks/freeze_env.sh`。

`benchlib.py` 是公共函数（路径、任务列表、读 run 列表和计数矩阵、保存嵌入），只依赖 numpy/pandas，所有环境都能 import。环境变量 `BENCH_FEAT`、`BENCH_EMB`、`BENCH_RES` 可以单独换掉特征、嵌入、结果目录，已归档的 `archive_scripts/scripts_20261128/b_existing_models/ours_tables/run_mgnify_ctrl.sh` 就是这样复用嵌入脚本的。

## 2. 执行顺序

在本文件夹下依次执行。每一步会先检查上一步的输出，缺了就报错退出；中断后重跑同一条命令即可，已完成的探针和微调结果会跳过。各步的总日志是 `B/logs/mgnify_bench.log`。

```
bash run_mgnify_bench.sh data
```
下载 MGnify SSU 属表（需要联网，已下载的 study 会跳过），然后建任务、属特征和稀疏化版本。跑完后看 `B/logs/build_tasks.log`，末尾的表格列出每个任务是否纳入（`included`）。

```
bash run_mgnify_bench.sh embed
```
用 GPU 计算 MGM、Waypoint（6m / 45m / 170m）、MGM2（small / medium / large / xlarge）的嵌入，日志末尾打印嵌入文件数。

```
bash run_mgnify_bench.sh probe
bash run_mgnify_bench.sh finetune
```
`probe` 在 CPU 上跑基线和冻结嵌入探针（`grp`、`grp1..4`、`rand` 划分）、学习曲线和技术信息探针，结果在 `B/results/probe/`。`finetune` 在 GPU 上微调 8 个模型（`grp` 划分），结果在 `B/results/ft/`。两步互不依赖，可以同时在两个终端里跑。

```
bash run_mgnify_bench.sh summary
```
两步都完成后运行：`a4_extra.py`、`summarize.py --ci`、`report_tables.py`，输出 `B/results/all_scores.tsv` 和 `B/results/report_tables.md`。

```
bash notebooks/run_notebooks.sh
```
最后执行 4 个 notebook（只读结果、画图），输出保存在 notebook 里。也可以只跑其中几个，如 `bash notebooks/run_notebooks.sh 03 04`。

`bash run_mgnify_bench.sh all` 按上面的顺序一次跑完全部计算步骤（不含 notebook）。

## 3. 脚本说明

下文 `B` = `BENCH_DIR`，`H` = `ORALFM_HOME`，`B/data/` 指 `paths.bench_data(B)`，即 `H/data/preprocess/bench/` 或 `bench_<名字>/`（见第 1 节）。

### 3.1 A1 评测集和特征

**mg_fetch_tax.py** `BENCH_DIR=~/OralMicro-FM/bench/mgnify python mg_fetch_tax.py [candidates|fetch|join|all]`（fm-bench，MGnify 主评测）
- 功能：`candidates` 取 MGnify 口腔扩增子分析和 ENA run / 样本元数据的交集，去掉 QC 不通过和没有标签的 run；`fetch` 按 MGnify study 下载每个流程版本的 SSU 分类表（可断点续传）；`join` 每个 run 只留最新流程版本，注释到的 reads ≥1000 才保留。
- 输入：`H/data/preprocess/bench/mgnify_oral_analyses.tsv`、`H/data/preprocess/metadata/{run,sample}_metadata.tsv`、MGnify API。
- 输出：`B/data/mgnify/candidates.tsv`、`tax_long.tsv`（run、流程版本、谱系、计数）、`fetch.log`、`fetch.done`；`B/data/run_meta_joined.parquet`（build_tasks.py 的输入，多一列 `pipeline`）。

**build_tasks.py** `python build_tasks.py`（fm-bench）
- 功能：定义 9 个任务，每个样本只留一个 run、每个受试者只留一个样本，每个 study 每类封顶，生成按 study 分组的 5 折和随机 5 折。`fold_grp` 用种子 20261029，是固定的主划分；`fold_grp1..4` 用种子 +1..+4，只用于探针的多划分均值 ± 标准差。study 少于 5 个的任务每个 study 一折。
- 输入：`B/data/run_meta_joined.parquet`。
- 输出：`B/data/tasks/{task}.tsv`（run、study、y、fold_grp、fold_grp1..4、fold_rand 等）、`summary.tsv`、`all_runs.txt`。
- 纳入时先去掉不达标的类别，被去掉的类别在 `summary.tsv` 的 classes 列中标为 `dropped`。
- 纳入标准可用环境变量调低，只用于小数据测试：`BENCH_MIN_CLS`（每类最少 run 数，默认 100）、`BENCH_MIN_REG`（年龄任务最少 run 数，默认 300）。没有任务通过时报错退出。

**rarefy.py** `python rarefy.py`（fm-bench）
- 功能：把每个 run 抽平到 1000 条 reads，所有模型用同一次抽样，用于检验测序深度的影响（A4-6）。
- 输入：`B/data/feat/{genus,species}_counts.npz`。
- 输出：`B/data/feat/{genus,species}_counts_r1k.npz`。

**mgm2_label_test.py**（已归档到 `archive_scripts/scripts_20261128/b_existing_models/dev/`）`python archive_scripts/scripts_20261128/b_existing_models/dev/mgm2_label_test.py`（fm-mgm2）
- 功能：比较几种物种名写法（只写种名、完整 HOMD 谱系、去掉界的谱系、对齐 MGM2 自己的属名）在 MGM2 词表中的命中率，选出 MGM2 的输入格式。
- 输入：16S 表 `species_counts.tsv.gz`、eHOMD 分类文件、MGM2 的 fallback 嵌入。
- 输出：`~/OralMicro-FM/fm_smoke/labels/labels.tsv`（embed_mgm2.py 的输入），屏幕打印覆盖率。

### 3.2 嵌入（GPU）

每个脚本的变体：`base` 原始计数，`r1k` 抽平到 1000 reads，`pres` 只看有无，`syn` 把改名的属映射回旧名（A4-2 对照）。

**embed_mgm.py** `python embed_mgm.py [base r1k pres syn]`（fm-mgm）
- 功能：属表 → MGM 词元（按 MGM 的 z 分数排序）→ 最后一层隐藏状态，取平均和最后一个词元两种池化。
- 输入：`B/data/feat/` 的属计数和谱系。
- 输出：`B/emb/mgm_{变体}_{mean,last}.npy`；`B/results/coverage_mgm.tsv`（读数在词表中的比例）。

**embed_waypoint.py** `python embed_waypoint.py [base r1k pres syn]`（fm-waypoint）
- 功能：属表 → Waypoint 词元（属不在词表时退到科 / 目 / 纲 / 门）→ 6m、45m、170m 三个模型的嵌入。
- 输入：`B/data/feat/` 的属计数和谱系；`models/external/Waypoint_hf/`。
- 输出：`B/emb/wp{6m,45m,170m}_{变体}_{last,mean}.npy`；`B/results/coverage_waypoint.tsv`。

**wp_tokens.py**（被 finetune.py 调用）
- 功能：属表 → Waypoint 词元序列，映射规则和 embed_waypoint.py 相同（两边手工保持一致）。

**embed_mgm2.py** `python embed_mgm2.py csv base r1k pres`，然后 `python embed_mgm2.py collect`（fm-bench）
- 功能：第一步把种表（MGnify 主评测没有种表，用属表，标签由属谱系拼成）改写成 MGM2 要求的 CSV（行是谱系，列是 run）；中间由 `run_mgnify_bench.sh embed` 调用 MGM2 官方代码建数据集、提取 small / medium / large / xlarge 四个模型的嵌入；最后 `collect` 把 h5 结果按 run 顺序整理成 npy。
- 输入：`B/data/feat/` 的种计数；`fm_smoke/labels/labels.tsv`。
- 输出：`B/data/mgm2/{变体}.csv`；`B/emb/mgm2_{size}_{变体}_{cls,mean_pool}.npy`。
- 注意：MGM2 的 NTv3 序列编码器在 HF 上需要授权，本次没有使用，只能走分类谱系 fallback，对 MGM2 不利。

### 3.3 A2 / A3 探针和微调

**probe.py** `python probe.py --feats F1,F2 --learner lr --splits grp,rand,loso [--tasks perio,site] [--fracs 0.05,0.1 --seeds 3] --jobs 20`（fm-bench）
- 功能：冻结特征上的评测，A2 基线和 A3 线性探针都用它。特征写法：`clr:genus:base`（CLR 变换的属计数）、`ra:species:r1k`（相对丰度）、`emb:wp45m_base_last`（`B/emb/` 下的嵌入）。学习器：`lr`（逻辑回归 / 岭回归，内层分组交叉验证调 C）、`rf`、`xgb`。划分：`grp` 按 study 分组 5 折（主指标），`grp1`..`grp4` 换种子的分组划分，`rand` 随机 5 折，`loso` 留一 study（只做疾病任务）。`--fracs` 只用部分训练样本，做学习曲线（A4-7）。
- 输入：`B/data/tasks/`、`B/data/feat/`、`B/emb/`。
- 输出：`B/results/probe/<特征>__<学习器>__<任务>__<划分>.json` 和 `.oof.npy`。已有结果会跳过。

**finetune.py** `python finetune.py --model mgm|wp6m|wp45m|wp170m|mgm2small|... --tasks perio,caries --split grp`（在模型自己的环境里运行）
- 功能：全量微调，所有模型用同一套配方：主干 lr 5e-5、分类头 lr 1e-3、AdamW、5% 预热后线性衰减、bf16、batch 32、最多 10 轮、验证集损失 2 轮不降就停。验证集取训练 study 的 15%。
- 输入：`B/data/tasks/`、`B/data/feat/`、`models/external/`。
- 输出：`B/results/ft/<模型>__<任务>__<划分>.oof.npy` 和 `.json`。指标由 summarize.py 计算。

### 3.4 A4 不足验证

**tech_probe.py** `python tech_probe.py emb:wp45m_base_last,clr:genus:base,...`（fm-bench）
- 功能：检验每种表示里有多少技术 / 批次信息（A4-5）：用它预测 study（最大的 30 个）、测序平台、扩增区段，MGnify 主评测还预测 MGnify 流程版本，并以同一批样本的部位预测作参照。
- 输入：site 任务的样本、`B/data/feat/`、`B/emb/`。
- 输出：`B/results/tech/<特征>.json`。

**a4_extra.py** `python a4_extra.py`（fm-bench）
- 功能：A4-3 统计同一个属内效应方向相反的种（说明只到属会丢信息）；A4-4 检验能否从嵌入中回归出各属的丰度（说明排名编码有没有丢丰度）。
- 输入：`B/data/tasks/`、`B/data/feat/`、`B/emb/`。
- 输出：`B/results/a4_extra.md`、`a4_3_species_z.tsv`。MGnify 主评测没有种表，跳过 A4-3。

### 3.5 A5 汇总

**summarize.py** `python summarize.py [--ci]`（fm-bench）
- 功能：收集所有探针、微调、技术探针结果，用同一套指标代码计算微调的分数；有多个分组划分时算探针的均值 ± 标准差；`--ci` 时在 `grp` 划分上按 study 重抽样 300 次给出 95% 置信区间。
- 输入：`B/results/{probe,ft,tech}/`。
- 输出：`B/results/summary.md`、`all_scores.tsv`、`seeds.tsv`、`ci_grp.tsv`。

**report_tables.py** `python report_tables.py`（fm-bench）
- 功能：从总分表和学习曲线结果生成论文用的表 T1–T5。
- 输入：`B/results/all_scores.tsv`、`B/results/probe/` 中的学习曲线结果。
- 输出：`B/results/report_tables.md`。

## 5. dev/（已归档）

冒烟测试和一次性试验，不属于主流程，2026-11-28 整理时移到 `archive_scripts/scripts_20261128/b_existing_models/dev/`（mgm2_label_test.py 的作用见 3.1）。
- `smoke_mgm.py`：加载 MGM 做一次前向传播，检查损失和嵌入是否正常。
- `smoke_mgm2.sh`：用 20 个 run 的种表跑通 MGM2 的建数据集和四个大小的嵌入提取。
- `mgm2_label_embed.sh`：同样 20 个 run，比较两种标签写法下 MGM2 嵌入的差别。
- `make_notebooks.py`：最初生成 4 个 notebook 的脚本，已停用（notebook 现在是源文件），只作记录。

## 6. notebooks/

| notebook | 内容 | 需要先跑的步骤 |
|---|---|---|
| `01_data` | 候选 run、MGnify 表下载结果、任务大小和 study 构成、划分检查（每个 study 只在一个 fold） | data |
| `02_embed_finetune` | 环境和模型版本、流程日志、每个嵌入的检查（行数、NaN、全零行）、词表覆盖、微调验证损失曲线 | embed（微调部分可选） |
| `03_results` | 探针均值 ± 标准差、微调与探针对比（置信区间）、分组与随机划分的差距、输入变体、学习曲线、技术信息探针 | summary |
| `04_mgnify_gaps` | MGnify 表在口腔任务上的覆盖：任务覆盖、疾病标签、流程版本混杂、分类分辨率、词表覆盖、与预训练数据重叠、同一批 run 两种输入的配对比较 | data（技术探针部分要 probe） |

4 个 `.ipynb` 就是源文件，要改就直接改 notebook。`run_notebooks.sh` 先运行 `freeze_env.sh` 保存环境快照，再用新 kernel 从头到尾执行每个 notebook，输出（表格、内嵌 PNG 图）保存在 notebook 里，覆盖上一次的输出。执行失败会打印 FAILED 和出错的几行。

notebook 里不做训练和拟合，只读 `B/data/tasks`、`B/emb`、`B/results` 下的文件。上表"需要先跑的步骤"列出各 notebook 依赖的输出；中途想检查也可以提前跑单个 notebook，缺少的部分会打印提示，不会报错。

执行后的 notebook 自带全部输出，用 Jupyter 或 VS Code 打开即可查看，不需要原始数据。04 的配对比较一节读 `bench/mgnify_ctrl/results/paired.tsv` 和 `bench/results/leakage_mgnify.tsv`（旧流程的结果，脚本在 `archive_scripts/scripts_20261128/b_existing_models/ours_tables/`）。

## 7. 已知问题

- `archive_scripts/scripts_20261128/b_existing_models/ours_tables/` 里的脚本仍按旧的平铺目录写路径，重跑前要改路径。
- 结果和结论见 `自用/3_A部分运行记录.md`。
