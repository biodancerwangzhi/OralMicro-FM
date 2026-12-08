# preprocess

从 ENA 下载人类口腔 16S 扩增子和宏基因组数据，边下载边计算，得到属 / 种丰度表。所有命令在项目根目录运行。

## 1. 安装

```bash
bash scripts/preprocess/install.sh                  # 建环境 oralstream（vsearch、sra-tools、deacon、bbmap 等）
```

脚本默认自动装 micromamba（`~/micromamba`）建环境，内存占用小；想用已有 conda 时加 `USE_CONDA=1`。国内机器先设镜像，变量说明见 `scripts/common.sh`：

```bash
export CONDA_MIRROR=https://mirrors.ustc.edu.cn/anaconda/cloud PIP_INDEX=https://mirrors.ustc.edu.cn/pypi/simple
```

## 2. 下载数据（按三大域）

所有命令都在项目根目录运行，先完成第 1 节安装。三个域共用一个环境 `oralstream`，参考库（eHOMD V16.03、大肠杆菌 16S）只在 `metadata/` 下一次，供 16S 和 WGS 共用。

### 2.1 元数据（`scripts/preprocess/metadata/`）

```bash
bash scripts/preprocess/metadata/download.sh         # 参考库 + ENA 口腔样本总清单（m01）+ 元数据（m02），约几小时
bash scripts/preprocess/metadata/download.sh refs    # 只下参考库（eHOMD、大肠杆菌 16S）
```

- 参考库：`eHOMD V16.03`（16S 注释）和 `ecoli_16S_J01859.fa`（推断测序区段），写 `data/external/ehomd/`。
- 正式模式：`m01_build_oral_catalog.py` 建口腔样本总清单（ENA 检索，约 2 小时）→ `data/external/catalog/oral_catalog.tsv`；`m02_fetch_metadata.py` 取样本 / run / study 元数据 → `data/external/metadata_raw/`。
- 元数据标准化与标签（m03–m08，见第 3 节）在该目录下运行。

### 2.2 16S 扩增子（`scripts/preprocess/s16/`）

```bash
bash scripts/preprocess/s16/build.sh --test 2    # 测试：取最小 2 个 16S run 走完整流程
bash scripts/preprocess/s16/build.sh             # 正式：完整 16S 流程
```

- 测试模式：从公开口腔项目（默认 PRJNA731147）里取最小的 N 个 Illumina run → `s01` 下载 + 质控 → `s02` 建属 / 种表 → `s03` 推断可变区。结果在 `work/test/`。
- 正式模式：全量 16S，`s01` 边下载边处理，`s02` 建表。
- 元数据是输入，`s16/build.sh` 和 `wgs/build.sh` 只读、不生成，也不查 ENA。需要两个文件：
  - run 清单 `oral_catalog.tsv`（`s01` 从中取下载地址、碱基数等）；
  - run 表 `run_metadata.tsv`（只用 keep=1 的 run，和正式流程的筛选一致）。
- 默认路径（相对项目根目录），按顺序找：
  1. 全量：`data/external/catalog/oral_catalog.tsv` 和 `data/preprocess/metadata/run_metadata.tsv`（由 `metadata/` 模块生成，见第 3.1 节）；
  2. 测试子集（仅 `--test`）：`data/preprocess/metadata/test/oral_catalog.tsv` 和 `run_metadata.tsv`。由 `scripts/make_test_bundle.sh` 生成，打进测试包，只含两个默认测试项目（PRJNA731147、PRJDB38089），约 64 KB。
- 放在别处时用 `--catalog 文件 --run-meta 文件` 指定。找不到文件就报错退出。
- 参考库（eHOMD、大肠杆菌 16S）是处理数据的输入，缺了会自动下载（`ORALFM_SRC` 里有就先从那里复制）。
- 辅助脚本：`screen_16s.py`（run 质控）、`sample_region.py`（抽 run 测区段）、`trim_primers.py`（切引物 / 接头）、`ab_s16.py`（丰度与标签对照）、`bench_methods.py`（建表方法比较）、`whitelist.py`（16S 种级白名单）、`test_bbduk_first.py`（WGS 里先 bbduk 再 deacon 的对照）。
- `s16/ops/`：本地 / 云主机上的编排脚本（`aws_start.sh`、`lightsail_start.sh`、`export_batch.sh`、`pull_batches.py` 等）。

### 2.3 宏基因组（`scripts/preprocess/wgs/`）

```bash
bash scripts/preprocess/wgs/build.sh --test 2    # 测试：取最小 2 个 WGS run 走完整流程
bash scripts/preprocess/wgs/build.sh             # 正式：完整 WGS 流程
```

- 测试模式：从 WGS 项目（默认 PRJDB38089）里取最小的 N 个 run（元数据来源同 2.2） → `s01` 下载 → 挑 16S reads → 去宿主（默认用人线粒体 `J01415.2` 建小索引；正式用完整去宿主索引 `data/external/idx/panhuman-1.k31w15.idx`）→ `w01` 合表。
- 正式模式：全量 WGS（元数据同 2.2，另需完整去宿主索引；索引单独下：`bash scripts/preprocess/wgs/build.sh index`，约 3.3 GB）。
- `wgs/func/`：功能谱管线（`b1sra_dl.sh` 下载 SRA，`func_pipeline.py` 跑 HUMAnN，`func_merge.py` 合表，`func/ops/` 为服务器上的进度 / 拉取脚本）。
- `wgs/corpus/`：`c01_wgs_testset.py` 把 WGS 16S 计数并进 16S 语料，生成 `data/preprocess/corpus/WGS_985_test/`。

## 3. 完整流程

每个脚本的全部参数用 `--help` 查看。三步都做时，先跑元数据（1），再跑 16S（2）或 WGS（3）。

### 3.1 元数据和样本标签（`scripts/preprocess/metadata/`）

```bash
python scripts/preprocess/metadata/m01_build_oral_catalog.py all     # ENA 口腔样本总清单（约 2 小时）
python scripts/preprocess/metadata/m02_fetch_metadata.py all         # 样本 / run / study 元数据（约几小时）
python scripts/preprocess/metadata/m03_standardize_metadata.py       # 标准化成固定列（sample_metadata / run_metadata / study_info）
python scripts/preprocess/metadata/m04_extract_study_info.py         # 从 study 元数据里抽补充信息
python scripts/preprocess/metadata/m05_label_samples.py              # 抽样标签（疾病 / 部位等）
python scripts/preprocess/metadata/m06_build_sample_metadata.py      # 汇总样本元数据
python scripts/preprocess/metadata/m07_label_from_papers.py          # 从论文里抽标签（PMC 缓存）
python scripts/preprocess/metadata/m08_spot_check.py                 # 标签抽查
```

输出：`data/external/metadata_raw/`（原始）、`data/preprocess/metadata/`（标准化，m03–m08 都读这里）。

### 3.2 16S 扩增子（`scripts/preprocess/s16/`）

```bash
python scripts/preprocess/s16/s01_stream_pipeline.py prepare --type 16S --catalog data/external/catalog/oral_catalog.tsv
python scripts/preprocess/s16/s01_stream_pipeline.py run --out /data/w16 --type 16S --dl-workers 8 --proc-workers 2
python scripts/preprocess/s16/s02_build_tables.py build --out /data/w16 --bin $BIN
```

- s01：ENA / S3 下载 → fastp + vsearch 质控 → 去重 → 出 `OUT/16S/<run>.derep.fa.gz`，状态写 `OUT/state.sqlite`（可断点续跑）。
- s02：属 / 种丰度表，建表时补切引物 / 接头（`trim_primers.py` 注释里有说明）。
- s03 推断可变区；`s16/corpus/c01_build_corpus.py` 从种表建预训练语料 `data/preprocess/corpus/16S_v1/`。

### 3.3 宏基因组（`scripts/preprocess/wgs/`）

```bash
python scripts/preprocess/s16/s01_stream_pipeline.py run --out /data/wgs --type WGS --wgs-stop s16 --deacon-index data/external/idx/panhuman-1.k31w15.idx
python scripts/preprocess/wgs/w01_merge_wgs16s.py --out /data/wgs
```

- s01：下载 → bbduk 挑 16S reads → deacon 去宿主 → vsearch 比对 eHOMD → `OUT/WGS16S/<run>.s16.tsv`（种 / 属计数）。
- w01：把 WGS 的种 / 属计数并进 16S 表；w02 为重分类对照。
- `wgs/func/`：HUMAnN 功能谱（需要 chocophlan / utility_mapping 库和 MetaPhlAn 物种谱）。
