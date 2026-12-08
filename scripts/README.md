# scripts

按用途分三个模块，每个模块有自己的环境、安装脚本和数据脚本。所有命令在项目根目录运行。

| 模块 | 目录 | 做什么 | 环境 | 详细说明 |
|---|---|---|---|---|
| 数据预处理 | `preprocess/` | ENA 检索和元数据、16S / 宏基因组下载和建表、预训练语料和评测集 | oralstream | 第 2 节、`preprocess/README.md` |
| 模型预训练 | `model/` | OralMicro-FM 模型代码、预训练、网格搜索、算嵌入 | oralfm | 第 3 节 |
| 论文复现 | `paper/` | 评测（探针、已有模型对照）、每张图表的计算和画图 | fm-bench（+ fm-mgm、fm-mgm2、fm-waypoint） | 第 4 节、`paper/README.md`、`paper/bench/README.md` |

三个模块按顺序衔接：预处理产出语料和评测集 → 模型预训练产出最终模型 → 论文复现读评测集和最终模型。每个模块也可以单独用：后两个模块从 `ORALFM_SRC` 取前一步的成品（见 1.3 节）。

Python 包 `oralmicro-fm` 在项目根目录的 `package/`（开发版，`pip install -e package/`）：加载最终模型、算嵌入、CLR 基线、线性探针。新的下游评测直接 `import oralmicro_fm` 来写。`scripts/` 里被 grid json 锁了 md5 的文件不改，包里放的是复制件，见 `package/README.md`。

公共文件：`VERSIONS.md`（各环境软件版本）、`common.sh`（安装和下载脚本共用的函数、镜像变量）、`paths.py`（数据目录约定）、`make_test_bundle.sh`（打测试包）。

## 1. 公共说明

### 1.1 安装

```bash
bash scripts/preprocess/install.sh
bash scripts/model/install.sh
bash scripts/paper/install.sh                  # 只装 fm-bench
bash scripts/paper/install.sh mgm mgm2 waypoint # 另装三个已有模型的环境
```

- 默认用 micromamba（自动装到 `~/micromamba`，环境在 `~/micromamba/root/envs/`），即使机器上已有 conda。旧版 conda 求解 bioconda 依赖要 8 GB 以上内存，在 Cloud Studio 4 核 8 G 机器上会被系统杀掉。想用已有 conda 时加 `USE_CONDA=1`。
- 环境已存在时不会重建，只补装 conda-meta 里缺的 conda 包（按包名比，不比版本），再补 pip 包和自检。改了包列表后直接重跑即可。
- 版本固定：所有 install.sh 只从 `VERSIONS.md` 读版本，改版本只改这个文件（格式见文件开头）。model 和 paper 的版本与 LAN 上的实际环境一致，torch 2.14.1 + CUDA 12.6。
- 每个脚本最后做自检（工具版本、import、GPU）。

### 1.2 国内镜像

```bash
export CONDA_MIRROR=https://mirrors.ustc.edu.cn/anaconda/cloud
export PIP_INDEX=https://mirrors.aliyun.com/pypi/simple
export TORCH_INDEX=https://mirrors.nju.edu.cn/pytorch/whl/cu126
export HF_ENDPOINT=https://hf-mirror.com
export GH_PROXY=https://ghfast.top/          # GitHub 加速前缀，可不设
```

实测：清华 conda / pypi 镜像对部分机器返回 403；中科大 pypi 镜像部分文件 403，阿里云正常。

### 1.3 数据来源

- 公开数据直接从原始来源下载：ENA（reads、元数据）、homd.org（eHOMD V16.03，按 md5 校验）、GitHub（MGM、MGM2、waypoint 代码，固定 commit）、HuggingFace（MGM2、Waypoint 权重，固定 revision）。
- 项目自己生成的数据（语料、评测集、最终模型）没有公开地址，从 `ORALFM_SRC` 复制。它可以是：
  - `ORALFM_SRC=oralfm-lan:OralMicro-FM`：rsync 从 LAN 取；
  - `ORALFM_SRC=/root/oralfm_bundle`：本机目录，比如上传后解压的测试包；
  - `ORALFM_SRC=https://...`：HTTP 目录。
- GitHub 或 homd.org 连不上时，脚本也会改从 `ORALFM_SRC` 复制同一版本。
- 每个数据脚本都有 `--test`，只取几个样本或一个小子集，跑通后打印检查结果。去掉 `--test` 就是全量。

## 2. 数据预处理（`preprocess/`）

从 ENA 找口腔样本、整理元数据，下载测序数据并建丰度表，再生成预训练语料和评测集。分三个子目录：`metadata/`（元数据）、`s16/`（16S 扩增子）、`wgs/`（宏基因组）。各脚本的用法和参数见 `preprocess/README.md`。

| 命令 | 做什么 | `--test` |
|---|---|---|
| `bash scripts/preprocess/metadata/download.sh` | 参考库 + ENA 口腔样本总清单（m01）+ 样本 / run / study 元数据（m02），联网约几小时 | 无 |
| `bash scripts/preprocess/s16/build.sh` | 16S 下载 → 质控 → 建属 / 种表 → 推断可变区 | `--test 2`：2 个最小的 16S run，原始数据约 10 MB |
| `bash scripts/preprocess/wgs/build.sh` | 宏基因组下载 → 挑 16S → 去宿主 → 注释 → 合表 | `--test 2`：2 个最小的宏基因组 run，约 10 MB |

需要的已有数据（路径相对项目根目录）：

| 脚本 | 需要的数据 | 缺了怎么办 |
|---|---|---|
| `metadata/download.sh` | 无 | 全部从 ENA 查询生成 |
| `s16/build.sh` | 元数据：`data/external/catalog/oral_catalog.tsv`、`data/preprocess/metadata/run_metadata.tsv`；`--test` 时也可只有测试子集 `data/preprocess/metadata/test/` 下的同名两个文件 | 报错退出；用 `--catalog`、`--run-meta` 指定别的位置 |
| | 参考库：`data/external/ehomd/HOMD_16S_rRNA_RefSeq_V16.03.fasta`、`.qiime.taxonomy`、`ecoli_16S_J01859.fa` | 先从 `ORALFM_SRC` 复制，再从 homd.org / ENA 下载（国内慢且常断，建议直接放好） |
| `wgs/build.sh` | 元数据和参考库：同 `s16/build.sh` | 同上 |
| | 正式模式另需去宿主索引 `data/external/idx/panhuman-1.k31w15.idx`（约 3.3 GB） | 报错退出；用 `wgs/build.sh index` 下载。`--test` 时没有就用人线粒体建小索引 |

产出：丰度表、预训练语料 `data/preprocess/corpus/`（由 `s16/corpus/`、`wgs/corpus/` 生成）、评测集 `data/preprocess/bench*/`。

## 3. 模型预训练（`model/`）

OralMicro-FM 的模型代码和训练、嵌入脚本。

| 文件 | 做什么 |
|---|---|
| `data.py`、`model.py` | 语料读取和编码、模型结构 |
| `c02_pretrain.py` | 预训练一个模型，输出 `runs/<name>/`（`best.pt`、`last.pt`、日志），同名重跑从 `last.pt` 续训 |
| `c03_embed.py` | 用训练好的模型给评测集样本算嵌入，之后由 `paper/bench/probe.py` 评测 |
| `c04_pairs.py` | 找对比学习用的正样本对（只有对比训练需要） |
| `gridsearch/` | 表 S5 两阶段网格搜索（`s05_gridsearch_run.py`），输出 `runs_paper/gs*/` |
| `corpus_subset.py`、`mk_randinit.py` | 切测试用小语料；生成未训练的随机初始化对照 |

`c02_pretrain.py`、`c03_embed.py`、`data.py`、`model.py` 的 md5 锁在论文的 grid json 里，改动后对应图表的脚本会拒绝运行。

数据脚本 `bash scripts/model/download.sh`：

- 全量：从 `ORALFM_SRC` 复制预训练语料 `data/preprocess/corpus/16S_subj_v1/`（242 MB）和最终模型 `models/oralmicro_fm/`（154 MB）。`--no-model` 只取语料。
- `--test 2000`：只取 2,000 个训练 run 的语料子集 `16S_subj_v1_n2000/`（有子集就不需要全量），训练 20 步小模型，再用最终模型给 3 个 run 算嵌入（约 160 MB）。

T4 等 compute capability < 8 的 GPU 不支持 bf16，c02 自动改用 fp16，`model/install.sh` 的自检会显示这一点。

## 4. 论文复现（`paper/`）

每张图表一组冻结脚本（`fNN_*` 是正文图，`sNN_*` 是补充图表）：`_grid.json` 锁定设计，`_run.py` 算数字，`_plot.py` 只读结果画图。评测代码在 `paper/bench/`。详见 `paper/README.md`、`paper/bench/README.md`。

数据脚本 `bash scripts/paper/download.sh`：

- 评测集，从 `ORALFM_SRC` 复制：`data/preprocess/bench/`（`tasks/`、`feat/`、`run_meta_joined.parquet`、`dup_groups.tsv`）；全量另取 `data/preprocess/bench/mgnify_oral_analyses.tsv`、`data/preprocess/bench_mgnify/`、`data/preprocess/bench_wgs/`。
- 已有模型 MGM、MGM2、Waypoint：代码从 GitHub 拉（固定 commit），权重从 HuggingFace 下（固定 revision，校验 md5）。全量约 3 GB。
- `--test`：只取评测集、Waypoint-6m 和 MGM2 small（约 140 MB），复算 site 任务 CLR 探针（应为 0.5987）。
- `--results`：另取已有评测结果 `bench/results`（1.4 GB，画图用）。
- 论文图表还需要最终模型 `models/oralmicro_fm/`，用第 3 节的 `model/download.sh` 取。
- Waypoint 是 HF 受限仓库：先在网页上同意条款，再 `export HF_TOKEN=hf_...`。token 只放在环境变量里，不写进文件。
- NTv3（MGM2 序列输入的对照）不自动下载，许可禁止转发，需要自己在 HF 申请。

## 5. 在 Cloud Studio 上测试

Cloud Studio 连 LAN 很慢，ENA 约 10 KB/s。先在 LAN 打测试包，上传后当 `ORALFM_SRC` 用：

```bash
# LAN
bash scripts/make_test_bundle.sh 2000        # → oralfm_test_bundle.tar（约 210 MB）
# Cloud Studio（root）
mkdir -p /root/oralfm_bundle && tar -xf oralfm_test_bundle.tar -C /root/oralfm_bundle
export ORALFM_SRC=/root/oralfm_bundle        # 再加上 1.2 节的镜像变量
mkdir -p data/preprocess/metadata && cp -r /root/oralfm_bundle/data/preprocess/metadata/test data/preprocess/metadata/
bash scripts/preprocess/install.sh && bash scripts/preprocess/s16/build.sh --test 2
bash scripts/model/install.sh      && bash scripts/model/download.sh --test 2000
bash scripts/paper/install.sh      && HF_TOKEN=hf_... bash scripts/paper/download.sh --test
```

测试包里有：语料子集 `16S_subj_v1_n2000`、preprocess 测试用的元数据子集 `data/preprocess/metadata/test/`、最终模型 `models/oralmicro_fm`、评测集任务表和特征、eHOMD、MGM2 代码。没有原始 fastq、HF 权重、token 和 NTv3。参考库、语料、模型和评测集会自动从 `ORALFM_SRC` 复制；元数据子集要像上面那样手动拷一次。
