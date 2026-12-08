# 软件版本

各 install.sh 从本文件读版本（`common.sh` 的 `load_versions`）。改版本只改这里，不用改脚本。

表格格式规则（脚本按它解析）：

- 每个 `## preprocess`、`## model`、`## paper` 小节的第一个表是安装清单，三列：包、版本、安装方式。
- `## paper` 小节的第二个表是四个环境各自的 pip 包，每个环境一列，“–”表示不装；版本后加“（--no-deps）”表示单独用 `pip install --no-deps` 装。
- 安装方式：`conda`（conda-forge + bioconda）、`pip`、`torch`（从 `TORCH_INDEX` 装，版本里的 `+cu126` 由源决定）。
- 版本写“不固定”表示装当时的最新版。一格里可以用“、”写多个包，它们共用同一版本和安装方式。
- 临时换 torch 版本可以设环境变量 `TORCH=...`，不必改本文件。

## preprocess（环境 oralstream，`preprocess/install.sh`）

| 包 | 版本 | 安装方式 |
|---|---|---|
| python | 3.12 | conda |
| vsearch | 2.32.0 | conda |
| sra-tools | 3.4.1 | conda |
| deacon | 0.18.0 | conda |
| sylph | 1.0.0 | conda |
| pigz | 2.8 | conda |
| bbmap | 40.05 | conda |
| requests、numpy、scipy、pandas、openpyxl、curl | 不固定 | conda |

## model（环境 oralfm，`model/install.sh`）

版本与 LAN 上的 fm-bench 环境一致。

| 包 | 版本 | 安装方式 |
|---|---|---|
| python | 3.11.18 | conda |
| pip | 不固定 | conda |
| torch | 2.14.1+cu126 | torch |
| numpy | 2.4.6 | pip |
| pandas | 3.1.0 | pip |
| scipy | 1.17.1 | pip |
| scikit-learn | 1.9.1 | pip |

torch 自带的 CUDA 运行库（pip 随 torch 安装）：nvidia-cuda-runtime-cu12 12.6.77、nvidia-cublas-cu12 12.6.4.1、nvidia-cudnn-cu12 9.10.2.21、triton 3.8.0。机器上的 NVIDIA 驱动需支持 CUDA 12.6。没有 GPU 时用 `TORCH_INDEX=https://download.pytorch.org/whl/cpu` 改装 2.14.1+cpu。

## paper（`paper/install.sh`）

四个环境（fm-bench、fm-mgm、fm-mgm2、fm-waypoint）共用下面的基础清单：

| 包 | 版本 | 安装方式 |
|---|---|---|
| python | 3.11.18 | conda |
| pip | 不固定 | conda |
| torch | 2.14.1+cu126 | torch |

每个环境的 pip 包按下表安装（来自 LAN 上实际环境的 `conda env export`，即 `paper/bench/notebooks/env/*.lock.yml`）。“–”表示该环境不装这个包。每个环境的包数：fm-bench 78、fm-mgm 61、fm-mgm2 30、fm-waypoint 88。

torch 及其 CUDA 运行库（nvidia-*-cu12、cuda-*、triton）不在表里，由上面的 torch 行从 `TORCH_INDEX` 安装，pip 自动配齐。标“（--no-deps）”的包单独用 `pip install --no-deps` 装，避免它们改动表里其他包的版本。

| 包 | fm-bench | fm-mgm | fm-mgm2 | fm-waypoint |
|---|---|---|---|---|
| accelerate | – | 0.34.2 | – | 1.15.0 |
| aiohappyeyeballs | – | 2.7.1 | 2.7.1 | 2.7.1 |
| aiohttp | – | 3.14.5 | 3.14.5 | 3.14.5 |
| aiosignal | – | 1.4.0 | 1.4.0 | 1.4.0 |
| annotated-doc | – | 0.0.5 | – | 0.0.5 |
| anyio | – | 4.15.1 | – | 4.15.1 |
| asttokens | 3.0.2 | – | – | 3.0.2 |
| attrs | 26.1.0 | 26.1.0 | 26.1.0 | 26.1.0 |
| beautifulsoup4 | 4.15.0 | – | – | – |
| bleach | 6.4.0 | – | – | – |
| certifi | – | 2026.10.23 | – | – |
| charset-normalizer | – | 3.5.2 | – | – |
| click | – | 8.5.0 | – | 8.5.0 |
| cloudpickle | 3.1.2 | 3.1.2 | – | 3.1.2 |
| comm | 0.2.3 | – | – | 0.2.3 |
| contourpy | 1.3.3 | – | – | – |
| cycler | 0.12.1 | – | – | – |
| datasets | – | – | – | 5.1.0 |
| debugpy | 1.8.22 | – | – | 1.8.22 |
| defusedxml | 0.7.1 | – | – | – |
| dill | – | – | – | 0.4.1 |
| executing | 2.3.0 | – | – | 2.3.0 |
| fastjsonschema | 2.22.2 | – | – | 2.22.2 |
| filelock | 4.2.4 | 4.2.4 | 4.2.4 | 4.2.4 |
| fonttools | 4.68.0 | – | – | – |
| formulaic | 1.2.2 | – | – | – |
| frozenlist | – | 1.8.0 | 1.8.0 | 1.8.0 |
| fsspec | 2026.9.0 | 2026.9.0 | 2026.9.0 | 2026.7.0 |
| h11 | – | 0.16.0 | – | 0.16.0 |
| h5py | 3.16.0 | – | 3.16.0 | – |
| hf-xet | – | 1.7.0 | – | 1.7.0 |
| httpcore2 | – | 2.16.0 | – | 2.16.0 |
| httpx2 | – | 2.16.0 | – | 2.16.0 |
| huggingface-hub | – | 0.36.2 | – | 2.3.0 |
| idna | – | 3.20 | 3.20 | 3.20 |
| interface-meta | 2.0.1 | – | – | – |
| ipykernel | 7.4.0 | – | – | 7.4.0 |
| ipython | 9.17.1 | – | – | 9.17.1 |
| ipython-pygments-lexers | 1.1.1 | – | – | 1.1.1 |
| jedi | 0.20.1 | – | – | 0.20.1 |
| jinja2 | 3.1.6 | 3.1.6 | 3.1.6 | 3.1.6 |
| joblib | 1.6.0 | 1.6.0 | – | 1.6.0 |
| jsonschema | 4.26.0 | – | – | 4.26.0 |
| jsonschema-specifications | 2025.9.1 | – | – | 2025.9.1 |
| jupyter-client | 8.10.0 | – | – | 8.10.0 |
| jupyter-core | 5.9.1 | – | – | 5.9.1 |
| jupyterlab-pygments | 0.3.0 | – | – | – |
| kiwisolver | 1.5.1 | – | – | – |
| lightning-utilities | – | 0.15.3 | 0.15.3 | – |
| markdown-it-py | – | 4.2.0 | – | 4.2.0 |
| markupsafe | 3.0.4 | 3.0.4 | 3.0.4 | 3.0.4 |
| matplotlib | 3.11.2 | – | – | – |
| matplotlib-inline | 0.2.2 | – | – | 0.2.2 |
| mdurl | – | 0.1.2 | – | 0.1.2 |
| microformer-mgm | – | 0.5.8（--no-deps） | – | – |
| mistune | 3.4.0 | – | – | – |
| mpmath | 1.3.0 | 1.3.0 | 1.3.0 | 1.3.0 |
| multidict | – | 7.2.1 | 7.2.1 | 7.2.1 |
| multiprocess | – | – | – | 0.70.19 |
| narwhals | 2.28.0 | 2.28.0 | – | 2.28.0 |
| nbclient | 0.11.0 | – | – | – |
| nbconvert | 7.17.2 | – | – | – |
| nbformat | 5.11.1 | – | – | 5.11.1 |
| nest-asyncio2 | 1.7.4 | – | – | 1.7.4 |
| networkx | 3.6.1 | 3.6.1 | 3.6.1 | 3.6.1 |
| numpy | 2.4.6 | 2.4.6 | 2.4.6 | 2.4.6 |
| pandas | 3.1.0 | 2.2.3 | 2.2.3 | 3.1.0 |
| pandocfilters | 1.5.1 | – | – | – |
| parso | 0.8.7 | – | – | 0.8.7 |
| patsy | 1.0.3 | – | – | – |
| peft | – | – | – | 0.21.2 |
| pexpect | 4.9.0 | – | – | 4.9.0 |
| pillow | 13.0.0 | – | – | – |
| platformdirs | 4.14.0 | – | – | 4.13.7 |
| plotly | – | – | – | 7.1.0 |
| prompt-toolkit | 3.0.53 | – | – | 3.0.53 |
| propcache | – | 0.5.4 | 0.5.4 | 0.5.4 |
| psutil | 7.2.2 | 7.2.2 | – | 7.2.2 |
| ptyprocess | 0.7.0 | – | – | 0.7.0 |
| pure-eval | 0.2.4 | – | – | 0.2.4 |
| pyarrow | 26.0.0 | – | – | 26.0.0 |
| pygments | 2.21.0 | 2.21.0 | – | 2.21.0 |
| pyparsing | 3.3.3 | – | – | – |
| python-dateutil | 3.0.0 | 3.0.0 | 3.0.0 | 3.0.0 |
| pytorch-lightning | – | 2.6.6 | 2.6.6 | – |
| pytz | – | 2026.5 | 2026.5 | – |
| pyyaml | – | 6.0.3 | 6.0.3 | 6.0.3 |
| pyzmq | 27.2.0 | – | – | 27.2.0 |
| referencing | 0.37.0 | – | – | 0.37.0 |
| regex | – | 2026.9.29 | – | 2026.9.29 |
| requests | – | 2.34.2 | – | – |
| rich | – | 15.0.0 | – | 15.0.0 |
| rpds-py | 2026.9.1 | – | – | 2026.9.1 |
| safetensors | – | 0.8.0 | – | 0.8.0 |
| scikit-learn | 1.9.1 | 1.9.1 | – | 1.9.1 |
| scipy | 1.17.1 | 1.17.1 | 1.17.1 | 1.17.1 |
| setuptools | – | 80.10.2 | – | – |
| shellingham | – | 1.5.4 | – | 1.5.4 |
| six | 1.17.0 | 1.17.0 | 1.17.0 | 1.17.0 |
| soupsieve | 3.0.4 | – | – | – |
| stack-data | 0.6.3 | – | – | 0.6.3 |
| statsmodels | 0.15.0 | – | – | – |
| sympy | 1.14.0 | 1.14.0 | 1.14.0 | 1.14.0 |
| tabulate | 0.10.0 | – | – | – |
| threadpoolctl | 3.7.0 | 3.7.0 | – | 3.7.0 |
| tinycss2 | 1.5.1 | – | – | – |
| tokenizers | – | 0.13.3 | – | 0.23.3 |
| torchmetrics | – | 1.9.0 | 1.9.0 | – |
| tornado | 6.6 | – | – | 6.6 |
| tqdm | – | 4.70.1 | 4.70.1 | 4.70.1 |
| traitlets | 5.16.1 | – | – | 5.16.1 |
| transformers | – | 4.33.3 | – | 5.21.0 |
| truststore | – | 0.10.5 | – | 0.10.5 |
| typer | – | 0.27.3 | – | 0.27.3 |
| typing-extensions | 4.16.0 | 4.16.0 | 4.16.0 | 4.16.0 |
| tzdata | 2026.5 | 2026.5 | 2026.5 | 2026.5 |
| urllib3 | – | 2.8.0 | – | – |
| waypoint-bio | – | – | – | 1.0.2（--no-deps） |
| wcwidth | 0.9.4 | – | – | 0.9.4 |
| webencodings | 0.6.1 | – | – | – |
| wrapt | 2.5.1 | – | – | – |
| xgboost | 3.2.0 | – | – | – |
| xxhash | – | – | – | 4.0.2 |
| yarl | – | 1.25.1 | 1.25.1 | 1.25.1 |

## 已有模型的代码和权重（`paper/download.sh`）

这一节只作说明，`download.sh` 里的版本是写死的。

| 模型 | 来源 | 固定版本 |
|---|---|---|
| MGM | github.com/HUST-NingKang-Lab/MGM | commit bee1469fe13116d1d09e74a6169b29f6cd5a3c26 |
| MGM2 代码 | github.com/HUST-NingKang-Lab/MGM2 | commit 3b7ac1e681ab14a3964047a2f9eaaf02760b4a0d |
| MGM2 权重 | HF LudensZhang/MGM2 | revision 54bae7e240033eab2a52019a910038e9ab0605a3（2026-07-15，model.ckpt 格式） |
| waypoint 代码 | github.com/Outpost-Bio/waypoint | commit f45eee6d07a480bfc90f84ab8082bbc969dec15d |
| Waypoint-6m | HF outpost-bio/Waypoint-6m | revision 2f14877d9ed09b7354dbd205bd426d94da3d616c |
| Waypoint-45m | HF outpost-bio/Waypoint-45m | revision 1664ab5ec88b4bdf571f2512968f99dc222ce0ac |
| Waypoint-170m | HF outpost-bio/Waypoint-170m | revision eb7d87184a73d5c0475379c408c7412cd0514678 |

权重文件的 md5 见 `paper/bench/notebooks/env/models.tsv`。

## 不固定版本的部分

- micromamba：安装时下载最新版（本地测试为 2.10.0）。
- 上面表里写“不固定”的包。
- conda 解出的底层依赖（libgcc、openssl 等）。只有 paper 的 lock 文件记录了它们，安装时并不按它们装，只装 python 和 pip。
