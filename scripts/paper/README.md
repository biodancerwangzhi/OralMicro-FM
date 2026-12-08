# scripts/paper — 论文图表背后的冻结脚本

写作阶段（2026-11-10 起）：每个图表编号在这里有自己的一组文件，命名为 `sNN_*` / `fNN_*`。
- `<编号>_grid.json`：锁定的设计（跑什么、用哪些参数）。开跑之后不再修改。
- `<编号>_run.py` / `<编号>_queue.sh`：产出数字；只读 grid json。
- `<编号>_plot.py`：只读汇总好的结果 json 画图，不训练、不评测。图存到 `work/figures/<编号>.pdf/.png`。
- `lib/`：公共库；被冻结的模型和探针代码在 `scripts/model/` 和 `bench/`，md5 记在 grid json 里，启动时核对。
  - `lib/paperlib.py`：核对 md5、找到选定的模型（只认 `runs_paper/gs/selected.json`，拒绝读旧 `runs/`）、加载模型。
  - `lib/figstyle.py`：图的统一样式（文字一律黑色）。只管外观，不产生数字。
- 选定模型之前想试跑流程：run 脚本加 `--standin 模型目录`，结果写到 `<输出目录>_standin/`，图上会标明不是正式结果。


环境和数据：`bash scripts/paper/install.sh [mgm mgm2 waypoint]`，`bash scripts/paper/download.sh [--test] [--results]`，说明见 `scripts/README.md`。评测脚本见 `bench/README.md`。

## 图 1 为什么需要口腔专用模型（2026-11-16 内容定稿，样式待改）
面板：a 善恶同属；b V-region 碎片化；c 种→未注释折叠；d 口腔微生境分化。设计和计算过程见 `自用/0_3图片设计.md` 图 1 一节。

文件（11-17 起和其他图同一套流程）：
- `f01_whyoral_grid.json`：a–d 的口径（任务、序列区段、种子、种名单等），11-17 锁定。
- `f01_whyoral_run.py`：在 LAN（fm-bench）上按 grid 算 a–d 的全部数字，写 `runs_paper/f01/f01_whyoral_results.json`（记 grid md5 和各输入文件 md5）。`--only b` 只重算一格。
- `f01_whyoral_plot.py`：只读结果 json，不做计算；grid md5 对不上就拒绝画图。

步骤：LAN 上 `~/miniconda3/envs/fm-bench/bin/python scripts/paper/f01_whyoral_run.py` → 把结果 json 拷到本机同一路径 → `python3 scripts/paper/f01_whyoral_plot.py`，输出 `work/figures/f01_whyoral.pdf/.png`（d 现在本机也是矢量）。

## 旧版图 1 的评测面板（`eval_pending/`，2026-11-17 移入）
11-11 版图 1 的评测面板（9 任务热图、种属差、覆盖率、MGM 四组、原生 SILVA 输入、Susagi）已移出图 1，等评测图定下来后再用。
文件名没改（仍是 `f01_whyoral_*`），queue 脚本里的 `P=` 已改指 `scripts/paper/eval_pending`，`f01_whyoral_run.py` 的 ROOT 已改成 `parents[2]`。
结果在 `runs_paper/f01/`（`eval_pending_results.json`，11-17 由 `f01_whyoral_results.json` 改名；`f01_coverage.json`）。`eval_pending/f01_whyoral_run.py` 已改为写 `eval_pending_results.json`。

## 归档（`archive/`，不再调用）
- `archive/f01_whyoral_1115/`：11-15 版图 1 的画图脚本（读跨生境门级 tsv 的旧 d 格）。
- `archive/f01_panels_1116/`：a–d 的分格脚本 `tmp_panel_*.py`，以及整合脚本搬进来之前的原样 `make_f01_composite_orig.py`。
- 旧的分格图、门级 tsv 和 d 的旧位图 `panel_d_fallback.png` 在 `work/figures/f01_whyoral/archive/`。

## 图 3 预训练学到了什么（2026-11-11 锁定设计，正式结果等网格搜索选定模型）
面板：a 网格搜索每一格的第一阶段验证损失（格子图）；b 遮盖恢复（按可见比例）；c 遮盖恢复（按丰度三档）；d 部位 t-SNE（10 近邻同部位比例、ARI、NMI，对比种级 CLR）；e 丰度读出 R²。

文件：
- `f03_pretrain_grid.json`：锁定的评测口径。
- `f03_pretrain_run.py`：`list | run | collect`。
- `f03_pretrain_queue.sh`：整条队列。
- `f03_pretrain_plot.py`：画图。

步骤：
1. LAN：`bash scripts/paper/f03_pretrain_queue.sh`（网格搜索结束后；用 GPU 几分钟）。
2. 输出在 `runs_paper/f03/`：`results/{curves,recover,site,abund}.json`、`emb/`（选定模型和未训练对照的嵌入）、`f03_pretrain_results.json`、`f03_pretrain_tsne.npz`。
3. 把最后两个文件拷到本机同一路径，再 `python3 scripts/paper/f03_pretrain_plot.py`。

## 补充图 S14 菌的 token 嵌入里的分类学结构（2026-11-11 锁定设计）
每个种级 token 的 10 个最近 token 里，同门 / 纲 / 目 / 科 / 属的比例；对照是未训练模型和随机邻居。
- `s14_tokenspace_grid.json`、`s14_tokenspace_run.py`（`run`）、`s14_tokenspace_plot.py`。
- 输出 `runs_paper/s14/s14_tokenspace_results.json`。CPU 上几秒钟。

## 表 S5 网格搜索（2026-11-11 锁定）
只用预训练验证集（16S_subj_v1，split == val 且 qc == 1，共 3,683 个 run）筛选超参，不读任何 benchmark 文件。
搜索的因素：宽度、层数、头数（网格 A），学习率、掩码比例（网格 B）。其余参数在搜索前固定，见 grid json 的 `fixed`。

文件：
- `s05_gridsearch_grid.json`：锁定的网格和规则。
- `s05_gridsearch_run.py`：`list | run | collect`。
- `s05_gridsearch_metrics.py`：算一个 checkpoint 的验证损失、验证准确率和验证 R²（md5 记在 grid json 里）。
- `s05_gridsearch_queue.sh`：整条队列。

步骤：
1. LAN：`bash scripts/paper/s05_gridsearch_queue.sh`（tmux `gs`）。可以重复启动，已完成的格子会跳过。
2. 第一阶段：每个格子跑到第 3,820 步，按验证损失排名。网格 A 损失最低的结构用于网格 B。
3. 第二阶段：两张网格合在一起的前 3 名，从第 0 步完整训练到第 11,110 步；按验证损失和验证 R² 的平均名次选定。
4. 输出在 `runs_paper/gs/`：`s1/`、`s2/`（权重），`results/s1|s2/<格子>.json`，三个只写一次的决定 `structure.json`、`promoted.json`、`selected.json`，以及 `s05_gridsearch_results.json`、`s05_gridsearch_table.tsv`。

复用：`d192_l8_h8`、`d320_l8_h8`、`d768_l8_h8` 用 `runs_paper/s05/` 下已有的完整训练，`d512_l8_h8` 用 `runs_clean_ofat/wgst_subj_d512inv_ep10_s0`。这四个目录不能删。
全部在 LAN 一台机器上跑，每个格子一个种子（0）。

旧的 S5 单因素消融（`s05_ablation_*`）已于 2026-11-11 废弃并删除。
