# Gemini Neon 代码实现提示词体系（Prompt Suite）

本文件提供两套可直接复制发送给 **Gemini Neon** 的提示词方案：
- **用法一（省心一键流）**：若 Gemini Neon 具备长程任务规划与工具执行能力，直接复制下方 **【Prompt 0：全局总控一键实现提示词】** 发送给它即可。
- **用法二（稳健分步流，强烈推荐）**：按顺序依次发送 **【Phase 1】→【Phase 6】** 共 6 条提示词。每完成一个阶段，Gemini Neon 都会自动运行本地语法与数学不变量校验，确保近万行科研代码零接口错位、零隐藏 Bug。

---

## 【Prompt 0：全局总控一键实现提示词（Master Kickoff Prompt）】

> 直接复制以下框内全部内容发送给打开当前工作区（`d:\python_project\zeolite crystal`）的 Gemini Neon：

```markdown
请首先完整读取工作区根目录下的 `AGENT.md`、`docs/01_TECHNICAL_SCHEME.md` 和 `docs/02_REPO_ARCHITECTURE.md`。

你的任务是严格按照上述三份规范，在当前工作区从零构建面向《中国科学：技术科学》论文的 **`zeolite-osda-hge`（HGE-Former）完整可运行代码仓库**。Github仓库地址为 "https://github.com/BoldHu/zeoliet-osda-predict.git"。

请严格遵守以下执行要求：
1. 严禁删除或修改工作区根目录已有的 `gulp-6.2.tgz`，第一时间创建 `.gitignore` 将 `*.tgz`、数据、缓存与权重排除在 Git 追踪之外。
2. 严禁编写空壳占位符（禁止 `TODO` / `pass` / `NotImplementedError`），严禁过度防御的企业级冗余封装，代码必须紧凑、物理意义清晰、端到端真实可运行。
3. 在任何类名、注释、配置、图表标签中不得出现“基于 ECNU-Zeoformer 改进”等字样，统一使用原创模型名 `HGE-Former`（`HGEFormer`）。
4. 按以下 6 个模块顺序分步实现并在每步完成后执行本地 Python 校验：
   - Step 1：工程骨架（`pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md`）、全部 `configs/*.yaml`、Colab 双环境构建与云盘恢复脚本（`envs/*.sh`）及 `src/utils/`。
   - Step 2：数据下载校验、周期边界 MIC 最小镜像异质图构建器（主客体角色自动分割 + RDKit 局部电性）、防泄露配对级划分器（Random / OSDA-Scaffold-OOD / Zeolite-Topology-OOD）与高吞吐 LMDB 数据集（含刚体微扰多构象集合采样）。
   - Step 3：`HGE-Former` 四大核心网络层（多项式包络球贝塞尔+vdW物理核、HH/GG/HG/GH 三域解耦图注意力、客体界面原子能量广延性读出、位阻置信门控可学习逆温度玻尔兹曼池化）及 7 个对比基线模型统一适配器（XGBoost-Desc, CGCNN, SchNet, DimeNet++, ALIGNN, Matformer, Periodic-GT）。
   - Step 4：双单位 Huber + 成对排序损失函数、Stage 1 单构象骨干预训练引擎与 Stage 2 多构象系综微调引擎（支持 AMP bf16、本地 SSD 缓存加速、每轮原子保存云盘断点与自动续跑）。
   - Step 5：230 万虚拟季铵盐分子库三阶漏斗筛选管线（Stage 1 多进程理化/SA/孔腔体积占据率初筛、Stage 2 跨进程隔离调用 VOID 对接 + HGE-Former 精排 + Tanimoto 新颖度与 AEI/CHA 相竞争选择性计算、Stage 3 带超时守护的 GULPy + GULP 6.2 Dreiding 力场弛豫验证）。
   - Step 6：《中国科学：技术科学》出版级可视化引擎（宋体 + Times New Roman、600 DPI + PDF/SVG 导出正文图 1～图 7 与三线表）以及 `notebooks/00_*.ipynb` 至 `06_*.ipynb` 共 7 个支持 `RUN_MODE="smoke"|"full"` 一键切换的合法 Jupyter Notebook。
5. 全部编写完成后，编写并运行 `tests/verify_invariants.py`，使用合成周期主客体晶体张量全面测试：① MIC 距离正确性；② $K=1$ 退化恒等性与 $K=5$ 构象置换不变性；③ 16 样本小批量过拟合 50 步收敛性；④ 所有 `.py` 编译通过且所有 `.ipynb` JSON 格式合法。向我汇报验证结果。
```

---

## 【分阶段精细化实现提示词（Phase 1 ～ Phase 6）】

如果你希望更精细地把控代码质量，请按顺序逐条发送以下提示词：

### Phase 1：工程基础设施、YAML 配置中心与 Colab 隔离环境脚本

```markdown
请先阅读 `AGENT.md`、`docs/01_TECHNICAL_SCHEME.md` 和 `docs/02_REPO_ARCHITECTURE.md`。现在执行 **Phase 1：基础设施、配置中心与 Colab 环境隔离脚本实现**。

请创建并完整实现以下文件（严禁触碰根目录已有的 `gulp-6.2.tgz`）：
0. github仓库地址为 "https://github.com/BoldHu/zeoliet-osda-predict.git"。
1. `.gitignore`、`pyproject.toml`（包名 `zeohge`，支持 `pip install -e .`）、`requirements.txt`、`README.md`（写清本地 VS Code + GitHub + Colab + Google Drive 完整启动步骤）。
2. `configs/` 下的全部 6 个 YAML 配置文件：`paths_colab.yaml`、`hge_smoke.yaml`、`hge_full.yaml`、`ablation_grid.yaml`（清晰定义 Model A 到 Model F 的模块布尔开关）、`baselines.yaml`、`screening_2m.yaml`（默认配置 CHA 与 AEI 双目标相筛选参数）。
3. `envs/` 下的 4 个 Shell 脚本：
   - `setup_main_pytorch.sh`：为 Colab 主环境快速安装 PyTorch Geometric、pymatgen、ase、rdkit、lmdb 及开源中文字体 `Noto Serif CJK SC`。
   - `build_void_isolated.sh`：下载单文件 `micromamba`，在 `/opt/envs/void_env` 建立独立低版本 Python 环境，编译安装 `Voro++`、`Zeo++`（含高版本 GCC Makefile 兼容修正）及 `learningmatter-mit/VOID`，完成后自动打包保存到 `/content/drive/MyDrive/Zeolite_OSDA_Project/envs/void_env_py38.tar.gz`。
   - `build_gulp62.sh`：从云盘 `tools/gulp-6.2.tgz` 解压源码，安装 `gfortran liblapack-dev libblas-dev` 执行 `./mkgulp` 编译，将生成的 `gulp` 二进制与 `Libraries/` 目录（含 `dreiding.lib`）持久化备份到云盘 `tools/gulp_compiled/`。
   - `restore_cached_envs.sh`：新开 Colab 会话时检测云盘缓存包，15 秒内一键解压恢复 `/opt/envs/void_env` 与 `gulp` 可执行权限及 `GULP_LIB` 路径。
4. `src/utils/` 下的 `colab_sync.py`（含 Drive 挂载、VS Code 远程内核兼容处理、LMDB 顺序拷贝至 `/content/local_ssd_cache`、断点原子写入云盘）、`seed_and_log.py`、`metrics.py`（同时计算 OSDA 与 Si 双单位的 MAE、RMSE、R²、Spearman ρ 与 Top-N 富集率）。

完成后请运行 Python 语法检查并测试 `metrics.py` 与 YAML 加载无误。
```

---

### Phase 2：周期边界 MIC 异质图构建、防泄露划分与高吞吐 LMDB 管线

```markdown
请参照 `AGENT.md` 与 `docs/01_TECHNICAL_SCHEME.md` 第二节，执行 **Phase 2：数据获取、最小镜像周期异质图构建与 LMDB 数据集实现**。

请完整实现 `src/data/` 下的全部模块及辅助对齐脚本：
1. `src/data/downloaders.py`：支持 OSDB 数据集、Zenodo `15657107` 扩展库、IZA 纯硅分子筛标准 CIF 文件及 ZeoBind 230 万虚拟季铵盐分子库的自动下载、断点续传、MD5/行数校验，并兼容从云盘已有压缩包直接加载（若在 `smoke` 无外网测试环境，提供基于真实物理晶格与分子坐标规则的微型离线验证集生成器以便单测）。同时编写 `scripts/export_reference_zeoformer.py` 仅作为解析 Zenodo 原始数据字段格式的参考转换工具。
2. `src/data/mic_graph_builder.py`：
   - 严禁扩建 3×3×3 超胞！基于晶格矩阵 `L` 与 `[-1, 0, 1]^3` 最近邻周期格矢精确计算最小镜像距离矩阵（确保晶胞边长 `< 2 * r_c` 时依然绝对准确）。
   - 利用元素种类与共价键连通分量精准切分主相骨架原子（`Host-Si`, `Host-O`）与客体分子原子（`Guest-N+`, `Guest-Heavy`, `Guest-H`，防止含氧 OSDA 的氧原子被误判为分子筛骨架桥氧）。
   - 提取客体 RDKit Gasteiger 部分电荷、形式电荷、杂化态特征，构建带四类有向交互域标识 `edge_regime`（`0: HH, 1: GG, 2: HG, 3: GH`，共价截断 5.0 Å，跨界截断 8.0 Å）的紧凑图数据对象，并记录 `n_osda`、`n_si` 与跨界最短距离统计量 `xi_clash`。
3. `src/data/splits.py`：严格以 `(zeolite_code, canonical_smiles)` 配对为最小不可分割单元，实现 `random`、`osda_scaffold`（Bemis-Murcko 母核聚类 OOD）与 `zeolite_topology`（未见分子筛拓扑 OOD）三种划分并导出冻结 JSON。
4. `src/data/lmdb_dataset.py`：支持高吞吐单构象读取与多构象集合（Set of K poses）批次整理（Collate），并内置物理刚体姿态微扰器（在孔腔内施加微小旋转平移生成未弛豫噪声构象集，辅助 Stage 2 训练）。

完成后请编写测试脚本验证：① 小晶胞（如边长 7.5 Å）下 MIC 跨界距离对称且精确；② 配对级划分在训练集与测试集之间零配对重叠。
```

---

### Phase 3：HGE-Former 核心网络架构与 7 大对比基线统一封装

```markdown
请严格按照 `AGENT.md` 第 2 节与 `docs/01_TECHNICAL_SCHEME.md` 数学公式，执行 **Phase 3：HGE-Former 原创模型架构与对比基线库实现**。

请完整实现 `src/models/` 下的所有文件（记住命名红线：严禁出现任何基线改写字样，类名统一为 `HGEFormer`）：
1. `src/models/physics_basis.py`：实现 5 阶多项式平滑截断包络 `u(d; r_c)`、正交球贝塞尔径向基函数（`M_rbf=32`）以及软截断保护的伦敦色散-泡利排斥先验项 `vdW_prior`，支持通过消融开关切换回粗糙的 `1/d` 标量编码（对应消融 Model A）。
2. `src/models/decoupled_attention.py`：实现三域四通道（`HH / GG / HG / GH`）显式解耦多头图注意力层，各通道具备独立径向偏置投影与门控向量，搭配 Pre-LN 残差与 SwiGLU 前馈层；支持通过消融开关退化为全图参数共享注意力。
3. `src/models/guest_readout.py`：提取最后一层 `GH` 跨界注意力上下文向量 `c_g`，仅对客体原子预测原子级结合能贡献 `eps_g`，按 `n_osda` 与 `n_si` 满足严格热力学广延性归一化输出，同时保留 `return_atom_contributions=True` 接口供图 5 可解释性分析调用；支持通过消融开关切换为全晶胞平均池化。
4. `src/models/boltzmann_pool.py`：实现含位阻冲突置信门控 `s_k <= 0` 与可学习逆温度 `beta = beta_min + softplus(tilde_beta)` 的玻尔兹曼系综加权池化，支持变长构象集合掩码及 `["boltzmann_gate", "free_energy_lse", "mean", "min", "attention"]` 五种聚合模式切换。
5. `src/models/hge_former.py`：整合单构象骨干与多构象池化器，能够根据 `ablation_grid.yaml` 一键实例化 Model A ～ Model F 全部 6 个消融变体。
6. `src/models/baselines/descriptor_xgb.py` 与 `crystal_gnns.py`：以统一输入输出签名封装 7 个对比模型：`XGBoost-Desc`、`CGCNN`、`SchNet`、`DimeNet++`、`ALIGNN`、`Matformer`、`Periodic-GT`（优先复用 PyG 原生算子轻量干净地实现各模型核心结构，避免引入极难安装的冲突第三方重型冷门包！）。

完成后必须运行本地数学不变量单测并向我展示输出：① `K=1` 时单构象路径与集合路径输出误差 `< 1e-6`；② `K=5` 随机打乱构象顺序输出完全不变（误差 `< 1e-6`）；③ Model A ～ Model F 及全部基线模型前向与反向梯度均无 `NaN`。
```

---

### Phase 4：两阶段训练引擎（单构象预训练 + 多构象系综微调）与损失函数

```markdown
现在执行 **Phase 4：训练引擎与断点续跑系统实现**。请完整实现 `src/engine/` 下的全部文件：

1. `src/engine/losses.py`：实现双单位 Huber 损失（同时监督 `kJ/(mol OSDA)` 与 `kJ/(mol Si)`）叠加上同批次成对排序一致性损失（Pairwise Margin/Soft-Rank Loss），提升虚拟筛选 Top-K 排序区分度。
2. `src/engine/trainer_stage1.py`：
   - 支持 `AMP (bfloat16 / float16 自动检测 GPU 能力)`、梯度累积、梯度裁剪、Linear Warmup + CosineAnnealingLR 以及早停策略。
   - 内置 `overfit_sanity_check(num_samples=64, steps=120)` 函数，专供 `00_env_and_smoke_test.ipynb` 验证训练链路健全性。
   - 每个 Epoch 结束自动评估验证集双单位指标，以原子文件替换方式将 `last_resume.ckpt`、`best_mae.ckpt` 和 `metrics_history.jsonl` 实时同步至谷歌云盘目录，支持 `resume=True` 从任意中断 Epoch 无缝恢复。
3. `src/engine/trainer_stage2.py`：
   - 加载 Stage 1 最优骨干权重，支持对底层骨干施加 `0.1x` 较小学习率、对顶层读出与玻尔兹曼池化器（含 `tilde_beta` 与位阻门控 MLP）使用标准学习率。
   - 训练中支持动态构象子采样（如从 8 个构象中随机采样 4～8 个），实时记录并输出每轮可学习逆温度 `beta` 的演化轨迹与置信门控抑制率。

完成后请在本地用合成小数据集（64 样本）实测运行 Stage 1 -> Stage 2 全链路，确认 50 步内过拟合损失大幅收敛且断点保存/恢复前后状态严格一致。
```

---

### Phase 5：230 万虚拟库三阶漏斗筛选与 VOID / GULP 6.2 跨进程验证管线

```markdown
请参照 `docs/01_TECHNICAL_SCHEME.md` 第 2.4 节与 `docs/02_REPO_ARCHITECTURE.md` 第四节，执行 **Phase 5：百万级虚拟筛选与力场验证闭环实现**。

请完整实现 `src/screening/` 与 `scripts/` 下的筛选及跨进程工作脚本：
1. `src/screening/stage1_filter.py`：使用 `multiprocessing` 高效流式处理 ZeoBind 的 230 万虚拟季铵盐分子 SMILES 库，计算电荷、重原子数、C/N 比、可旋转键数、RDKit `SA Score`（内置标准 Ertl SA_Score 计算器，无需额外冷门依赖）以及单构象三维惯性主轴包围盒与范德华体积，与目标分子筛（CHA、AEI）孔容计算体积占据率，输出初筛存活 Parquet/CSV 表。
2. `scripts/run_void_worker.py` 与 `src/screening/stage2_void_runner.py`：
   - `run_void_worker.py` 专供 `/opt/envs/void_env/bin/python` 独立进程运行（绝对不能 `import torch`），读取任务清单调用 `VOID` 将候选季铵盐对接至分子筛骨架生成 `K=8` 个三维构象 CIF。
   - `stage2_void_runner.py` 在主环境中调度并发 VOID 子进程，随后将生成的构象集合送入 `HGE-Former` GPU 批量推理，同时计算 AEI 与 CHA 结合自由能、相竞争选择性能 `Delta_E_sel` 以及相对 OSDB 已知模板剂的 ECFP4 最大 Tanimoto 相似度 `S_max`，按帕累托综合得分筛出 Top 60 候选分子。
3. `scripts/run_gulp_worker.py` 与 `src/screening/stage3_gulp_verifier.py`：
   - 自动定位云盘编译好的 `gulp` 二进制与 `Libraries/dreiding.lib`，通过 `GULPy`（并提供原生 GULP `.gin/.got` 输入输出解析兜底适配器，确保即便 GULPy 某版本接口微调也 100% 稳定运行！）对复合物、纯硅骨架和孤立气相 OSDA 进行力场结构弛豫，计算真实结合能 `E_bind_GULP` 与单分子运行耗时。
   - 必须包含 `timeout=240s` 单任务超时熔断与异常捕获，跑完一个分子立即追加写入云盘结果 CSV，绝不因个别畸形构象中断整批实验。

完成后请检查跨进程 JSON/CSV 通信协议与超时回退逻辑。
```

---

### Phase 6：《中国科学：技术科学》出版级图表系统与 7 个全流程 Colab Notebooks

```markdown
现在执行收官阶段 **Phase 6：出版级中文论文图表引擎、7 个 Colab 实验笔记本生成与全仓最终验收**。

请完整实现以下内容：
1. `src/visualization/font_config.py`、`paper_plots.py` 与 `latex_tables.py`：
   - 配置中文宋体/思源宋体 + 英文 `Times New Roman` 混排样式，杜绝任何中文乱码与 AI 腔术语。
   - 完整实现 `docs/01_TECHNICAL_SCHEME.md` 第四节规定的 **图 1 ～ 图 7 全部绘图函数**（核密度回归图、OOD 分组柱状/小提琴图、消融阶梯与 UMAP 流形图、多构象玻尔兹曼权重与 K 敏感性阴影曲线图、客体原子级结合能贡献球棍着色图、230 万库漏斗与相竞争帕累托前沿图、GULP 6.2 验证与优选分子结构卡片图），统一导出 `600 DPI` PNG/TIFF 与矢量 PDF/SVG。
   - 实现一键汇总各实验 CSV 导出中文三线表（Markdown + LaTeX `booktabs` + Excel）。
2. 在 `notebooks/` 下生成合法的 nbformat v4 格式的 **7 个实验笔记本**（`00_env_and_smoke_test.ipynb` 至 `06_interpretability_and_figures.ipynb`）：
   - 每个 Notebook 必须严格带有标准三单元格头部（云盘挂载 + Git Clone/Pull 热重载 + `RUN_MODE = "smoke" | "full"` 与 `RESUME = True` 开关）。
   - `00_env_and_smoke_test.ipynb` 结尾必须自动执行并打印完整的 **4 项 Go/No-Go 准入判据自动核验报告**，明确提示用户何时可将 `RUN_MODE` 切换为 `"full"`。
   - `06_interpretability_and_figures.ipynb` 结尾必须自动对照《中国科学：技术科学》投稿指标线输出核心指标达标核对表。
3. 编写并运行 `tests/verify_invariants.py`，全面测试全仓语法、数学不变量、小样本过拟合、出图引擎（用模拟评估结果实测渲染一遍图 2～图 7 确认排版美观无遮挡、无字体报错）及全部 `.ipynb` JSON 合法性。修复发现的一切警告或错误后向我提交完整验收报告。
```

---

## 【附：实验跑完后的结果美化与论文图表精修提示词（Phase 7，Colab 出结果后备用）】

> 当你在 Colab 上跑完全量实验、云盘中已生成真实预测 CSV 后，如需微调图片细节直接贴入《中国科学：技术科学》Word/LaTeX 稿件，可将以下提示词发给 Gemini Neon：

```markdown
我已经用 Colab 跑完了全量实验，云盘导出的实验汇总指标与预测 CSV 已放在 `results_from_drive/` 目录下。
请读取这些真实实验数据，检查各项核心指标（Random MAE/R²、OSDA-OOD、Zeolite-OOD、6 组消融实验、K 敏感性曲线与 Top 60 GULP 验证结果），完成以下两件事：
1. 调整 `src/visualization/paper_plots.py` 的坐标轴范围、图例位置与显著性标注避免任何文字重叠，重新渲染输出符合《中国科学：技术科学》单栏（8.5 cm）/ 双栏（17.2 cm）尺寸规范的 600 DPI 图 2 ～ 图 7 及全部中文三线表。
2. 基于真实实验数值，严格遵循 `docs/01_TECHNICAL_SCHEME.md` 第六节“去 AI 腔中文学术写作规范”，为我起草论文的《实验结果与讨论》章节初稿（定量精确、逻辑克制专业、不使用任何网感虚词）。
```
