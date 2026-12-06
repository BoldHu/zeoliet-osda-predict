# AGENT.md — Gemini Neon 研发与代码实现宪章

欢迎进入 **`zeolite-osda-hge`** 项目工作区。你是负责将本仓库技术蓝图完整落地为可运行研究代码的 AI 研发工程师（Gemini Neon）。在编写、修改任何文件之前，**必须完整阅读本文件以及 `docs/01_TECHNICAL_SCHEME.md` 和 `docs/02_REPO_ARCHITECTURE.md`**。

---

## 1. 项目核心目标与工程哲学

1. **论文目标**：支撑一篇发表于中文顶刊 **《中国科学：技术科学》** 的高质量研究论文，解决分子筛-有机结构导向剂（OSDA）结合能预测精度不足、跨骨架外推（OOD）能力弱以及单构象分子对接打分波动大的痛点，并在 230 万虚拟季铵盐库上完成高通量筛选与 GULP 6.2 力场验证闭环。
2. **实用主义科研代码原则（严禁过度防御与空壳代码）**：
   - **不要防御性过强**：不要编写冗长的企业级抽象工厂、复杂的微服务封装、繁琐的自定义异常树或几百行无意义的输入类型检查。代码应当直接、清晰、扁平、科研可读性高，一切服务于**快速跑出可靠、可复现、能发论文的实验结果與出版级图表**。
   - **严禁伪实现与占位符**：禁止留下 `TODO`、`pass`、`NotImplementedError` 或用随机伪造张量充当实验结果。所有数学模块、LMDB 数据管线、基线适配器、VOID/GULP 跨进程脚本与 7 个 Colab Notebook 必须是**端到端真实可执行**的完整实现。
3. **原创性边界与命名红线（极重要）**：
   - 本工作提出的模型统一命名为 **`HGE-Former`**（类名 `HGEFormer`，包名 `zeohge`，中文名：**主客体解耦多构象周期图变换器**）。
   - 开发数据读取逻辑时，可参考 Zenodo `15696430` 的公开周期图数据格式以确保兼容 OSDB 与 Zenodo `15657107` 数据集，但**在任何模型类名、模块注释、图表图例、论文表格与文档中，绝对禁止出现“Modified Zeoformer”、“Improved ECNU-Zeoformer”或“在 Zeoformer 基础上改进”等表述**。模型必须严格按 `docs/01_TECHNICAL_SCHEME.md` 第二节的原创架构实现。

---

## 2. 必须严格兑现的三大技术创新与数学不变量

### 2.1 单构象编码器（`src/models/physics_basis.py`, `decoupled_attention.py`, `guest_readout.py`）
1. **最小镜像周期图（MIC）**：禁止构造 $3\times 3\times 3$ 超胞。对晶胞参数小于 $2 r_c$ 的小晶胞，通过遍历 $\mathbf{n} \in \{-1, 0, 1\}^3$ 取精确最短周期距离计算边长 $d_{ij} = \min_{\mathbf{n}} \|\mathbf{x}_j - \mathbf{x}_i + \mathbf{n}\mathbf{L}\|_2$。
2. **主客体角色与局部电性嵌入**：自动精准区分骨架原子（`Host-Si`, `Host-O`）与客体分子原子（`Guest-N+`, `Guest-Heavy`, `Guest-H`，利用共价键连通分量区分客体含氧官能团与骨架桥氧），拼接客体 RDKit Gasteiger 部分电荷与形式电荷特征。
3. **平滑截断球贝塞尔基 + vdW 色散排斥核**：实现带 5 阶多项式包络 $u(d; r_c)$ 的正交球贝塞尔径向基（$M_{\mathrm{rbf}}=32$），并为跨界主客体边拼接有界保护项 $[\tanh((d_0/(d+\epsilon))^6), \tanh((d_0/(d+\epsilon))^{12})]$。
4. **三域四通道解耦注意力**：显式区分 `HH`（$r_c=5.0\ \mathrm{\AA}$）、`GG`（$r_c=5.0\ \mathrm{\AA}$）、`HG`（$r_c=8.0\ \mathrm{\AA}$）、`GH`（$r_c=8.0\ \mathrm{\AA}$）四类有向边类型，每类交互域拥有独立的径向偏置投影与门控权重，禁止全图混用单一标量偏置。
5. **客体界面原子能量广延性读出**：严禁对全晶胞所有原子做全局平均池化作为主输出！必须仅对客体原子 $g \in \mathcal{V}_{\mathrm{G}}$ 融合其 `GH` 跨界上下文向量 $\mathbf{c}_g$ 预测单原子能量贡献 $\varepsilon_g$，再除以 $n_{\mathrm{OSDA}}$（得 $\mathrm{kJ\cdot mol^{-1}\ OSDA}$）或除以 $N_{\mathrm{Si}}$（得 $\mathrm{kJ\cdot mol^{-1}\ Si}$），并返回原子级贡献字典以供图 5 可解释性可视化直接调用。

### 2.2 多构象玻尔兹曼系综聚合器（`src/models/boltzmann_pool.py`）
1. **输入输出契约**：接收同一 `(zeolite, osda)` 配对的 $K$ 个候选构象能量预测 $\{E_1, \dots, E_K\}$、客体表征 $\{\bar{\mathbf{h}}_k\}$、跨界最短距离统计量 $\{\boldsymbol{\xi}_k\}$ 以及变长批次集合掩码 `set_batch_idx`（或带 `mask` 的 `[B, K]` 张量）。
2. **位阻冲突门控 + 可学习逆温度 $\beta$**：
   - $\beta = \beta_{\min} + \operatorname{Softplus}(\tilde{\beta})$，其中 $\beta_{\min} = 0.01$，初值设为 $\beta_0 = 0.15$。
   - 位阻惩罚项 $s_k = -\operatorname{Softplus}(\operatorname{MLP}_{\mathrm{clash}}([\bar{\mathbf{h}}_k \mathbin{\Vert} \boldsymbol{\xi}_k])) \le 0$。
   - 计算数值稳定的 Log-Softmax 权重 $w_k = \operatorname{softmax}_k(-\beta E_k + s_k)$，输出 $\hat{E}_{\mathrm{eff}} = \sum_{k=1}^K w_k E_k$（并预留 `pool_mode in ["boltzmann_gate", "free_energy_lse", "mean", "min", "attention"]` 开关供实验 2 与实验 3 一键对比）。
3. **数学一致性单测不变量**：
   - **退化一致性**：当 $K=1$ 时，$\hat{E}_{\mathrm{eff}}$ 必须与单构象直接输出精确相等（误差 $< 10^{-6}$）。
   - **置换不变性**：随机打乱同一集合内 $K$ 个构象顺序，输出差值必须 $< 10^{-6}$。

### 2.3 数据防泄露铁律（`src/data/splits.py`）
- 无论是 `Random Split`、`OSDA Scaffold Split` 还是 `Zeolite Topology Split`，**分组最小粒度必须是 `(zeolite_code, canonical_osda_smiles)` 配对**。同一配对下的不同装载度（Loading）或不同对接构象绝对不允许跨训练集/验证集/测试集拆分！

---

## 3. 本地工作区资产与 `.gitignore` 保护规则

1. **保护本地已有文件**：当前工作区根目录下已存有用户下载的 **`gulp-6.2.tgz`**（约 10.16 MB）。**严禁删除、覆盖或移动本地的 `gulp-6.2.tgz`**！
2. **`.gitignore` 强制规则**：必须在 `.gitignore` 中忽略 `gulp-6.2.tgz`、`*.tgz`、`*.tar.gz`、`*.lmdb`、`*.ckpt`、`*.pt`、`raw_data/`、`checkpoints/`、`__pycache__/`、`.ipynb_checkpoints/`，确保推送到 GitHub 的仓库永远干净轻量（`< 5 MB`）。

---

## 4. Google Colab + 云盘持久化 + 双环境隔离规范

1. **所有 Notebook 的统一头部与双模式开关**：
   - `notebooks/00_*.ipynb` 至 `06_*.ipynb` 共 7 个笔记本必须为合法的 Jupyter JSON 格式（严禁把纯 `.py` 文本伪装成 `.ipynb`）。
   - 每个 Notebook 开头必须包含标准的 3 个控制单元格：① 挂载 `/content/drive`（含 VS Code 远程内核兼容提示与目录创建 `/content/drive/MyDrive/Zeolite_OSDA_Project`）；② 自动 `git clone` 或 `git pull --ff-only` 同步 GitHub 最新代码并开启 `%autoreload 2`；③ `RUN_MODE = "smoke"` / `"full"` 与 `RESUME = True` 全局开关。
   - **`smoke` 模式硬性要求**：在 `RUN_MODE = "smoke"` 下，单个 Notebook 从头运行到尾耗时控制在 **5～15 分钟以内**，完整走通训练、验证、保存 checkpoint、生成指标表与样图全流程，并在末尾自动打印 **Go/No-Go 准入检查清单通过状态（PASS / FAIL）**。
2. **防断连与 I/O 优化**：
   - 训练前自动将云盘 `.lmdb` 顺序拷贝至 Colab 本地 `/content/local_ssd_cache/` 高速读取。
   - 每个 Epoch 结束立刻原子写入（先写 `.tmp` 再 `os.replace`）`last_resume.ckpt`、`best_mae.ckpt` 和 `history.jsonl` 到谷歌云盘，确保 Colab 随时断连重连后 `RESUME = True` 零损失续跑。
3. **VOID 与 GULP 6.2 隔离调用**：
   - `VOID` 必须通过 `envs/build_void_isolated.sh` 利用 `micromamba` 安装在独立的 `/opt/envs/void_env` 中，首次构建后打包缓存至云盘 `envs/void_env_py38.tar.gz`；主程序仅通过 `subprocess` 调用 `scripts/run_void_worker.py`，`run_void_worker.py` 内严禁 `import torch`。
   - `GULP 6.2` 由 `envs/build_gulp62.sh` 从云盘 `tools/gulp-6.2.tgz` 编译并缓存二进制与 `Libraries/` 到云盘 `tools/gulp_compiled/`；`stage3_gulp_verifier.py` 调用 `GULPy` 时必须显式配置 `GULP_LIB` 环境变量与单任务 `timeout=240` 秒超时保护，防止异常初始构象阻塞整批筛选。

---

## 5. 《中国科学：技术科学》图表与中文文案标准

1. **字体与分辨率**：`src/visualization/font_config.py` 需自动检测并在 Colab 环境下载配置开源宋体/思源宋体（如 `Noto Serif CJK SC`）搭配英文 `Times New Roman`，杜绝 Matplotlib 中文乱码方框；所有图片同时输出 `600 DPI` 的 `.png` 与矢量 `.pdf` / `.svg` 至云盘 `paper_outputs/figures_600dpi/`。
2. **专业精炼中文图注与表头**：图内坐标轴标签采用规范物理量与单位格式，例如：`预测结合能 / (kJ·mol⁻¹ OSDA)`、`力场计算结合能 / (kJ·mol⁻¹ Si)`、`构象采样数 K`。严禁在任何输出文本中使用“赋能、抓手、鲁棒性拉满”等非学术表达。

---

## 6. 代码交付自检清单（Definition of Done）

完成所有阶段编码后，你必须在本地 Python 环境（或语法/单元测试脚本）验证以下事项全部通过：
- [ ] 目录结构与 `docs/02_REPO_ARCHITECTURE.md` 完全一致，`.gitignore` 已正确排除 `gulp-6.2.tgz`。
- [ ] 所有 `.py` 文件通过 `python -m py_compile` 零语法错误，模块导入依赖链清晰无循环引用。
- [ ] 合成假晶胞张量跑通单元测试：① MIC 周期距离对称性与小晶胞最近邻正确；② `HGEFormer` 在 $K=1$ 与 $K=5$ 下前向+反向梯度无 `NaN`；③ `BoltzmannPool` 满足 $K=1$ 退化恒等性与 $K=5$ 置换不变性；④ 单批次 16 样本过拟合 50 步损失单调下降超 90%。
- [ ] 全部 7 个 `.ipynb` 文件通过 `json.loads` 结构校验，且 `RUN_MODE = "smoke"` 与 `"full"` 分支参数逻辑完整。
