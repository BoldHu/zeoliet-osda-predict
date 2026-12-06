# 仓库架构规范与 VS Code + GitHub + Colab 云盘协同指南

本规范定义项目的**代码-数据彻底分离架构**：所有轻量级源代码、配置文件、环境构建脚本与实验 Notebook 由 **GitHub** 版本控制；所有大规模数据集、LMDB 图缓存、预编译隔离环境压缩包（`VOID` 与 `GULP 6.2`）、模型训练断点权重（Checkpoints）以及论文级结果图表统一持久化在 **Google Drive（谷歌云盘）** 中。

---

## 一、GitHub 代码仓库完整目录树

本地开发目录（`d:\python_project\zeolite crystal`）推送到 GitHub 后遵循以下精简、模块化的目录结构：

```text
zeolite-osda-hge/                     # GitHub 仓库根目录
├── AGENT.md                          # 面向 Gemini Neon 的最高开发宪章与编码准则
├── README.md                         # 项目快速启动、Colab 挂载与复现说明
├── .gitignore                        # 严格忽略 gulp-6.2.tgz、数据集、权重及临时缓存
├── requirements.txt                  # 主训练环境依赖 (PyTorch 2.x + PyG + Pymatgen + ASE + RDKit)
├── pyproject.toml                    # 支持 pip install -e . 可编辑安装，方便热重载
│
├── configs/                          # 实验与超参数 YAML 配置中心
│   ├── paths_colab.yaml              # 云盘路径、本地高速 SSD 临时缓存路径统一配置
│   ├── hge_smoke.yaml                # 初步验证模式配置 (5,000 样本 / 15 epochs / K=5)
│   ├── hge_full.yaml                 # 全量论文实验配置 (112,426 样本 / Stage1 + Stage2)
│   ├── ablation_grid.yaml            # Model A ~ Model F 六组消融实验开关矩阵
│   ├── baselines.yaml                # XGBoost / CGCNN / SchNet / DimeNet++ / ALIGNN / Matformer 配置
│   └── screening_2m.yaml             # 230 万虚拟季铵盐三阶漏斗筛选阈值与目标分子筛 (CHA, AEI)
│
├── envs/                             # Colab 多环境隔离一键构建与恢复脚本
│   ├── setup_main_pytorch.sh         # 主环境快速补齐 PyG / RDKit / Pymatgen / 中文字体
│   ├── build_void_isolated.sh        # Micromamba 创建独立 Python 3.8/3.6 环境并编译 Voro++ / Zeo++ / VOID，打包至云盘
│   ├── build_gulp62.sh               # 解压云盘 gulp-6.2.tgz，gfortran 编译二进制并连同 Libraries/ 存入云盘
│   └── restore_cached_envs.sh        # 新开 Colab 实例时 15 秒从云盘解压恢复 VOID 环境与 GULP 可执行程序
│
├── src/                              # 核心 Python 算法包 (包名: zeohge)
│   ├── __init__.py
│   ├── utils/
│   │   ├── colab_sync.py             # 云盘挂载检测、Git Pull 热同步、断点自动续传与本地 SSD 缓存加速拷贝
│   │   ├── seed_and_log.py           # 全局随机种子固定、JSONL 指标日志、云盘实时落盘器
│   │   └── metrics.py                # MAE, RMSE, R2, Spearman rho, Top-N 命中率双单位评估 (OSDA & Si)
│   │
│   ├── data/
│   │   ├── downloaders.py            # OSDB、Zenodo (15657107)、IZA CIF 与 ZeoBind 230万分子库下载校验
│   │   ├── mic_graph_builder.py      # 周期边界 MIC 最小镜像距离计算、主客体角色自动识别、RDKit 局部电性提取
│   │   ├── lmdb_dataset.py           # 高吞吐单构象与多构象集合 (Set) LMDB 数据集及刚体姿态微扰增强器
│   │   └── splits.py                 # Random / Bemis-Murcko OSDA Scaffold OOD / Zeolite Topology OOD 划分器
│   │
│   ├── models/
│   │   ├── physics_basis.py          # 多项式包络球贝塞尔 RBF + 软截断 vdW 色散-排斥物理先验核
│   │   ├── decoupled_attention.py    # HH / GG / HG / GH 三域四通道解耦图注意力与 SwiGLU 更新层
│   │   ├── guest_readout.py          # 客体跨界上下文提取与原子级结合能广延性分解读出层
│   │   ├── boltzmann_pool.py         # 位阻置信门控 + 可学习逆温度玻尔兹曼系综池化层 (支持 K=1 退化与 K>1 变长掩码)
│   │   ├── hge_former.py             # HGE-Former 端到端主模型封装 (集成单构象骨干与多构象聚合器)
│   │   └── baselines/                # 统一接口封装的对比模型库
│   │       ├── descriptor_xgb.py     # RDKit WHIM/GETAWAY + Zeo++ 几何特征 + XGBoost
│   │       └── crystal_gnns.py       # CGCNN, SchNet, DimeNet++, ALIGNN, Matformer, Periodic-GT 统一适配器
│   │
│   ├── engine/
│   │   ├── losses.py                 # 双单位 Huber 损失 + 同批次成对排序一致性损失 (Pairwise Ranking Loss)
│   │   ├── trainer_stage1.py         # 单构象骨干预训练引擎 (AMP bf16, 梯度累积, 云盘每轮保存 best/last.ckpt)
│   │   └── trainer_stage2.py         # 多构象系综微调引擎 (分层学习率, 逆温度 beta 监控与防坍缩保护)
│   │
│   ├── screening/
│   │   ├── stage1_filter.py          # 多进程 230 万季铵盐理化、SA Score 与孔腔三维包围盒体积占据率初筛
│   │   ├── stage2_void_runner.py     # 跨进程调用 /opt/envs/void_env 批量生成 K=8 对接构象并做 HGE-Former 精排 + Tanimoto 新颖度过滤
│   │   └── stage3_gulp_verifier.py   # 封装 GULPy + GULP 6.2 Dreiding 力场自动化结构弛豫与真实结合能计算
│   │
│   └── visualization/
│       ├── font_config.py            # 《中国科学：技术科学》宋体 + Times New Roman 出版级绘图样式初始化
│       ├── paper_plots.py            # 一键生成正文图 1 ~ 图 7 (导出 600 DPI PNG/TIFF 与可编辑 PDF/SVG)
│       └── latex_tables.py           # 自动汇总实验 CSV 导出中文三线表 (Markdown + LaTeX booktabs + Excel)
│
├── scripts/                          # 供 subprocess 或命令行独立调用的执行入口
│   ├── run_void_worker.py            # 运行在独立 VOID Python 环境内的对接子脚本 (零 PyTorch 依赖!)
│   ├── run_gulp_worker.py            # 批量并发调用 GULPy 执行力场优化并捕获超时异常的守护脚本
│   └── export_reference_zeoformer.py # 仅开发期辅助参考 Zenodo 15696430 数据格式对齐使用 (不进入正式模型依赖)
│
├── notebooks/                        # 7 个全流程 Colab 实验笔记本 (均支持 RUN_MODE="smoke" | "full")
│   ├── 00_env_and_smoke_test.ipynb           # 环境构建缓存 + 64样本过拟合 + 5000样本 Go/No-Go 全链路预演
│   ├── 01_data_prep_and_cache.ipynb          # 数据下载、主客体校验、四种数据划分冻结与 LMDB 图缓存生成
│   ├── 02_train_hge_backbone.ipynb           # Stage 1 主模型在 Random / OSDA-OOD / Zeolite-OOD 上的训练与评估
│   ├── 03_train_ensemble_and_ablation.ipynb  # Stage 2 多构象玻尔兹曼微调、K 敏感性实验与 6 组消融实验
│   ├── 04_benchmark_baselines.ipynb          # 7 个对比基线模型统一训练评估与性能汇总对比
│   ├── 05_virtual_screening_2m.ipynb         # 230 万虚拟库三阶漏斗筛选 + Top 60 候选分子 GULP 6.2 力场验证
│   └── 06_interpretability_and_figures.ipynb # 原子能量贡献可解释性分析 + 7 张论文正文大图与三线表一键出图
│
└── docs/                             # 项目设计文档与提示词规范
    ├── 01_TECHNICAL_SCHEME.md
    ├── 02_REPO_ARCHITECTURE.md
    └── 03_PROMPTS_FOR_NEON.md
```

---

## 二、Google Drive 云盘持久化目录结构

Colab 每次挂载 `/content/drive` 后，所有持久资产全部存放在云盘固定根目录 `/content/drive/MyDrive/Zeolite_OSDA_Project/` 下：

```text
/content/drive/MyDrive/Zeolite_OSDA_Project/
├── tools/
│   ├── gulp-6.2.tgz                  # 【需用户手动上传一次】本地已有的 GULP 6.2 源码包 (约 10.2 MB)
│   └── gulp_compiled/                # 00 号笔记本首次编译生成的 Linux x86_64 gulp 可执行文件及 Libraries/ 力场库
├── envs/
│   └── void_env_py38.tar.gz          # 00 号笔记本首次编译打包的独立 VOID + Zeo++ + Voro++ 环境包
├── raw_data/
│   ├── osdb/                         # OSDB 原始结构与能量表
│   ├── zenodo_15657107/              # 扩展复合物与生成分子 OOD 测试子集
│   ├── iza_cifs/                     # IZA 标准纯硅分子筛骨架 CIF 库
│   └── zeobind_2m/                   # Nat. Comput. Sci. 2025 的 230 万虚拟季铵盐分子 SMILES/属性表
├── processed_lmdb/
│   ├── smoke_5k.lmdb                 # 5,000 样本初步验证高速缓存
│   ├── osdb_full_single.lmdb         # 11.2 万全量单构象 MIC 周期异质图缓存
│   ├── multi_pose_sets_k8.lmdb       # 多构象集合微调与抗噪评估缓存
│   └── splits_frozen_seed42.json     # 严格冻结的 Random / OSDA-OOD / Zeo-OOD 样本索引表
├── checkpoints/
│   ├── smoke/
│   ├── hge_stage1/                   # 按划分存放 best_mae.ckpt 与 last_resume.ckpt
│   ├── hge_stage2_boltzmann/
│   ├── ablations/                    # model_A ~ model_F 权重
│   └── baselines/                    # 各对比模型权重
├── screening_runs/
│   ├── stage1_filtered_candidates.parquet
│   ├── stage2_void_poses_tar/        # 候选分子对接生成的三维 CIF 归档
│   ├── stage2_hge_ranked_top100.csv
│   └── stage3_gulp62_verified_top60.csv
└── paper_outputs/
    ├── metrics_summary/              # 所有实验原始预测 CSV 与统计显著性 JSON
    ├── figures_600dpi/               # 图 1 ~ 图 7 的 PDF / SVG / PNG / TIFF
    └── tables_latex/                 # 可直接粘贴进论文手稿的三线表
```

> **重要 I/O 加速设计（防云盘小文件卡死）**：Google Drive 通过 FUSE 网络文件系统挂载，直接高频随机读取十万个小文件会导致 GPU 利用率跌至 `< 10%`。因此 `src/utils/colab_sync.py` 必须实现 `stage_lmdb_to_local_ssd()` 函数：每个训练 Notebook 启动时，先用单文件顺序拷贝（耗时仅 15～30 秒）把云盘中的 `.lmdb` 拷入 Colab 实例本地高速磁盘 `/content/local_ssd_cache/`，而模型权重与日志仍直接写回云盘！

---

## 三、本地 VS Code + GitHub + Colab 热更新标准工作流

### 3.1 首次启动准备（仅需操作 1 次，约 10 分钟）
1. **上传 `gulp-6.2.tgz` 至谷歌云盘**：打开网页版 Google Drive，新建文件夹 `Zeolite_OSDA_Project/tools/`，将本地 `d:\python_project\zeolite crystal\gulp-6.2.tgz` 拖入上传（因 GULP 含学术授权协议且体积 10 MB，切勿推送至公开 GitHub 仓库，`.gitignore` 已默认屏蔽 `*.tgz`）。
2. **创建 GitHub 私有或公开仓库**：在本地 `d:\python_project\zeolite crystal` 待 Gemini Neon 生成全部代码后执行：
   ```powershell
   git init
   git branch -M main
   git add .
   git commit -m "feat: initialize HGE-Former architecture and Colab experiment suite"
   git remote add origin https://github.com/<你的用户名>/zeolite-osda-hge.git
   git push -u origin main
   ```
   *(注：若设为 Private 私有仓库，在 Colab 中使用 GitHub Fine-grained Personal Access Token 克隆即可)*。
3. **VS Code 连接 Colab 服务器**：
   - 在本地 VS Code 安装官方 **Google Colab** 扩展（或直接打开仓库内的 `notebooks/00_env_and_smoke_test.ipynb`，右上角 `Select Kernel` → `Colab` → 选择 `CPU High-RAM` 或 `L4 GPU`）。
   - **关于谷歌云盘挂载的兼容性保障**：注意在浏览器端打开 Colab 时 `google.colab.drive.mount('/content/drive')` 原生弹窗授权；若通过 VS Code Colab 扩展连接内核时遇到部分版本不支持交互式 Drive 弹窗，我们在 `src/utils/colab_sync.py` 中内置了双通道支持：① 优先调用 `drive.mount('/content/drive')`；② 提供 `rclone` / Google Drive API OAuth Token 一键挂载备用函数，确保无论在浏览器 Colab 还是 VS Code 远程内核中都能稳定读写云盘！

### 3.2 日常迭代热更新闭环（本地改代码 → Push → Colab 秒级生效）
每个 Notebook 顶部均固定包含如下标准三单元格头部（由 Gemini Neon 统一写入全部 7 个 `.ipynb`）：

```python
# === Cell 1: 挂载谷歌云盘与初始化持久化目录 ===
import os, subprocess, sys

try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except Exception as e:
    print(f"提示: 若在 VS Code 内核中需令牌挂载，请运行备用挂载器: {e}")

DRIVE_ROOT = "/content/drive/MyDrive/Zeolite_OSDA_Project"
os.makedirs(DRIVE_ROOT, exist_ok=True)

# === Cell 2: GitHub 代码自动克隆 / 一键拉取热更新 ===
REPO_URL = "https://github.com/<你的用户名>/zeolite-osda-hge.git"  # 支持填入带只读 Token 的私有地址
REPO_DIR = "/content/zeolite-osda-hge"

if not os.path.exists(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

%load_ext autoreload
%autoreload 2
print("代码已同步至最新 GitHub 提交，模块热重载已开启！")

# === Cell 3: 实验模式一键切换 ("smoke" 初步验证 | "full" 全量论文实验) ===
RUN_MODE = "smoke"   # 初步验证通过后，仅需将此处改为 "full" 重新运行即可！
RESUME = True        # Colab 断连重连后自动从云盘最新 last_resume.ckpt 接着训练
```

当你在本地 VS Code 修改了 `src/models/` 下的任何模型公式或画图配色后：
1. 本地终端执行 `git commit -am "fix: adjust bessel cutoff" ; git push`；
2. 在连接着 Colab GPU 的 Notebook 中**重新运行一下 Cell 2**（耗时 1 秒），得益于 `%autoreload 2`，无需重启内核、无需重新加载几十 GB 的数据集缓存，新代码立刻在云端 GPU 生效！

---

## 四、VOID 与 GULP 6.2 在 Colab 上的无冲突隔离机制

1. **为什么 VOID 不能装进主 PyTorch 环境**：
   - `VOID` 依赖 `Voro++` 与 `Zeo++` 的底层 C++ 编译扩展以及旧版 `Cython` / `NetworkX API`，强行塞入 Colab 自带的 Python 3.10/3.11 + PyTorch 2.x 环境会引发 C++ ABI 与 `pymatgen/numpy` 版本死锁。
   - **解决方案**：`envs/build_void_isolated.sh` 自动下载单文件版 `micromamba`（仅 10 MB，无需重启 shell），在 `/opt/envs/void_env` 创建完全独立的低版本环境，自动打补丁修改 `Zeo++` Makefile 完成编译并安装 `VOID`，随后将整个 `/opt/envs/void_env` 压缩备份到云盘 `envs/void_env_py38.tar.gz`。
   - **跨环境调用协议**：主程序 `src/screening/stage2_void_runner.py` 通过文件队列（输入 JSON 清单 + CIF 目录）以 `subprocess.run(["/opt/envs/void_env/bin/python", "scripts/run_void_worker.py", ...])` 调用，标准输入输出全解耦，永不冲突。
2. **GULP 6.2 与 GULPy 对接协议**：
   - `envs/build_gulp62.sh` 检测云盘 `tools/gulp_compiled/gulp` 是否存在；若不存在，则安装 `gfortran` 解压 `tools/gulp-6.2.tgz`，进入 `Src/` 执行 `./mkgulp` 编译生成原生 Linux 可执行程序，连同 `Libraries/`（含 `dreiding.lib`）拷回云盘。
   - 运行时自动注入环境变量 `GULP_LIB=/content/drive/MyDrive/Zeolite_OSDA_Project/tools/gulp_compiled/Libraries`，`GULPy` 通过指定 `gulp_path` 调用并行进程池（`concurrent.futures.ProcessPoolExecutor`，设单任务硬超时 `timeout=240s` 防止极少数畸形初始构象优化卡死整批筛选任务）。
