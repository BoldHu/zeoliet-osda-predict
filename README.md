# ZeoHGE：主客体解耦多构象周期图变换器（HGE-Former）

本项目实现面向分子筛-有机结构导向剂（OSDA）体系的 **HGE-Former（Host–Guest Ensemble Periodic Graph Transformer，包名 `zeohge`）**，覆盖单构象物理场解耦建模、多构象正则系综玻尔兹曼聚合、分布外（OOD）泛化基准评测以及 230 万虚拟季铵盐分子库三阶漏斗筛选与 GULP 6.2 力场闭环验证。

- **GitHub 代码仓库**：`https://github.com/BoldHu/zeoliet-osda-predict.git`
- **Google Drive 持久目录**：`/content/drive/MyDrive/Zeolite_OSDA_Project/`

---

## 一、核心技术路线与目录结构

项目采用**代码与数据彻底分离**的工程架构：轻量级源代码、YAML 配置、环境脚本与 Colab Notebook 由 GitHub 管理；原始数据集、LMDB 图缓存、预编译隔离环境包、训练断点权重与 600 DPI 论文图表统一持久化至 Google Drive。

```text
zeolite-osda-hge/
├── configs/           # 6 份统一 YAML 配置（路径、Smoke/Full、Model A~F 消融、基线、230 万库筛选）
├── envs/              # Colab 主环境安装、VOID 隔离编译、GULP 6.2 编译与 15 秒缓存恢复脚本
├── src/               # Python 包 zeohge（utils / data / models / engine / screening / visualization）
├── scripts/           # 独立跨进程工作脚本（VOID 对接子进程、GULP 6.2 力场守护进程）
├── notebooks/         # 00 ~ 06 共 7 个全流程实验 Notebook（支持 RUN_MODE="smoke" | "full"）
└── docs/              # 技术方案、仓库规范与研发提示词
```

---

## 二、首次启动完整步骤（本地 VS Code + GitHub + Colab + Google Drive）

### 第 1 步：上传 `gulp-6.2.tgz` 至 Google Drive（仅需执行 1 次）

1. 在网页版 Google Drive 根目录创建文件夹：`Zeolite_OSDA_Project/tools/`。
2. 将本地工作区根目录中的 `gulp-6.2.tgz` 手动上传至：
   ```text
   /MyDrive/Zeolite_OSDA_Project/tools/gulp-6.2.tgz
   ```
3. **注意**：`.gitignore` 已屏蔽 `gulp-6.2.tgz` 及所有 `*.tgz`、`*.lmdb`、`*.ckpt`，切勿将大文件或受许可约束的源码包提交至 GitHub。

### 第 2 步：本地仓库初始化并推送至 GitHub

在本地工作区（`d:\python_project\zeolite crystal`）打开 PowerShell 终端执行：

```powershell
git init
git branch -M main
git status   # 确认 gulp-6.2.tgz 未被追踪
git add .
git commit -m "feat: initialize Phase 1 infrastructure, configs, and Colab env scripts"
git remote add origin https://github.com/BoldHu/zeoliet-osda-predict.git
git push -u origin main
```

本地如需编辑调试与运行单元测试，可安装可编辑包：

```powershell
pip install -e .
```

### 第 3 步：在 VS Code 或浏览器中连接 Google Colab 运行时

- **方式 A（推荐：本地 VS Code + 官方 Google Colab 扩展）**
  1. 在 VS Code 扩展商店安装官方 **Google Colab** 扩展。
  2. 打开 `notebooks/00_env_and_smoke_test.ipynb`，点击右上角 `Select Kernel` → `Colab` → 选择对应硬件实例（环境编译与数据预处理选 **CPU High-RAM**，模型训练选 **L4 GPU** 或 **A100 GPU**）。
  3. 若当前 VS Code 扩展版本不支持交互式 `google.colab.drive.mount` 授权弹窗，`src/utils/colab_sync.py` 已提供 `rclone` 备用挂载接口，或先在浏览器 Colab 中运行 00 号笔记本完成一次性编译缓存。
- **方式 B（浏览器 Google Colab）**
  1. 在浏览器打开 `https://colab.research.google.com`，从 GitHub 导入仓库 `BoldHu/zeoliet-osda-predict` 中的 `notebooks/00_env_and_smoke_test.ipynb`。
  2. 依次执行顶部三个标准控制单元格（挂载 Drive → 克隆/拉取最新代码并启用 `%autoreload 2` → 设置 `RUN_MODE` 与 `RESUME`）。

### 第 4 步：首次构建与持久化隔离环境（约 15～20 分钟，后续复用仅需 15 秒）

在 Colab 实例中拉取仓库后，按顺序运行以下脚本：

```bash
# 1. 补齐 Colab 主训练环境依赖（PyG、pymatgen、ase、rdkit、lmdb 与 Noto Serif CJK SC 字体）
bash envs/setup_main_pytorch.sh

# 2. 使用 micromamba 在 /opt/envs/void_env 构建独立 VOID + Voro++ + Zeo++ 环境并打包至云盘
bash envs/build_void_isolated.sh

# 3. 从云盘 tools/gulp-6.2.tgz 编译 GULP 6.2 二进制并连同 Libraries/ 备份至云盘
bash envs/build_gulp62.sh
```

此后每次新开 Colab 会话，无需重新编译，执行以下单条命令即可在约 15 秒内完成全部环境恢复：

```bash
bash envs/setup_main_pytorch.sh
bash envs/restore_cached_envs.sh
```

---

## 三、日常热更新与防断连训练工作流

1. **本地修改 → 云端秒级生效**：在本地 VS Code 修改 `src/` 或 `configs/` 后执行 `git commit -am "..." ; git push`；在 Colab Notebook 中仅重新运行 **Cell 2（Git Pull）**，得益于 `%autoreload 2`，无需重启内核或重载本地 SSD 中的 LMDB 缓存。
2. **本地 SSD 顺序缓存加速**：训练启动时 `src/utils/colab_sync.py` 自动将云盘 `.lmdb` 顺序拷贝至 `/content/local_ssd_cache/`，规避 Google Drive FUSE 随机小文件 I/O 瓶颈。
3. **原子写盘与断连零损失续跑**：每个 Epoch 结束均采用 `.tmp` + `os.replace` 原子方式更新云盘上的 `last_resume.ckpt`、`best_mae.ckpt` 与 `history.jsonl`。Colab 断开重连后保持 `RESUME = True` 即可原地接续训练。

---

## 四、全流程实验执行顺序

建议所有笔记本先以 `RUN_MODE = "smoke"` 完成端到端预演并确认 Go/No-Go 指标全部通过（PASS），再切换至 `RUN_MODE = "full"` 运行全量实验：

1. `notebooks/00_env_and_smoke_test.ipynb`：环境构建/恢复、64 样本过拟合检验、5,000 样本 Go/No-Go 核验。
2. `notebooks/01_data_prep_and_cache.ipynb`：OSDB / Zenodo / IZA / ZeoBind 数据获取、配对级防泄露划分与 LMDB 构建。
3. `notebooks/02_train_hge_backbone.ipynb`：Stage 1 单构象骨干在 Random、OSDA-Scaffold OOD 与 Zeolite-Topology OOD 上的训练评估。
4. `notebooks/03_train_ensemble_and_ablation.ipynb`：Stage 2 多构象玻尔兹曼微调、构象数 $K$ 敏感性实验与 Model A～F 消融对比。
5. `notebooks/04_benchmark_baselines.ipynb`：7 组基线模型（XGBoost-Desc、CGCNN、SchNet、DimeNet++、ALIGNN、Matformer、Periodic-GT）统一评测。
6. `notebooks/05_virtual_screening_2m.ipynb`：230 万虚拟季铵盐分子库三阶漏斗筛选（CHA / AEI 双目标相）与 Top 60 GULP 6.2 力场验证。
7. `notebooks/06_interpretability_and_figures.ipynb`：原子级能量分解可解释性分析与出版级 600 DPI 图表、中文三线表一键导出。
