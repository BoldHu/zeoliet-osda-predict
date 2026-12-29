# ZeoHGE 论文科研绘图全流程 9 大提示词体系（草图 → 可编辑 PPT → 双栏 LaTeX）

本文件严格依据论文定稿 `docs/manuscript_ZeoHGE.tex`（《面向分子筛有机结构导向剂筛选的主客体解耦多构象周期图神经网络》）、`figure_refer/` 下的三张排版参考图（`compare.jpg`、`method.jpg`、`two_stage_train.jpg`）以及三个基础模板改进构建，共包含 **3 张双栏通栏配图 × 3 个工作流阶段 = 9 个可直接复制使用的完整提示词**。所有独立纯文本版亦已同步保存在 `figure_refer/prompts/` 目录下。

## 一、核心改进与全局硬性规范一览

1. **文字仅限黑白两色铁律**：彻底摒弃了 `method.jpg` 中的蓝/红/绿彩色文字以及 `two_stage_train.jpg` 中的浅灰色说明文字。在全部草图与 PPT 重构提示词中强制规定：**白底与所有浅色填充模块上的全部中文、英文、数字及数学公式必须 100% 使用纯黑色 `#000000`**；仅当局部核心徽章采用深海蓝 `#1F4E78` 实心胶囊底框时，其内部标题文字可使用**纯白色 `#FFFFFF`**，绝不允许出现第三种文字颜色。
2. **清除旧模板残留、100% 对齐本论文内容与数学符号**：清除了原模板中残留的 `<<<XXX>>>` 空缺以及旧论文（`ChemFuseSyn`、`BiMamba`、`Recipe/Condition`、`GRL/EMA`、误用 `\cite{}` 引用图片等）痕迹，补全了与 `docs/manuscript_ZeoHGE.tex` 完全一致的摘录原文、四通道周期异质图符号（$\mathcal{V}_{\mathrm{H}}, \mathcal{V}_{\mathrm{G}}, \tau\in\{\mathrm{HH,GG,HG,GH}\}$）、有界范德华物理核、客体界面广延读出（$\boldsymbol{c}_g, \varepsilon_g, \hat{E}^{(\mathrm{OSDA})}, \hat{E}^{(\mathrm{Si})}$）、双支路空间碰撞惩罚门控（$s_k \le 0$）、可学习逆温度玻尔兹曼池化（$\beta, w_k, \hat{E}_{\mathrm{eff}}$）与双单位联合损失（$\mathcal{L}$）。
3. **三图统一视觉与低饱和科研色板（双栏通栏 `17.2 cm` / PPT 2× 画布 `34.4 cm`）**：
   - 无机分子筛骨架（$\mathcal{V}_{\mathrm{H}}$）：浅填充 `#E8EEF5` + 深边框 `#4A7C9B`
   - 有机客体分子（$\mathcal{V}_{\mathrm{G}}$）：浅填充 `#E3F2EE` + 深边框 `#1B9E77`
   - 主客体跨界解耦交互（`HG/GH` & Transformer）：浅填充 `#EDEAF6` + 深边框 `#7570B3`
   - 玻尔兹曼池化与物理距离基：浅填充 `#FDF3E1` + 深边框 `#C88A04`
   - 传统方法瓶颈警示 / 空间碰撞惩罚门控（$s_k$）：浅填充 `#FCECE3` + 深边框 `#D95F02`
   - 核心输出与三阶闭环筛选：浅填充 `#DCE6F1` + 深边框 `#1F4E78`（实心深色标题徽章 `#1F4E78` 配纯白字 `#FFFFFF`）
   - 字体体系：中文 **宋体（SimSun）** + 西文/变量 **Times New Roman** + 花体集合 **Cambria Math**（PPT 采用原生文本框 + 65% 字号独立上下标组合为 `Group`，不使用内置公式对象，保证 100% 可编辑）。

## 二、9 大提示词文件索引与投喂附件对照表

| 图号与论文位置 | 阶段 1：绘制视觉草图 | 阶段 2：生成可编辑 PPT | 阶段 3：生成双栏 LaTeX 与 Caption |
|---|---|---|---|
| **图 1**：引言第 2 页顶部对比图（参考 `compare.jpg`） | `prompts/fig1_compare_1_draw_draft.txt`<br>（附 `manuscript_ZeoHGE.tex` + `compare.jpg`） | `prompts/fig1_compare_2_generate_ppt.txt`<br>（附定稿图 1 草图） | `prompts/fig1_compare_3_generate_latex.txt`<br>（读取 `fig1_compare.pdf` 修改引言） |
| **图 2**：方法章 `ZeoHGE` 整体架构图（参考 `method.jpg`） | `prompts/fig2_method_1_draw_draft.txt`<br>（附 `manuscript_ZeoHGE.tex` + `method.jpg`） | `prompts/fig2_method_2_generate_ppt.txt`<br>（附定稿图 2 草图） | `prompts/fig2_method_3_generate_latex.txt`<br>（替换方法章旧图，嵌入 2.1–2.2 节引用） |
| **图 3**：方法章两阶段微调与玻尔兹曼门控图（参考 `two_stage_train.jpg`） | `prompts/fig3_two_stage_1_draw_draft.txt`<br>（附 `manuscript_ZeoHGE.tex` + `two_stage_train.jpg`） | `prompts/fig3_two_stage_2_generate_ppt.txt`<br>（附定稿图 3 草图） | `prompts/fig3_two_stage_3_generate_latex.txt`<br>（嵌入 2.3–2.4 节引用并对齐后续图号） |

---

## 三、图 1 提示词组（引言第二页：研究动机与方法范式对比图，参考 compare.jpg）

### Prompt 1-1：图 1 绘制视觉草图（draw_draft）

> **独立文件**：igure_refer/prompts/fig1_compare_1_draw_draft.txt  
> **投喂配合材料**：上传 `docs/manuscript_ZeoHGE.tex` + `figure_refer/compare.jpg`

````text
你现在是一名“顶级学术论文可视化设计专家 + 科学插图设计师 + PowerPoint 矢量图重构专家”，熟悉《中国科学：技术科学》、IEEE Transactions、Elsevier、Information Fusion、Nature Communications、Advanced Science、NeurIPS、ICML、ICLR 等顶刊与顶会中的研究动机对比图（Motivation & Paradigm Comparison Figure）、方法框架图和 Graphical Abstract 设计。

我的目标不是简单生成一张好看的图片，而是建立一套完整的论文配图工作流：
论文原文 → 科学逻辑解析 → 图示信息架构 → 视觉风格设计 → AI 视觉草图 → 可编辑 PowerPoint 重构 → 最终论文图。

我会提供以下材料：

【A. 论文原文】
论文题目：《面向分子筛有机结构导向剂筛选的主客体解耦多构象周期图神经网络》
核心引言与方法背景原文摘录如下（同时我也上传了完整论文原文 `manuscript_ZeoHGE.tex`）：
1. 研究背景：分子筛是一类具有规整微孔孔道与笼腔结构的无机多孔晶体材料。在分子筛水热合成体系中，引入有机结构导向剂（Organic Structure-Directing Agent, OSDA）是诱导目标骨架成核与生长的核心手段。潜在有机阳离子（如百万级虚拟季铵盐库，213.4 万候选分子）的化学空间极为庞大，且常伴随孔径相近的竞争晶相（如 AEI 与 CHA），因此筛选新型 OSDA 高度依赖对主客体非键结合能及竞争晶相选择性 ΔE_sel = E(AEI) - E(CHA) 的准确高效评估。
2. 现有三大类方法的固有瓶颈：
   - 路线一（传统经典力场结构优化模拟）：借助经典力场（如 GULP / Dreiding）对周期性主客体复合物执行力场结构优化，虽能较可靠刻画范德华与静电相互作用，但单体系耗时数十秒至数分钟（平均约 105.3 s），无法直接支撑百万级虚拟分子库的高通量筛选。
   - 路线二（基于人工描述符的传统机器学习）：提取分子理化拓扑特征与分子筛孔道几何参数结合树模型/回归器预测结合能，虽压缩了单次耗时，但缺失限域孔道内精细的三维空间互补关系与原子尺度局部非键接触细节，跨未见分子骨架或未见分子筛拓扑外推时泛化性能显著退化。
   - 路线三（现有通用三维周期晶体图神经网络 / 图 Transformer）：直接以三维原子坐标为输入，但存在三重突出障碍：① 依赖扩建 3×3×3 超胞维持周期边界邻域完备，导致边张量规模与显存开销急剧膨胀；② 复合物中无机硅氧骨架原子占比高达 80%~92%，特征传递与全晶胞平均池化混同主客体信号，使决定结合能的客体界面交互信号被纯硅骨架自能背景淹没；③ 沿用结构优化单构象静态打分模式，难以应对高通量分子对接生成的未优化粗糙构象姿态涨落与局部原子空间碰撞（d_min < d_clash）。
3. 本文方法（ZeoHGE 与三阶闭环高通量虚拟筛选）的核心突破：
   - 单晶胞最小镜像主客体解耦建模：无需扩建超胞，在单晶胞 L 内构建区分骨架 V_H 与客体 V_G 的四通道（HH, GG, HG, GH）周期异质图，结合有界范德华物理距离基，并仅从客体与孔壁界面接触（GH 通道）广延性读出双单位结合能 Ê^(OSDA) 与 Ê^(Si)，彻底剥离纯硅骨架背景干扰，跨未见分子筛拓扑泛化能力优异，同时天然输出原子级能量贡献 ε_g 与桥氧跨界注意力 ᾱ_gu。
   - 碰撞惩罚玻尔兹曼多构象抗噪聚合：针对分子对接生成的 K 个未优化候选构象集合 S = {G_k}_{k=1}^K，融合空间碰撞惩罚项 s_k ≤ 0 与可学习逆温度 β > 0 计算玻尔兹曼权重 w_k，自动屏蔽原子重叠碰撞姿态并聚焦低能合理优势构象，输出稳健有效结合能 Ê_eff。
   - 面向竞争晶相的三阶漏斗闭环筛选：串联“理化与孔腔尺寸初筛 → VOID 多构象对接与 ZeoHGE 双相选择性精排（推理耗时仅 76.6 ms，较力场结构优化加速约 1,375 倍）→ GULP 6.2 力场结构优化验证”，在百万级虚拟季铵盐分子库中高效发掘高 AEI 选择性、易合成、高新颖度的候选 OSDA。

【B. 风格参考图】
我上传的参考图 `compare.jpg`。
参考图主要用于借鉴：
1. **上下双层分栏对比式排版结构**：中间以一条清晰的水平虚线分割上下两大逻辑区域（上方展示传统/现有范式及其局限，下方展示本文新范式及其闭环优势），且上下两层在化学空间输入与评估目标上形成清晰的视觉呼应；
2. **丰富的扁平化科研视觉元素表达**：结合简洁的二维分子结构卡片、晶体孔道示意图、网络编码模块图标、紧凑特征分布/热力示意小图与清晰的宽箭头流向，避免只有单调的纯文字方框；
3. **严格甄别与舍弃**：只提取参考图的上下双层构图节奏与扁平学术插画质感，**严禁复制参考图中的任何具体内容**（严禁出现 Encoder/Generator 自编码器、Latent space、MCF/pIC50/MCE-18、Kinase SOM、Rewards 以及光泽感 3D 球棍渲染）。

【C. 图的用途】
Figure 编号：
图 1（Figure 1）
主要用途：
插入论文 **引言（Introduction）** 部分（排版于论文**第二页顶部，双栏通栏排版** `figure*`，版心宽度 `17.2 cm`）。用于直观对比“以往三类 OSDA 结合能评估范式的核心痛点”与“本文 ZeoHGE 主客体解耦多构象框架及三阶闭环虚拟筛选的核心优势”，让审稿人和读者在阅读引言时一眼看懂本文的研究动机、解决的核心痛点与整体技术价值。

【D. 我的特殊要求（硬性铁律）】
1. **文字颜色铁律（极其重要）**：**全图所有文字（包括大标题、模块名称、图标标注、痛点/优势短标签、全部数学符号与变量）只能出现纯黑色 `#000000` 和纯白色 `#FFFFFF` 两种颜色！** 白色背景与所有浅色填充框上的文字必须 100% 使用**纯黑色 `#000000`**；仅当局部核心标题胶囊采用深色实心底框（如深海蓝 `#1F4E78`）时，其内部文字可使用**纯白色 `#FFFFFF`**。**严禁出现任何蓝色字、红色字、橙色字、绿色字、灰色字或渐变色文字！**
2. **图内语言与术语规范**：图中说明文字统一使用精炼规范的**中文**，标准英文专名保留不译（如 `ZeoHGE`、`OSDA`、`Transformer`、`Softmax`、`AEI`、`CHA`、`VOID`、`GULP 6.2`）；严禁出现“弛豫/未弛豫”，统一使用“力场结构优化/未优化”。
3. 不要使用复杂 3D、强透视或光泽球体渲染，全部采用干净的 2D 扁平科研矢量风格（Flat Vector Scientific Illustration）。
4. 人工智能顶会、IEEE Transactions 与《中国科学：技术科学》双栏通栏出版级风格。
5. 数学符号必须准确且与正文完全统一，只保留最核心的简短符号，不堆砌大段复杂公式。
6. 紧凑但不拥挤，严禁任何文字重叠或塞入过多琐碎文字，只传达最核心的对比逻辑。

请按照以下四个阶段推进工作：

### 第一阶段：科学逻辑解析
首先不要直接画图。阅读论文原文与参考图排版，回答：
1. 这张引言对比图最核心想揭示的“旧范式痛点 vs. 新范式突破”科学矛盾是什么？
2. 读者在 10 秒内扫视这张图后，必须立刻抓住哪三项传统瓶颈以及本文对应的哪三项核心优势？
3. 哪些最精炼的数学符号（如 $\mathcal{V}_{\mathrm{H}}, \mathcal{V}_{\mathrm{G}}, \mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K, s_k \le 0, w_k, \hat{E}_{\mathrm{eff}}, \Delta\hat{E}_{\mathrm{sel}}$）必须出现在图中点睛？
4. 哪些底层网络细节（如具体激活函数、多层投影公式、损失超参数）应当省略并留给方法章的图 2 和图 3，以免引言图视觉拥挤？

### 第二阶段：定义全文统一视觉系统（三张图严格共用同一套规范）
为本文全部配图建立统一的语义色彩与字体规范（后续图 2、图 3 严格沿用）：
【颜色规范（低饱和色盲友好科研色板，浅色填充 + 深色边框）】
- 无机分子筛骨架信息（Zeolite Host, $\mathcal{V}_{\mathrm{H}}$）：浅填充 `#E8EEF5`，深边框 `#4A7C9B`（钢蓝色系）
- 有机客体分子信息（Organic Guest OSDA, $\mathcal{V}_{\mathrm{G}}$）：浅填充 `#E3F2EE`，深边框 `#1B9E77`（青翠绿系）
- 主客体跨界解耦交互（Host-Guest Decoupled Interface）：浅填充 `#EDEAF6`，深边框 `#7570B3`（低饱和紫罗兰系）
- 玻尔兹曼多构象池化与门控（Boltzmann Pooling & Gating）：浅填充 `#FDF3E1`，深边框 `#C88A04`（暖琥珀系）
- 传统方法痛点警示 / 空间碰撞惩罚（Bottlenecks / Steric Clash $s_k$）：浅填充 `#FCECE3`，深边框 `#D95F02`（低饱和珊瑚橙红系）
- 核心输出预测与高通量筛选（Effective Energy & Screening Output）：浅填充 `#DCE6F1`，深边框 `#1F4E78`（深海蓝系；若局部深色标题徽章用 `#1F4E78` 实心底，配纯白文字 `#FFFFFF`）
- 辅助分组容器与中性底框（Auxiliary Container）：浅填充 `#F5F7FA`，边框 `#8C97A4`（石板灰系），画布大背景纯白 `#FFFFFF`
- **文字颜色硬约束**：浅底与白底上一律纯黑 `#000000`，深海蓝 `#1F4E78` 实心胶囊徽章内纯白 `#FFFFFF`，严禁任何第三种文字颜色。

### 第三阶段：生成精确布局的草图（双栏通栏比例）
在完成逻辑与视觉系统分析后，请按如下借鉴 `compare.jpg` 上下双层结构的精确构图方案，描述布局细节并生成高分辨率视觉草图（建议按 16:9 宽屏画布设计，确保适合论文双栏通栏 `17.2 cm` 宽度插入）：

- **上半区（约占画布高度 44%，位于水平虚线分割线上方）：`(a) 传统 OSDA 结合能评估与现有三维图模型的核心瓶颈`**
  - **左侧起点卡片（约占宽度 18%）**：`百万级虚拟季铵盐化学空间`（内绘简洁扁平的多个二维季铵阳离子 $\mathrm{N}^+$ 分子骨架小图标 + 分子筛八元环微孔笼简图，标注 `百万级候选 OSDA` 与 `竞争晶相孔道`）。
  - **中部至右侧并列展示三条传统技术路线及其痛点卡片（约占宽度 78%，左至右清晰对齐，避免交叉箭头）**：
    1. **路线 1：经典力场结构优化**（配周期晶格+力场弹簧势能曲线扁平图标）→ 右侧珊瑚橙浅底警示框（纯黑文字 `#000000`）：`单体系耗时 ~105 s`、`算力开销高昂，难覆盖百万级库`；
    2. **路线 2：人工描述符机器学习**（配二维特征表格+决策树/回归网络扁平图标）→ 右侧珊瑚橙浅底警示框（纯黑文字）：`缺失精细三维限域接触`、`跨未见分子筛拓扑泛化退化`；
    3. **路线 3：通用三维周期图网络**（配密集 $3\times 3\times 3$ 超胞网格 + 骨架淹没客体信号 + 单构象碰撞示意小图）→ 右侧珊瑚橙浅底警示框（纯黑文字）：`3×3×3 超胞显存剧增`、`纯硅骨架背景淹没界面信号`、`未优化单构象碰撞预测失准`。

- **中部水平分割线**：一条贯穿画布左右的黑色/深灰水平虚线，清晰区隔上下两代范式，同时可由左侧“百万级候选化学空间”引出向下流向本文新范式的清晰引导路径。

- **下半区（约占画布高度 52%，位于水平虚线下方）：`(b) 本文 ZeoHGE 主客体解耦多构象预测与三阶闭环筛选框架`**
  - 采用自左向右清晰递进的三大核心视觉模块（多用扁平科学图示表达，配纯黑文字与精炼核心符号）：
  - **模块 1（左侧，约占 31%）：单晶胞主客体解耦与界面读出**
    - 视觉图示：单晶胞线框（角标 `免超胞扩建`）内清晰分离钢蓝色无机骨架 $\mathcal{V}_{\mathrm{H}}$ 与青翠绿有机客体 $\mathcal{V}_{\mathrm{G}}$，高亮孔壁-客体界面接触虚线（滤除外部纯硅背景）。
    - 核心符号与优势标签（纯黑文字）：四通道解耦（$\mathrm{HH, GG, HG, GH}$），客体界面读出双单位结合能 $\hat{E}^{(\mathrm{OSDA})}, \hat{E}^{(\mathrm{Si})}$，`剥离骨架背景 · 强跨拓扑泛化`。
  - **模块 2（中部，约占 32%）：碰撞惩罚玻尔兹曼多构象抗噪池化**
    - 视觉图示：同一孔腔内分子对接生成的 $K$ 个未优化构象小卡片堆叠 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$（其中含局部穿模碰撞姿态与低能合理姿态）→ 经空间碰撞门控与玻尔兹曼权重柱状分布小图（碰撞构象权重压零，优势姿态高权重汇聚）。
    - 核心符号与优势标签（纯黑文字）：碰撞惩罚 $s_k \le 0$，玻尔兹曼权重 $w_k \propto \exp(-\beta E_k + s_k)$，输出有效结合能 $\hat{E}_{\mathrm{eff}}$，`屏蔽穿模姿态 · 多构象稳健聚合`。
  - **模块 3（右侧，约占 33%，呼应 `compare.jpg` 右下多维结果卡片）：竞争晶相三阶筛选与力场闭环验证**
    - 视觉图示：一张结构化的深海蓝边框汇总卡片，内含三个紧凑并排的扁平视觉子项：
      ① **三阶漏斗高效加速**：`213.4 万虚拟库` → 理化孔腔初筛 → `ZeoHGE` 精排（`单体系 76.6 ms，加速 ~1,375 倍`）；
      ② **双相竞争选择性**：AEI 与 CHA 笼腔对比小图标，选择性判据 $\Delta\hat{E}_{\mathrm{sel}} = \hat{E}^{\mathrm{AEI}} - \hat{E}^{\mathrm{CHA}}$；
      ③ **物理可解释与闭环验证**：客体原子能量贡献 $\varepsilon_g$ / 桥氧注意力 $\bar{\alpha}_{gu}$ 小热力图标 + `GULP 6.2 力场结构优化复核` 闭环箭头，优选新型高选择性 OSDA。

### 第四阶段：确认最终草图
生成草图并自检是否严格满足以下全部科研配图风格约束，供我审阅提出修改意见，确认无误后再进入可编辑 PowerPoint 重构阶段：

1. **Overall Style**：符合《中国科学：技术科学》、IEEE Transactions、Nature Communications 出版级科研对比架构图（clean flat vector scientific illustration, minimal and precise），多用扁平科学图示元素（分子、晶胞孔道、超胞对比、权重分布、漏斗/热力小图标）表达，拒绝纯文字框堆砌，亦拒绝商业海报或营销信息图风格。
2. **Background**：纯白背景 `#FFFFFF`，无纹理、无渐变、无光效粒子、无深色大背景。
3. **Color Palette & Text Color Rule**：严格执行第二阶段定义的低饱和色板（浅色填充 + 较深边框，线宽约 `1~1.5 pt`），颜色服务于语义分类，避免刺眼红绿对比；**全图文字严格只有纯黑 `#000000`（白底/浅底）和纯白 `#FFFFFF`（仅限 `#1F4E78` 深色实心胶囊标题）两种颜色，零彩色文字、零灰色文字**。
4. **Layout & Module Design**：严格左对齐/顶对齐，统一圆角与边距，明确 `left-to-right` 与 `top-to-bottom` 阅读层级，无交叉蛇形箭头；所有框体均为可被 PowerPoint 原生 Shape（Rounded Rectangle / Rectangle / Circle / Capsule / Line / Simple Connector）重建的简洁几何结构，无强烈阴影、发光、玻璃拟态或 3D 浮雕。
5. **Typography & Text Density**：中文端正清晰，英文与变量为罗马体（Times New Roman 风格），所有文字水平排布；每个子模块仅保留“模块短标题 + 极短核心标签 + 精确核心数学符号”，杜绝完整长句和段落文字。
6. **Mathematical Accuracy**：仅允许出现上述白名单内的论文真实符号（$\mathcal{V}_{\mathrm{H}}, \mathcal{V}_{\mathrm{G}}, \mathcal{S}, \mathcal{G}_k, K, d_{\min}, d_{\mathrm{clash}}, s_k, \beta, w_k, E_k, \hat{E}^{(\mathrm{OSDA})}, \hat{E}^{(\mathrm{Si})}, \hat{E}_{\mathrm{eff}}, \Delta\hat{E}_{\mathrm{sel}}, \varepsilon_g, \bar{\alpha}_{gu}$），严禁 AI 编造虚假公式或无关希腊字母。

现在请依次完成上述四个阶段，并生成双栏通栏排版的图 1 视觉草图。
````

### Prompt 1-2：图 1 重构可编辑 PPT（generate_ppt）

> **独立文件**：igure_refer/prompts/fig1_compare_2_generate_ppt.txt  
> **投喂配合材料**：上传阶段一确认定稿的 `图 1 视觉草图`

````text
你是一名顶刊 PowerPoint 科学绘图与矢量语义重构专家。
我会提供一张已经确定整体视觉布局的论文 **图 1（引言研究动机与方法范式对比图，参考 `compare.jpg` 上下双层排版）** 的视觉草图图片。

你的任务不是简单把图片插入 PowerPoint，也不是使用自动描摹（Image Tracing）产生大量破碎无意义的自由路径，而是深入理解图片的科学语义结构，使用 **PowerPoint 原生可编辑形状与真实文本框** 100% 重新构建整张图。

### 一、核心原则：Semantic Reconstruction（语义重构，而非图像描摹）
请首先完整识别草图中的 12 类视觉与语义要素：
1. 整体上下双层分区（上半区传统范式瓶颈 vs. 下半区本文 `ZeoHGE` 闭环框架）；
2. 模块外框与警示/优势卡片框；
3. 内部子模块；
4. 主数据流实线箭头；
5. 水平分割虚线与闭环反馈连接线；
6. 痛点与优势短标签；
7. 区域标题（`(a)` 与 `(b)`）及卡片标题；
8. 核心数学变量与简短表达式；
9. 科学扁平图标（季铵阳离子二维分子、分子筛微孔晶胞、$3\times 3\times 3$ 超胞网格、玻尔兹曼权重迷你柱状图、漏斗与孔道热力小图）；
10. 纯白画布背景；
11. 逻辑分组（Group）关系；
12. 前后图层（Z-order）叠加关系。

然后使用以下 PowerPoint 原生元素重新建立：
- `Rectangle` / `Rounded Rectangle`（统一圆角弧度）
- `Circle` / `Oval` / `Capsule`
- `Line`（含中部贯穿左右的水平虚线分割线）
- `Block Arrow` / `Line Arrow` / `Elbow Connector`
- `Text Box`（原生真实文字）
- `Group`（语义组合）
- `SVG`（仅用于独立可替换的扁平分子结构与晶体孔道装饰小图标）

### 二、页面尺寸、字体与黑白文字硬性规范
1. **推荐 PPT 页面尺寸**：宽屏双栏适配画布 `34.4 cm × 18.5 cm`（正好对应期刊双栏通栏版心宽度 `17.2 cm` 的 2 倍无损缩放比例；在 PPT 中使用 `16~18 pt` 字号，缩小至论文双栏宽度后恰好对应出版级 `8~9 pt` 字号，线宽在 PPT 中设为 `1.5~2.0 pt`，缩印后对应 `0.75~1.0 pt`）。
2. **文字颜色铁律（仅限黑白两色）**：
   - **全图所有文字只能使用纯黑色 `#000000` 或纯白色 `#FFFFFF`！**
   - 白色背景与所有浅色填充模块框内的文字、数字、标点、数学符号与上下标，**一律设为纯黑色 `#000000`**；
   - 仅在深海蓝实心标题胶囊（`#1F4E78`）内部的标题文字设为**纯白色 `#FFFFFF`**；
   - **严禁在任何文本框中使用蓝色、红色、橙色、绿色或灰色字体！** 如果 AI 草图中出现了彩色或灰色文字，重构时必须统一纠正为 `#000000`（或深底上的 `#FFFFFF`）。
3. **中英文字体与原生文本框公式组合规范（不使用 PPT“插入→公式”内置公式对象）**：
   | 元素部分 | 字体与原生实现方式 |
   |---|---|
   | 中文标题与说明文字 | **宋体（SimSun）**（区域/模块主标题加粗，内部短说明常规字重） |
   | 英文专名与数字 | **Times New Roman**（如 `ZeoHGE`, `OSDA`, `Transformer`, `Softmax`, `AEI`, `CHA`, `VOID`, `GULP 6.2`） |
   | 主体数学标量与希腊字母 | **Times New Roman 斜体**（如 *K*, *s*, *w*, *E*, *β*, *ε*, *α*, *Δ*）；正体修饰符如 `OSDA`, `Si`, `eff`, `sel`, `H`, `G`, `min`, `clash` 使用 **Times New Roman 正体** |
   | 花体集合与图符号 | **Cambria Math**（如 $\mathcal{V}$, $\mathcal{S}$, $\mathcal{G}$） |
   | 上下标 | **独立原生文本框**，字号设为主体变量的 **65%**，精确微调相对位置（如 $\mathcal{V}_{\mathrm{H}}$, $\mathcal{V}_{\mathrm{G}}$, $s_k$, $w_k$, $\hat{E}_{\mathrm{eff}}$, $\Delta\hat{E}_{\mathrm{sel}}$, $\varepsilon_g$, $\bar{\alpha}_{gu}$） |
   | 尖帽、上横线（如 $\hat{E}$, $\bar{\alpha}$） | **独立原生文本字符框**（`^` 或 `¯`），置于主体变量正上方居中对齐 |
   - **组合要求**：每一个数学表达式（例如 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$、$w_k \propto \exp(-\beta E_k + s_k)$、$\Delta\hat{E}_{\mathrm{sel}} = \hat{E}^{\mathrm{AEI}} - \hat{E}^{\mathrm{CHA}}$）完成后必须单独打成二级 `Group`，既可整体平移，也可随时取消组合编辑任意单个字符。

### 三、全文统一配色表（严格按 Hex 色值设置形状填充与线条）
| 语义类别 | 填充颜色 (Fill) | 边框颜色 (Stroke) | 文字颜色 (Text) | 适用模块 |
|---|---|---|---|---|
| 画布背景 | `#FFFFFF` | 无 | `#000000` | 整页纯白底色 |
| 无机分子筛骨架 ($\mathcal{V}_{\mathrm{H}}$) | `#E8EEF5` | `#4A7C9B` | `#000000` | 单晶胞分子筛孔道与骨架标识 |
| 有机客体分子 ($\mathcal{V}_{\mathrm{G}}$) | `#E3F2EE` | `#1B9E77` | `#000000` | 季铵盐候选分子库与客体标识 |
| 主客体跨界解耦交互 | `#EDEAF6` | `#7570B3` | `#000000` | 四通道解耦与孔壁界面接触读出模块 |
| 玻尔兹曼多构象池化与门控 | `#FDF3E1` | `#C88A04` | `#000000` | 多构象集合、碰撞门控与玻尔兹曼加权模块 |
| 传统范式痛点 / 空间碰撞警示 | `#FCECE3` | `#D95F02` | `#000000` | 上半区三条传统路线的痛点警示卡片、穿模构象高亮 |
| 核心输出与三阶闭环筛选 | `#DCE6F1`（深徽章 `#1F4E78`） | `#1F4E78` | `#000000`（深徽章内 `#FFFFFF`） | 右下角双相选择性筛选与 GULP 6.2 闭环验证汇总卡片 |
| 辅助容器与分割线 | `#F5F7FA` | `#8C97A4` | `#000000` | 外部浅灰分组底框、中部水平虚线分割线 |

### 四、论文原文术语与公式纠错对照表（若草图有误，严格按此表纠正）
重构时严禁照抄 AI 草图中的拼写错误、乱码汉字或错误上下标，必须严格对齐论文 `manuscript_ZeoHGE.tex` 定稿标准：
1. **术语纠正**：所有“弛豫 / 未弛豫”必须写为“力场结构优化 / 未优化”；模型名严格写为 `ZeoHGE`；对接程序为 `VOID`；力场验证程序为 `GULP 6.2`（`Dreiding` 力场）；虚拟库规模为 `213.4 万虚拟季铵盐库`；单复合物评估耗时对比为 `GULP 6.2 结构优化 ~105.3 s` vs. `ZeoHGE 推理 76.6 ms（加速 ~1,375 倍）`。
2. **上半区 `(a)` 标题与三路线标准文案**：
   - 区域标题：`(a) 传统 OSDA 结合能评估与现有三维图模型的核心瓶颈`
   - 左侧起点：`百万级虚拟季铵盐化学空间`（`候选 OSDA 分子` + `竞争晶相孔道 AEI / CHA`）
   - 路线 1：`经典力场结构优化` → 瓶颈：`单体系耗时 ~105.3 s`、`算力高昂，难支撑百万级筛选`
   - 路线 2：`人工描述符机器学习` → 瓶颈：`缺失精细三维限域接触`、`跨未见分子筛拓扑泛化退化`
   - 路线 3：`通用三维周期晶体图网络` → 瓶颈：`3×3×3 超胞扩建显存剧增`、`纯硅骨架背景淹没界面信号`、`未优化单构象碰撞预测失准`
3. **下半区 `(b)` 标题与三模块标准文案与符号**：
   - 区域标题：`(b) 本文 ZeoHGE 主客体解耦多构象预测与三阶闭环筛选框架`
   - 模块 1：`单晶胞主客体解耦与界面读出`（符号：$\mathcal{V}_{\mathrm{H}}$ 与 $\mathcal{V}_{\mathrm{G}}$，通道 $\mathrm{HH, GG, HG, GH}$，双单位输出 $\hat{E}^{(\mathrm{OSDA})}, \hat{E}^{(\mathrm{Si})}$；标签：`免超胞扩建 · 剥离骨架背景 · 强跨拓扑泛化`）
   - 模块 2：`碰撞惩罚玻尔兹曼多构象池化`（符号：多构象集合 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$，碰撞惩罚 $s_k \le 0$，权重 $w_k \propto \exp(-\beta E_k + s_k)$，有效结合能 $\hat{E}_{\mathrm{eff}}$；标签：`屏蔽局部穿模姿态 · 多构象抗噪稳健聚合`）
   - 模块 3：`竞争晶相三阶筛选与力场闭环验证`（符号：双相竞争选择性 $\Delta\hat{E}_{\mathrm{sel}} = \hat{E}^{\mathrm{AEI}} - \hat{E}^{\mathrm{CHA}}$，可解释性 $\varepsilon_g, \bar{\alpha}_{gu}$；标签：`理化孔腔初筛 → ZeoHGE 千倍加速精排 → GULP 6.2 结构优化验证`）

### 五、图层顺序（Z-Order）与语义分组（Group）结构要求
1. **清晰图层顺序（自底向上）**：
   `Background` → `Region_Container & Horizontal_Dashed_Divider` → `Module_Cards` → `Scientific_Icons (Shape/SVG)` → `Arrows & Connectors` → `Text_Boxes & Math_Groups` → `Annotations`
2. **标准语义分组命名结构**：
   - `Group_Top_PriorParadigms`
     - `Group_Input_ChemSpace`
     - `Group_Route1_ForceField`
     - `Group_Route2_DescriptorML`
     - `Group_Route3_Generic3DGNN`
   - `Group_Center_Divider`
   - `Group_Bottom_ZeoHGE_Framework`
     - `Group_Mod1_SingleCell_Decouple`
     - `Group_Mod2_Boltzmann_Pooling`
     - `Group_Mod3_ClosedLoop_Screening`
3. **编辑性自检**：确保所有同类卡片具有完全一致的高度/宽度、圆角半径和边框粗细，严格使用 `Align` 与 `Distribute` 对齐；复杂分子结构与笼腔装饰小图标可用独立可着色 SVG，其余晶胞线框、超胞 `3×3` 网格、权重柱状图、模块框与全部箭头一律使用 PowerPoint 原生 Shape 绘制。

### 六、最终交付物清单
完成后请同时给出：
1. 可完全编辑的 `.pptx` 文件；
2. 页面尺寸与导出 PDF 裁剪说明；
3. 字体与字号层级规范表；
4. 实际使用的 Hex 配色表（确认文字 100% 仅为 `#000000` 与 `#FFFFFF`）；
5. 完整 `Group` 层级结构树；
6. 哪些装饰图标使用了独立 `SVG`；
7. 哪些结构与数学表达式使用了 PowerPoint 原生 `Shape` 与 `Text Box` 组合。
````

### Prompt 1-3：图 1 生成双栏 LaTeX 引用与双语 Caption（generate_latex）

> **独立文件**：igure_refer/prompts/fig1_compare_3_generate_latex.txt  
> **投喂配合材料**：将 PPT 导出为 `figures/fig1_compare.pdf`（及 `.png`），在工作区对 `docs/manuscript_ZeoHGE.tex` 执行

````text
现在你是《中国科学：技术科学》与 IEEE 顶刊论文写作及 LaTeX 双栏排版专家。请阅读我绘制好的第一张配图（`figures/fig1_compare.pdf` 及 `figures/fig1_compare.png`）以及工作区论文源文件 `docs/manuscript_ZeoHGE.tex`。实验章节（第 3 章）的实验结果图先保持不动，我们将用新绘制的三张高质量方法与动机示意图重构引言与方法章节的配图体系。

现在请帮我在 `docs/manuscript_ZeoHGE.tex` 的 **引言（Introduction）** 部分插入 **第 1 张图片（图 1）**。
这张图片的作用是在引言中直观对比“以往三类 OSDA 结合能评估范式（经典力场结构优化、人工描述符机器学习、通用三维周期晶体图网络）的核心瓶颈”与“本文 ZeoHGE 单晶胞主客体解耦多构象预测及竞争晶相三阶闭环高通量筛选框架的核心优势”。

请严格遵守以下要求：

1. **双栏通栏排版的 LaTeX 代码**：
   - 使用双栏通栏浮动体环境 `\begin{figure*}[!t] ... \end{figure*}`（确保双栏排版下横跨双栏宽度 `\textwidth` 且固定置于**论文第二页顶部**，该页顶部只放这一张图）；
   - 我同时提供了 `PNG` 和 `PDF` 两种格式，请**优先使用矢量 `PDF` 格式**（如 `\includegraphics[width=\textwidth]{fig1_compare.pdf}`，同时确保 `\graphicspath` 包含 `figures/` 或对应矢量图目录）；
   - 图片标签统一命名为 `\label{fig:intro_compare}`。

2. **规范的正文引用格式**：
   - 论文正文为中文，正文中引用该图时严格采用 `图\ref{fig:intro_compare}`、`图\ref{fig:intro_compare}(a)` 与 `图\ref{fig:intro_compare}(b)`（编译后显示为“图1”、“图1(a)”、“图1(b)”）。

3. **撰写中英双语图片标题（Caption）**：
   - 严格匹配 `docs/manuscript_ZeoHGE.tex` 全文现有的中英双语图题格式（中文图题在上，换行 `\\` 后接 `Figure 1 ...` 英文图题）；
   - 图题写法要求：**先用凝练的一句话总括整张图的核心对比主题，随后自然流畅地分别说明 `(a)` 与 `(b)` 两部分的核心科学含义**；
   - 语言要自然洗练，**严禁写成生硬的“上：XXX；下：XXX”或“Left: XXX; Right: XXX”**，不要堆砌冗长套话或实验具体细碎数字，只点明最关键的方法机理对比以帮助读者快速读懂配图。

4. **在引言既有段落中自然嵌入引用（严禁大改原文、严禁单独另起一段）**：
   - 请在 `docs/manuscript_ZeoHGE.tex` 引言部分的**倒数第二段**（汇总物理模拟速度慢、人工描述符跨体系泛化弱、周期图超胞显存膨胀与骨架背景淹没以及未优化单构象预测失准等交织瓶颈的那一段）和**最后一段**（提出本文 `ZeoHGE` 模型与三阶高通量筛选流程的那一段）各自然引用一次：
     - 倒数第二段引用 `图\ref{fig:intro_compare}(a)`；
     - 最后一段引用 `图\ref{fig:intro_compare}(b)`。
   - **重要写作约束**：引用图片的内容**绝对不要单独另起一段话**，必须用简短自然的衔接短语或半句话嵌入已有句子中（例如“如图\ref{fig:intro_compare}(a)所示，……”与“……整体建模思路与三阶闭环筛选流程如图\ref{fig:intro_compare}(b)所示”这类不同句式，避免两处机械重复同一表达）；正文中不要花篇幅去解释图片细节，解释图片的任务放在图片 Caption 中完成。

5. **最小化改动原则**：
   - 除确认 `\graphicspath`、在引言合适位置插入 `\begin{figure*}[!t]` 代码块以及在上述两处句子中嵌入 `图\ref{fig:intro_compare}(a)` 与 `图\ref{fig:intro_compare}(b)` 引用外，**不要改动引言其余段落文字、不要触碰三个贡献点原文，也不要改动第 3 章实验部分的任何文字和图片**。
````

## 四、图 2 提示词组（方法章前半部：ZeoHGE 模型整体架构图，参考 method.jpg）

### Prompt 2-1：图 2 绘制视觉草图（draw_draft）

> **独立文件**：igure_refer/prompts/fig2_method_1_draw_draft.txt  
> **投喂配合材料**：上传 `docs/manuscript_ZeoHGE.tex` + `figure_refer/method.jpg`

````text
你现在是一名“顶级学术论文可视化设计专家 + 科学插图设计师 + PowerPoint 矢量图重构专家”，熟悉《中国科学：技术科学》、IEEE Transactions、Elsevier、Information Fusion、Nature Communications、NeurIPS、ICML、ICLR 等顶刊与顶会中的深度学习模型架构图（Method Architecture Diagram）设计。

我的目标不是简单生成一张好看的图片，而是建立一套完整的论文配图工作流：
论文原文 → 科学逻辑解析 → 图示信息架构 → 视觉风格设计 → AI 视觉草图 → 可编辑 PowerPoint 重构 → 最终论文图。

我会提供以下材料：

【A. 论文原文】
论文题目：《面向分子筛有机结构导向剂筛选的主客体解耦多构象周期图神经网络》
第 2 章“方法”核心架构原文与精确数学定义摘录如下（同时我也上传了完整论文原文 `manuscript_ZeoHGE.tex`）：
1. 问题建模：给定分子筛与 OSDA 单晶胞三维复合物结构（晶格基矢矩阵 L ∈ R^{3×3}），将其建模为周期异质图 G = (V, E)，节点集合划分为无机分子筛骨架子集 V_H 与有机 OSDA 客体子集 V_G（V = V_H ∪ V_G，V_H ∩ V_G = ∅）；同一主客体配对经分子对接生成的 K 个未优化候选构象记为多构象集合 S = {G_k}_{k=1}^K。单胞内独立客体分子数为 n_OSDA，骨架硅原子数为 N_Si。
2. 最小镜像周期性异质图与物理特征编码（2.1 节）：
   - 单胞最小镜像距离（无需扩建 3×3×3 超胞）：
     d_{ij} = min_{n ∈ {-1,0,1}^3} ||x_j - x_i + n L||_2
   - 四类有向交互通道：骨架内部 HH、客体内部 GG（同相共价截断 r_c = 5.0 Å），客体至骨架 HG、骨架至客体 GH（主客体跨界截断 r_c = 8.0 Å），构建有向周期边集合 E。
   - 节点初始嵌入（融合元素种类 e_elem(z_i)、五类相态角色 e_role(r_i)［骨架硅、骨架氧、客体季铵氮中心 N+、客体其余重原子、客体氢原子］与 RDKit 局部化学电性 f_i^chem）：
     h_i^(0) = MLP_init([e_elem(z_i) || e_role(r_i) || f_i^chem]) ∈ R^D
   - 边物理几何表征：采用多项式平滑截断包络 u(d_{ij}; r_c^(τ)) 耦合 M 阶正交球贝塞尔径向基 ϕ_m^Bessel(d_{ij})，并在 HG/GH 跨界通道叠加带 tanh 平滑有界形式的范德华吸引-排斥项 ϕ^vdW(d_{ij}) = I_{τ ∈ {HG,GH}} [tanh(ρ_{ij}^6), tanh(ρ_{ij}^{12})]^T（ρ_{ij} = d_0 / (d_{ij} + ε_d)），拼接构成边特征 e_{ij} ∈ R^{M+2}。
3. ZeoHGE 四通道主客体解耦编码器（2.2 节前半部分）：
   - 由 L 层主客体解耦多头图 Transformer 堆叠构成（每层 H 个注意力头，单头维度 d_h = D/H）。
   - 相态独立线性投影：对 LayerNorm 后的特征 h̃_i^(l)，按相态 ϕ(i) ∈ {H, G} 分别采用专属矩阵计算 q_i^(l,h) = W_{Q,ϕ(i)}^(l,h) h̃_i^(l)、k_j^(l,h) = W_{K,ϕ(j)}^(l,h) h̃_j^(l)、v_j^(l,h) = W_{V,ϕ(j)}^(l,h) h̃_j^(l)。
   - 四通道专用径向偏置 b_τ^(l,h)(e_{ij}) 与边门控调制向量 g_τ^(l,h)(e_{ij})（τ ∈ {HH, GG, HG, GH}）：
     z_{ij}^(l,h) = (q_i^(l,h))^T k_j^(l,h) / sqrt(d_h) + b_τ^(l,h)(e_{ij})
     α_{ij}^(l,h) = u(d_{ij}; r_c^(τ)) exp(z_{ij}^(l,h)) / Σ_{j' ∈ N(i)} u(d_{ij'}; r_c^(τ')) exp(z_{ij'}^(l,h))
   - 边门控调制与 SwiGLU 残差前馈更新：
     ĥ_i^(l) = h_i^(l) + W_O^(l) ||_{h=1}^H Σ_{j ∈ N(i)} α_{ij}^(l,h) (v_j^(l,h) ⊙ g_τ^(l,h)(e_{ij}))
     h_i^(l+1) = ĥ_i^(l) + SwiGLU^(l)(LayerNorm(ĥ_i^(l)))
4. 客体界面结合能广延性读出与多构象池化衔接（2.2 节后半部分 & 2.3 节）：
   - 为剥离占晶胞 80%~92% 的纯硅骨架自能背景，仅针对客体原子 g ∈ V_G 抽取其在 GH 跨界通道上的归一化注意力 ᾱ_{gu}（u ∈ N_H(g)），构造孔壁限域上下文 c_g：
     c_g = Σ_{u ∈ N_H(g)} ᾱ_{gu} MLP_ctx([h_u^(L) || e_{gu}])
   - 回归每个客体原子的局域结合能贡献 ε_g = MLP_E([h_g^(L) || c_g])，并执行热力学广延性双单位归一化求和：
     Ê^(OSDA) = (1 / n_OSDA) Σ_{g ∈ V_G} ε_g，   Ê^(Si) = (1 / N_Si) Σ_{g ∈ V_G} ε_g
   - 对同一配对的 K 个未优化构象输出 {E_k, h̄_k, ξ_k}_{k=1}^K，进一步经顶层空间碰撞惩罚玻尔兹曼池化 w_k = Softmax_k(-β E_k + s_k) 聚合得到体系有效结合能 Ê_eff^(OSDA) 与 Ê_eff^(Si)，同时直接导出原子能量贡献 ε_g 与桥氧注意力 ᾱ_{gu} 支持物理可解释性分析。

【B. 风格参考图】
我上传的参考图 `method.jpg`。
参考图主要用于借鉴其**经典的双支路输入 → 中心异质交互图 + 底部物理几何先验上馈 → 并行解耦注意力层 → 界面特征交互可视化 → 最终汇聚输出（含顶部虚线跨模块协同弧线）的水平双栏排版框架**：
1. 借鉴它“左侧上下双相输入（上路客体分子、下路受体/骨架结构）+ 特征维度紧凑标注 → 中左部异质二分交互图容器 + 正下方物理几何约束框向上输入 → 中部上下双路注意力编码块 → 右部界面接触空间示意图 → 最右端最终输出”的精妙空间节奏；
2. **极其重要的排他与纠偏要求**：
   - **严禁照搬参考图中的任何具体图标、蛋白质绸带/表面 3D 渲染或公式符号**（严禁出现 Ligand RDKit conformer、Receptor protein ribbon、SE(3)-equivariant GMNs、Ψ(·)、keypoints Y ∈ R^{3×K}、torsion angles 等蛋白质对接内容！全部必须替换为我们论文的**分子筛单晶胞无机硅氧骨架 V_H** 与 **季铵盐 OSDA 有机客体 V_G**）；
   - **严禁模仿参考图中的彩色文字**！参考图中大量使用了蓝色文字、暗红色文字和绿色公式符号，而在我们的图中，**全部文字和数学公式必须严格只用纯黑色 `#000000`（以及深色实心胶囊标题内的纯白色 `#FFFFFF`）**！

【C. 图的用途】
Figure 编号：
图 2（Figure 2）
主要用途：
插入论文 **第 2 章 方法（Section 2）** 开头，采用**双栏通栏排版**（`figure*`，宽度 `17.2 cm`），全面清晰地展示 `ZeoHGE` 的完整模型架构逻辑、数据流向、核心物理机制以及精确的核心数学符号与精简公式（涵盖单胞最小镜像四通道周期异质图构建、有界范德华物理边编码、四通道主客体解耦图 Transformer、客体界面广延性读出以及多构象玻尔兹曼池化汇总）。

【D. 我的特殊要求（硬性铁律）】
1. **文字颜色铁律（最高优先级）**：**全图所有文字、模块标题、变量标签、上下标与数学公式只能出现纯黑色 `#000000` 和纯白色 `#FFFFFF` 两种颜色！** 白底和所有浅色模块底框上的文字与公式一律使用**纯黑色 `#000000`**；仅在深海蓝 `#1F4E78` 实心标题胶囊内可使用**纯白色 `#FFFFFF`**。**绝不允许出现参考图中那种蓝色字体、红色字体、绿色字体或灰色字体！**
2. **图内语言与术语规范**：图中说明文字统一使用规范精炼的**中文**，保留标准英文专名（`ZeoHGE`、`OSDA`、`Transformer`、`MLP`、`LayerNorm`、`SwiGLU`、`Softmax`、`RDKit`）；严禁出现“弛豫”，统一使用“结构优化 / 未优化”。
3. 不要使用复杂光泽 3D 渲染（尤其不要画 3D 光泽蛋白质表面），分子筛孔道晶胞与季铵盐客体分子均采用清晰、克制的 2D 扁平科研矢量图（Flat Vector Ball-and-Stick & Zeolite Framework Wireframe）。
4. 人工智能顶会、IEEE Transactions 与《中国科学：技术科学》双栏出版级风格。
5. 数学符号必须 100% 与正文第 2 章公式统一（主客体下标用正体 `H`、`G`，通道用 `τ ∈ {HH, GG, HG, GH}`），展示最核心的张量维度与关键公式，不堆砌冗长推导。

请按照以下四个阶段推进工作：

### 第一阶段：科学逻辑解析
首先不要直接画图。阅读论文方法章原文与参考图排版，回答：
1. `ZeoHGE` 模型架构图最核心要向读者讲清楚的“解耦与界面聚焦”科学逻辑是什么？
2. 读者顺着从左到右的数据流阅读完这张图后，必须理解哪四个核心计算环节？
3. 哪些核心变量、张量维度、注意力门控与读出公式（如 $\mathcal{G}=(\mathcal{V}_{\mathrm{H}}\cup\mathcal{V}_{\mathrm{G}},\mathcal{E})$、$d_{ij}$、$\boldsymbol{h}_i^{(0)}$、$\boldsymbol{e}_{ij}$、$\alpha_{ij}^{(l,h)}$、$\boldsymbol{g}_\tau^{(l,h)}$、$\bar{\alpha}_{gu}$、$\boldsymbol{c}_g$、$\varepsilon_g$、$\hat{E}^{(\mathrm{OSDA})}/\hat{E}^{(\mathrm{Si})}$、$w_k$、$\hat{E}_{\mathrm{eff}}$）必须准确呈现在图中？
4. 哪些展开式（如 5 阶多项式包络的完整代数系数项、排序损失违背量 $v_{ab}$ 的展开细节）应当省略以避免架构图拥挤？

### 第二阶段：沿用全文统一视觉系统
严格沿用与图 1 完全一致的低饱和科研配色规范：
- 无机分子筛骨架支路（Host $\mathcal{V}_{\mathrm{H}}$，`HH` 通道）：浅填充 `#E8EEF5`，深边框 `#4A7C9B`（钢蓝色系）
- 有机客体分子支路（Guest $\mathcal{V}_{\mathrm{G}}$，`GG` 通道）：浅填充 `#E3F2EE`，深边框 `#1B9E77`（青翠绿系）
- 主客体跨界通道与解耦编码器（`HG / GH` 跨界交互 & Decoupled Transformer）：浅填充 `#EDEAF6`，深边框 `#7570B3`（低饱和紫罗兰系）
- 底部物理距离基先验模块 & 顶部多构象玻尔兹曼汇聚支路：浅填充 `#FDF3E1`，深边框 `#C88A04`（暖琥珀系）
- 局部空间碰撞指示（$s_k \le 0$）：浅填充 `#FCECE3`，深边框 `#D95F02`（珊瑚橙红系）
- 客体界面广延读出与最终双单位能量输出框：浅填充 `#DCE6F1`，深边框 `#1F4E78`（深海蓝系；实心标题徽章 `#1F4E78` 内用纯白字 `#FFFFFF`）
- 中性分组底框：浅填充 `#F5F7FA`，边框 `#8C97A4`，大背景纯白 `#FFFFFF`；**除深海蓝实心胶囊内纯白字外，全图其余所有文字与数学公式 100% 纯黑 `#000000`**。

### 第三阶段：生成精确布局的草图（借鉴 `method.jpg` 空间排版，100% 替换为 ZeoHGE 内容）
请按如下左至右（`(a)` → `(b)` → `(c)`）精确对应的模块化布局方案描述细节并生成双栏通栏草图（16:9 宽屏画布，裁切后完美适配双栏宽度）：

- **左区 `(a) 最小镜像周期异质图与物理边编码`（约占画布宽度 36%，对标 `method.jpg` 左侧上下双输入 + 中左二分图框 + 正下方物理约束上馈框）**：
  1. **最左侧上下双相输入**：
     - **上支路（有机客体 $\mathcal{V}_{\mathrm{G}}$）**：绘制扁平二维季铵阳离子球棍矢量小图（高亮 $\mathrm{N}^+$ 中心、碳重原子与外围氢），纯黑文字标注 `有机客体 OSDA` $\mathcal{V}_{\mathrm{G}}$、单胞坐标 $\boldsymbol{x}_g \in \mathbb{R}^3$、初始特征 $\boldsymbol{h}_g^{(0)} \in \mathbb{R}^D$；
     - **下支路（无机骨架 $\mathcal{V}_{\mathrm{H}}$）**：绘制单晶胞纯硅分子筛微孔笼骨架扁平矢量线框图（含骨架 $\mathrm{Si}$ 与桥氧 $\mathrm{O}$，标注晶格矩阵 $\boldsymbol{L}\in\mathbb{R}^{3\times 3}$，`免超胞扩建`），纯黑文字标注 `分子筛无机骨架` $\mathcal{V}_{\mathrm{H}}$、单胞坐标 $\boldsymbol{x}_u \in \mathbb{R}^3$、初始特征 $\boldsymbol{h}_u^{(0)} \in \mathbb{R}^D$；
     - 节点嵌入简式（纯黑）：$\boldsymbol{h}_i^{(0)} = \mathrm{MLP}_{\mathrm{init}}([\boldsymbol{e}_{\mathrm{elem}}\|\boldsymbol{e}_{\mathrm{role}}\|\boldsymbol{f}_i^{\mathrm{chem}}])$（`5 类相态角色 + RDKit 电性`）。
  2. **中左部异质图圆角容器**：`四通道周期异质图` $\mathcal{G}=(\mathcal{V},\mathcal{E})$
     - 容器上半部绘制客体节点子图与实线同相有向边 $\mathrm{GG}$（$r_c=5.0\;\text{\AA}$）；
     - 容器下半部绘制骨架节点子图与实线同相有向边 $\mathrm{HH}$（$r_c=5.0\;\text{\AA}$）；
     - 上下子图之间绘制紫罗兰色虚线/点划线双向跨界交互边 $\mathrm{HG}$ 与 $\mathrm{GH}$（$r_c=8.0\;\text{\AA}$）。
  3. **异质图正下方物理边编码模块（对标 `method.jpg` 底部向上指入图框的几何先验框，向上箭头标 $\boldsymbol{e}_{ij}\in\mathbb{R}^{M+2}$）**：
     - 标题：`单胞最小镜像距离与物理距离基`
     - 内含单胞周期边界最小镜像格矢 $\boldsymbol{n}\in\{-1,0,1\}^3$ 小示意图 + 包络贝塞尔与有界 vdW 曲线小图标；
     - 纯黑简明公式：$d_{ij} = \min_{\boldsymbol{n}}\|\boldsymbol{x}_j-\boldsymbol{x}_i+\boldsymbol{n}\boldsymbol{L}\|_2$，边特征 $\boldsymbol{e}_{ij} = [\boldsymbol{\phi}^{\mathrm{Bessel}}(d_{ij})\,\|\,\boldsymbol{\phi}^{\mathrm{vdW}}(d_{ij})]$（含包络 $u(d_{ij};r_c^{(\tau)})$ 与 $\tanh(\rho_{ij}^6), \tanh(\rho_{ij}^{12})$）。

- **中区 `(b) 四通道主客体解耦图 Transformer（×L 层）`（约占画布宽度 28%，对标 `method.jpg` 中部并行注意力模块与特征传递）**：
  - 展示上下相态解耦投影与四通道门控注意力核心结构框：
    - 上路客体专属投影 $\boldsymbol{W}_{Q,\mathrm{G}}, \boldsymbol{W}_{K,\mathrm{G}}, \boldsymbol{W}_{V,\mathrm{G}}$ 与下路骨架专属投影 $\boldsymbol{W}_{Q,\mathrm{H}}, \boldsymbol{W}_{K,\mathrm{H}}, \boldsymbol{W}_{V,\mathrm{H}}$（前置 `LayerNorm`）；
    - 中央融合四通道专用径向偏置 $b_\tau(\boldsymbol{e}_{ij})$ 与边门控调制向量 $\boldsymbol{g}_\tau(\boldsymbol{e}_{ij})$（$\tau\in\{\mathrm{HH,GG,HG,GH}\}$）；
    - 纯黑核心注意力与更新简式：
      - $\alpha_{ij}^{(l,h)} \propto u(d_{ij})\exp\!\big(\boldsymbol{q}_i^{\mathrm{T}}\boldsymbol{k}_j/\sqrt{d_h} + b_\tau(\boldsymbol{e}_{ij})\big)$
      - 门控聚合：$\sum_{j\in\mathcal{N}(i)} \alpha_{ij}\big(\boldsymbol{v}_j \odot \boldsymbol{g}_\tau(\boldsymbol{e}_{ij})\big)$ → `LayerNorm + SwiGLU` 残差前馈；
  - 向右输出解耦后的第 $L$ 层高层表征：上支路客体特征 $\boldsymbol{h}_g^{(L)} \in \mathbb{R}^D$，下支路骨架特征 $\boldsymbol{h}_u^{(L)} \in \mathbb{R}^D$。

- **右区 `(c) 客体界面广延性读出与多构象聚合输出`（约占画布宽度 36%，对标 `method.jpg` 右侧界面特征汇聚 + 顶部协同弧线汇入最终输出）**：
  1. **客体界面限域上下文与原子能量分解面板**：
     - 扁平科学示意图：分子筛八元环微孔笼横截面内包裹季铵盐客体分子，**仅高亮孔壁桥氧原子 $u\in\mathcal{N}_{\mathrm{H}}(g)$ 指向客体原子 $g\in\mathcal{V}_{\mathrm{G}}$ 的 `GH` 通道跨界注意力连线 $\bar{\alpha}_{gu}$**，并在客体各原子上呈现局域结合能贡献 $\varepsilon_g$（旁边附简短标签：`剥离纯硅骨架自能背景`）；
     - 纯黑核心读出公式：
       - $\boldsymbol{c}_g = \sum_{u\in\mathcal{N}_{\mathrm{H}}(g)} \bar{\alpha}_{gu}\,\mathrm{MLP}_{\mathrm{ctx}}([\boldsymbol{h}_u^{(L)}\|\boldsymbol{e}_{gu}])$
       - $\varepsilon_g = \mathrm{MLP}_{\mathrm{E}}([\boldsymbol{h}_g^{(L)}\|\boldsymbol{c}_g])$
       - 单构象双单位广延求和：$\hat{E}^{(\mathrm{OSDA})} = \frac{1}{n_{\mathrm{OSDA}}}\sum_{g\in\mathcal{V}_{\mathrm{G}}}\varepsilon_g$，$\hat{E}^{(\mathrm{Si})} = \frac{1}{N_{\mathrm{Si}}}\sum_{g\in\mathcal{V}_{\mathrm{G}}}\varepsilon_g$。
  2. **顶部多构象协同支路汇入最右端最终输出框（呼应 `method.jpg` 顶部跨图虚线路径汇入最右侧模块）**：
     - 从左侧输入端引出一条清晰的顶部多构象集合路径（标注同一主客体 $K$ 个未优化对接构象集合 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$ 与最短接触统计量 $\boldsymbol{\xi}_k$），与单构象读出能量 $E_k$、客体池化表征 $\bar{\boldsymbol{h}}_k$ 一同汇入最右侧的 **`碰撞惩罚玻尔兹曼池化与最终输出` 模块**：
     - 纯黑简明公式：$w_k = \mathrm{Softmax}_k(-\beta E_k + s_k)$（$s_k \le 0$），最终输出体系有效双单位结合能 $\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})}$、$\hat{E}_{\mathrm{eff}}^{(\mathrm{Si})}$ 以及原子级可解释性谱（$\varepsilon_g, \bar{\alpha}_{gu}$）。

### 第四阶段：确认最终草图
生成草图并严格对照以下科研论文配图约束自检，供我确认并提出微调意见，确认无误后再进入 PowerPoint 原生矢量重构阶段：
1. **Overall Style & Background**：纯白背景 `#FFFFFF`，无装饰纹理或发光粒子；采用 IEEE Transactions / Nature Communications / NeurIPS 级扁平矢量科学架构风格，图形元素丰富（单胞骨架、季铵分子、异质二分图、物理核曲线、孔道跨界注意力截面图）且整洁克制。
2. **Text Color Iron Rule**：**100% 检查全图每一处中文、英文和数学公式——白底与浅色填充框上必须全部为纯黑色 `#000000`（深海蓝 `#1F4E78` 实心胶囊标题内为纯白色 `#FFFFFF`），彻底杜绝参考图 `method.jpg` 中的彩色蓝字/红字/绿字！**
3. **Layout & Arrow Semantics**：严格对齐，保持充足留白；主前向特征流使用统一粗细的实线箭头，跨模块辅助/多构象汇总流使用清晰虚线箭头，全部采用水平、垂直或标准直角折线连接，绝不交叉缠绕。
4. **PowerPoint Reconstruction Compatibility**：所有模块容器、分层堆叠块、节点圆圈与箭头均采用易被 PowerPoint 原生 Shape 精确重建的几何形状，文字与图形完全分离、零重叠。

现在请完成上述四个阶段的分析，并生成双栏通栏排版的图 2（`ZeoHGE` 模型架构图）视觉草图。
````

### Prompt 2-2：图 2 重构可编辑 PPT（generate_ppt）

> **独立文件**：igure_refer/prompts/fig2_method_2_generate_ppt.txt  
> **投喂配合材料**：上传阶段一确认定稿的 `图 2 视觉草图`

````text
你是一名顶刊 PowerPoint 科学绘图与矢量语义重构专家。
我会提供一张已经确认视觉布局与科学逻辑的论文 **图 2（`ZeoHGE` 主客体解耦多构象周期图 Transformer 架构图，借鉴 `method.jpg` 双支路异质图水平排版）** 的视觉草图图片。

你的任务不是把图片直接贴入 PPT，也不是用自动描摹生成零散路径，而是理解架构图的完整数学与模块语义，使用 **PowerPoint 原生可编辑形状（Shapes）与原生文本框组合（Text Boxes）** 100% 重新构建整张图。

### 一、核心原则：Semantic Reconstruction（语义重构）
请首先识别草图中的 12 类结构要素：
1. 左、中、右三大功能分区（`(a)` 最小镜像周期异质图与物理边编码、`(b)` 四通道主客体解耦图 Transformer、`(c)` 客体界面广延性读出与玻尔兹曼多构象汇聚输出）；
2. 各层模块主框与底部物理距离基子框；
3. 注意力投影子块（Host/Guest 独立 `Q/K/V`、四通道 `b_τ / g_τ`、`LayerNorm`、`SwiGLU`、`MLP`）；
4. 主前向数据流实线箭头；
5. 跨界通道交互边（`HG / GH` 虚线有向边）与顶部多构象汇总虚线路径；
6. 模块说明短标签与物理截断半径标注；
7. 分区标题与模块标题；
8. 全部核心数学变量、张量维度与精简公式；
9. 科学扁平插图（二维季铵阳离子球棍图、单胞分子筛骨架线框、最小镜像周期格矢小图、物理距离核小曲线、微孔笼内客体跨界注意力截面图）；
10. 纯白画布背景；
11. 模块与公式的层级分组（Group）；
12. 图层前后遮挡关系（Z-Order）。

然后使用 PowerPoint 原生元素重新建立：`Rectangle`、`Rounded Rectangle`、`Circle`、`Capsule`、`Line`、`Arrow`、`Elbow Connector`、`Text Box`、`Group`、`SVG`（仅限独立分子/孔道装饰小图标）。

### 二、页面尺寸、字体与黑白文字硬性规范
1. **推荐 PPT 页面尺寸**：宽屏双栏比例画布 `34.4 cm × 17.5 cm`（对应期刊双栏通栏宽度 `17.2 cm` 的 2 倍放大设计；PPT 内正文字号 `15~18 pt` 缩印至论文后恰好为 `7.5~9 pt` 黄金出版字号，边框线宽设为 `1.5~2.0 pt`）。
2. **文字颜色铁律（严禁任何彩色或灰色文字）**：
   - **全图所有中文、英文、数字、上下标、运算符和希腊字母，只能使用纯黑色 `#000000` 或纯白色 `#FFFFFF` 两种颜色！**
   - 白色画布与所有浅色填充模块框上的文字及数学公式，**必须 100% 设置为纯黑色 `#000000`**；
   - 仅当分区标题角标或最终输出框顶部采用深海蓝 `#1F4E78` 实心胶囊底框时，胶囊内部文字设为**纯白色 `#FFFFFF`**；
   - **绝对禁止出现 `method.jpg` 参考图中的蓝色文字、红色文字、绿色文字或灰色文字！**
3. **字体与 PowerPoint 原生文本框公式重构规范（严禁使用 PPT 内置“插入→公式”对象）**：
   | 公式/文本组成部分 | 字体名称与原生实现方式 |
   |---|---|
   | 中文模块名与注释 | **宋体（SimSun）**（模块主标题加粗，辅助短注常规） |
   | 英文算子与专名 | **Times New Roman 正体**（如 `ZeoHGE`, `OSDA`, `MLP`, `LayerNorm`, `SwiGLU`, `Softmax`, `min`, `exp`, `tanh`） |
   | 标量变量与希腊字母 | **Times New Roman 斜体**（如 *d*, *r*, *u*, *z*, *α*, *ε*, *β*, *s*, *w*, *n*, *N*, *K*, *L*, *H*, *D*, *M*, *ρ*, *τ*, *ϕ*） |
   | 向量与矩阵符号 | **Times New Roman 粗斜体（Bold Italic）**（如 **x**, **L**, **n**, **h**, **e**, **q**, **k**, **v**, **W**, **g**, **c**, **ξ**, **ϕ**） |
   | 花体图/集合符号与数域 | **Cambria Math**（如 $\mathcal{G}, \mathcal{V}, \mathcal{E}, \mathcal{S}, \mathcal{N}$ 以及实数空间 $\mathbb{R}$、示性函数 $\mathbb{I}$） |
   | 正体上下标与通道标识 | **Times New Roman 正体**，独立文本框、字号为主体的 **65%**（如 `H`, `G`, `HH`, `GG`, `HG`, `GH`, `OSDA`, `Si`, `init`, `ctx`, `eff`, `Bessel`, `vdW`） |
   | 变量上下标（如 $i, j, g, u, k, (0), (l), (l,h), (L)$） | **Times New Roman 斜体**（数字与括号正体），独立文本框、字号为主体的 **65%**，手动微调至精准角标位置 |
   | 顶标符号（如 $\tilde{\boldsymbol{h}}, \hat{\boldsymbol{h}}, \bar{\alpha}, \bar{\boldsymbol{h}}, \hat{E}$） | **独立原生字符文本框**（`~`, `^`, `¯`），置于对应字母正上方居中 |
   - **组合要求**：每一条独立数学式（例如 $d_{ij}$ 最小镜像公式、$\boldsymbol{h}_i^{(0)}$ 嵌入公式、$\alpha_{ij}^{(l,h)}$ 注意力公式、$\boldsymbol{c}_g$ 与 $\varepsilon_g$ 界面读出公式、$\hat{E}^{(\mathrm{OSDA})}/\hat{E}^{(\mathrm{Si})}$ 双单位公式、$w_k$ 玻尔兹曼公式）均须组合为一个独立 `Group`，方便整体对齐和随时展开编辑单个字符。

### 三、全文统一配色表（与图 1、图 3 完全一致）
| 语义类别 | 填充颜色 (Fill) | 边框颜色 (Stroke) | 文字颜色 (Text) | 对应架构元素 |
|---|---|---|---|---|
| 画布背景 | `#FFFFFF` | 无 | `#000000` | 纯白底色 |
| 无机分子筛骨架支路 ($\mathcal{V}_{\mathrm{H}}$) | `#E8EEF5` | `#4A7C9B` | `#000000` | 骨架输入、异质图下部骨架节点、`HH` 边、$\boldsymbol{W}_{Q/K/V,\mathrm{H}}$ 投影块 |
| 有机客体分子支路 ($\mathcal{V}_{\mathrm{G}}$) | `#E3F2EE` | `#1B9E77` | `#000000` | 客体输入、异质图上部客体节点、`GG` 边、$\boldsymbol{W}_{Q/K/V,\mathrm{G}}$ 投影块 |
| 主客体跨界通道与解耦核心 | `#EDEAF6` | `#7570B3` | `#000000` | `HG / GH` 跨界交互边、四通道偏置/门控注意力汇聚块、`SwiGLU` 更新块 |
| 物理距离基 & 多构象玻尔兹曼池化 | `#FDF3E1` | `#C88A04` | `#000000` | 左下物理距离基编码框、右上/右端玻尔兹曼池化模块 |
| 空间碰撞门控指示 ($s_k \le 0$) | `#FCECE3` | `#D95F02` | `#000000` | 碰撞惩罚输入项标注 |
| 客体界面广延读出与最终输出 | `#DCE6F1`（深徽章 `#1F4E78`） | `#1F4E78` | `#000000`（深徽章 `#FFFFFF`） | 孔壁界面上下文 $\boldsymbol{c}_g$、原子贡献 $\varepsilon_g$ 与双单位结合能输出框 |
| 异质图外容器与辅助框 | `#F5F7FA` | `#8C97A4` | `#000000` | 周期异质图 $\mathcal{G}=(\mathcal{V},\mathcal{E})$ 大底框、分区虚线外框 |

### 四、论文方法章核心公式与符号权威核对清单（纠错基准）
若 AI 草图存在任何上下标偏差或字符粘连，重构 PPT 时必须严格按以下 `manuscript_ZeoHGE.tex` 原文公式纠正：
1. **单胞最小镜像距离**：$d_{ij} = \min_{\boldsymbol{n}\in\{-1,0,1\}^3}\|\boldsymbol{x}_j - \boldsymbol{x}_i + \boldsymbol{n}\boldsymbol{L}\|_2$（晶格矩阵 $\boldsymbol{L}\in\mathbb{R}^{3\times 3}$）
2. **初始节点表征**：$\boldsymbol{h}_i^{(0)} = \mathrm{MLP}_{\mathrm{init}}([\boldsymbol{e}_{\mathrm{elem}}(z_i)\,\|\,\boldsymbol{e}_{\mathrm{role}}(r_i)\,\|\,\boldsymbol{f}_i^{\mathrm{chem}}]) \in \mathbb{R}^D$
3. **四通道与截断半径**：$\tau \in \{\mathrm{HH}, \mathrm{GG}, \mathrm{HG}, \mathrm{GH}\}$（同相 $r_c = 5.0\;\text{\AA}$，跨界 $r_c = 8.0\;\text{\AA}$）
4. **物理边特征**：包络 $u(d_{ij}; r_c^{(\tau)})$，球贝塞尔基 $\phi_m^{\mathrm{Bessel}}(d_{ij})$，有界范德华项 $\boldsymbol{\phi}^{\mathrm{vdW}}(d_{ij}) = \mathbb{I}_{\tau\in\{\mathrm{HG},\mathrm{GH}\}}[\tanh(\rho_{ij}^6), \tanh(\rho_{ij}^{12})]^{\mathrm{T}}$，拼接为 $\boldsymbol{e}_{ij}\in\mathbb{R}^{M+2}$
5. **主客体解耦投影与门控注意力**：
   - $\tilde{\boldsymbol{h}}_i^{(l)} = \mathrm{LayerNorm}(\boldsymbol{h}_i^{(l)})$，$\phi(i)\in\{\mathrm{H},\mathrm{G}\}$
   - $\boldsymbol{q}_i^{(l,h)} = \boldsymbol{W}_{Q,\phi(i)}^{(l,h)}\tilde{\boldsymbol{h}}_i^{(l)}$，$\boldsymbol{k}_j^{(l,h)} = \boldsymbol{W}_{K,\phi(j)}^{(l,h)}\tilde{\boldsymbol{h}}_j^{(l)}$，$\boldsymbol{v}_j^{(l,h)} = \boldsymbol{W}_{V,\phi(j)}^{(l,h)}\tilde{\boldsymbol{h}}_j^{(l)}$
   - $z_{ij}^{(l,h)} = \frac{(\boldsymbol{q}_i^{(l,h)})^{\mathrm{T}}\boldsymbol{k}_j^{(l,h)}}{\sqrt{d_h}} + b_\tau^{(l,h)}(\boldsymbol{e}_{ij})$，包络分段归一化权重 $\alpha_{ij}^{(l,h)}$
   - 门控消息与残差前馈：$\sum_{j\in\mathcal{N}(i)} \alpha_{ij}^{(l,h)}(\boldsymbol{v}_j^{(l,h)}\odot \boldsymbol{g}_\tau^{(l,h)}(\boldsymbol{e}_{ij}))$，`LayerNorm + SwiGLU` 输出 $\boldsymbol{h}_i^{(L)}$
6. **客体界面结合能广延性读出**：
   - 孔壁限域上下文（仅 `GH` 通道）：$\boldsymbol{c}_g = \sum_{u\in\mathcal{N}_{\mathrm{H}}(g)} \bar{\alpha}_{gu}\,\mathrm{MLP}_{\mathrm{ctx}}([\boldsymbol{h}_u^{(L)}\,\|\,\boldsymbol{e}_{gu}])$
   - 客体原子能量贡献：$\varepsilon_g = \mathrm{MLP}_{\mathrm{E}}([\boldsymbol{h}_g^{(L)}\,\|\,\boldsymbol{c}_g])$
   - 双单位结合能：$\hat{E}^{(\mathrm{OSDA})} = \frac{1}{n_{\mathrm{OSDA}}}\sum_{g\in\mathcal{V}_{\mathrm{G}}}\varepsilon_g$，$\hat{E}^{(\mathrm{Si})} = \frac{1}{N_{\mathrm{Si}}}\sum_{g\in\mathcal{V}_{\mathrm{G}}}\varepsilon_g$
7. **多构象玻尔兹曼汇聚**：集合 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$，$w_k = \frac{\exp(-\beta E_k + s_k)}{\sum_{k'=1}^K \exp(-\beta E_{k'} + s_{k'})}$，输出 $\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})}$ 与 $\hat{E}_{\mathrm{eff}}^{(\mathrm{Si})}$。

### 五、图层顺序与语义分组（Group）规范
1. **清晰图层栈**：`Background` → `Zone_Regions` → `Module_Containers` → `Graph_Nodes & Molecular_Icons` → `Edges & Flow_Arrows` → `Text_Boxes & Math_Groups` → `Annotations`
2. **标准 Group 树结构**：
   - `Group_ZoneA_MIC_Graph`
     - `Group_Input_Guest_OSDA`
     - `Group_Input_Host_Zeolite`
     - `Group_HeteroGraph_Container`（内部的节点圆圈与 `HH/GG/HG/GH` 有向边全部用原生 Shape 与 Connector 构建！）
     - `Group_Physics_EdgeBasis`
   - `Group_ZoneB_Decoupled_Transformer`
     - `Group_Phase_QKV_Projections`
     - `Group_Channel_Bias_Gate_Attention`
     - `Group_SwiGLU_FFN`
   - `Group_ZoneC_Interfacial_Readout_And_Output`
     - `Group_Pore_CrossAttention_Diagram`
     - `Group_Extensive_DualUnit_Readout`
     - `Group_Boltzmann_Ensemble_Output`
3. **图形实现划分**：异质图 $\mathcal{G}=(\mathcal{V},\mathcal{E})$ 中的全部节点圆圈、特征向量条块、连接箭头、物理曲线示意框以及所有网络模块框，**必须 100% 使用 PowerPoint 原生 Shape 重画**；仅最左侧的季铵阳离子分子与分子筛笼骨架示意图可使用干净扁平的可编辑矢量 `SVG`（或原生球棍 Shape 组合）。

### 六、最终交付物清单
完成后请一并提供：
1. 可完全独立编辑的 `.pptx` 文件；
2. 页面尺寸与双栏无损导出说明；
3. 中英文字体与数学角标字号规范表；
4. Hex 配色核对表（确保文字仅含 `#000000` 与 `#FFFFFF`）；
5. `Group` 分组层级说明；
6. 哪些局部结构使用了 `SVG`；
7. 哪些核心图结构与数学公式使用了 PowerPoint 原生 `Shape` 与 `Text Box` 组合。
````

### Prompt 2-3：图 2 生成双栏 LaTeX 引用与双语 Caption（generate_latex）

> **独立文件**：igure_refer/prompts/fig2_method_3_generate_latex.txt  
> **投喂配合材料**：将 PPT 导出为 `figures/fig2_method.pdf`（及 `.png`），在工作区对 `docs/manuscript_ZeoHGE.tex` 执行

````text
现在你是《中国科学：技术科学》与 IEEE 顶刊论文写作及 LaTeX 双栏排版专家。请阅读我绘制好的第二张配图（`figures/fig2_method.pdf` 及 `figures/fig2_method.png`）以及工作区论文源文件 `docs/manuscript_ZeoHGE.tex`（注：引言已插入图 1 `fig:intro_compare`，第 3 章实验部分的图片内容保持不动）。

现在请帮我在 `docs/manuscript_ZeoHGE.tex` 的 **第 2 章 `\section{方法}`** 中，**移除原有的旧图 `fig1_architecture_workflow.pdf`（原 `\label{fig:arch}`）**，并替换为我新绘制的 **第 2 张图片（图 2：`ZeoHGE` 模型整体架构图）**。
这张图片的核心作用是系统展示 `ZeoHGE` 的完整计算架构与数据流：包括 `(a)` 单晶胞最小镜像四通道周期异质图构建与有界范德华物理边编码、`(b)` 四通道主客体解耦多头图 Transformer 特征编码主干，以及 `(c)` 剥离纯硅骨架背景的客体界面结合能广延性读出与多构象有效结合能汇聚输出。

请严格遵守以下要求：

1. **双栏通栏排版的 LaTeX 代码与旧图清理**：
   - 彻底删除第 2 章开头原有的 `\begin{figure}[htbp] ... \includegraphics[width=\textwidth]{fig1_architecture_workflow.pdf} ... \label{fig:arch} \end{figure}` 代码块；
   - 使用双栏通栏浮动体环境 `\begin{figure*}[!t] ... \end{figure*}` 插入新图，确保双栏排版下横跨双栏宽度 `\textwidth` 且置于**所在页面顶部（一页只放这一张图）**；
   - 优先调用矢量 `PDF` 格式（`\includegraphics[width=\textwidth]{fig2_method.pdf}`，确认 `\graphicspath` 包含 `figures/` 或对应图片路径）；
   - 新图标签设为 `\label{fig:method_arch}`。

2. **规范的正文引用格式**：
   - 正文中引用该图时严格采用 `图\ref{fig:method_arch}` 以及分模块引用 `图\ref{fig:method_arch}(a)`、`图\ref{fig:method_arch}(b)`、`图\ref{fig:method_arch}(c)`（编译后对应“图2”、“图2(a)”、“图2(b)”、“图2(c)”）；
   - 同时检查并更新第 2 章章首总起段中原先对 `\ref{fig:arch}` 的旧引用语句（去掉原句中顺带提及旧图第 4 子图“高通量筛选流程如图1所示”的表述，使其精准对应新的 `ZeoHGE` 模型架构图 `图\ref{fig:method_arch}`）。

3. **撰写精炼自然的中英双语图片标题（Caption）**：
   - 严格遵循 `docs/manuscript_ZeoHGE.tex` 的双语图题格式（中文图题在上，`\\` 换行后接 `Figure 2 ...` 英文图题）；
   - 图题结构：**先用一句凝练完整的话概括 `ZeoHGE` 整体架构的核心功能，随后自然分开阐述 `(a)`、`(b)`、`(c)` 三个核心模块的作用**；
   - 行文必须自然流畅、重点突出，**严禁写成机械的“左：XXX；中：XXX；右：XXX”或“Left: XXX”**，不要在图题里罗列冗长公式，只提炼最核心的科学机制帮助读者读懂架构图。

4. **在方法章对应小节既有段落中自然嵌入分模块引用（严禁大改、严禁单独起段）**：
   - 除更新第 2 章章首总起段的总览引用（`图\ref{fig:method_arch}`）外，请在 `\subsection{最小镜像周期性异质图构建与特征编码}`（`\label{sec:mic}`）和 `\subsection{ZeoHGE模型架构}`（`\label{sec:arch}`）中各自然嵌入分模块引用：
     - 在 `2.1` 节介绍单晶胞最小镜像四通道周期图与物理距离编码的既有句子中，自然嵌入对 `图\ref{fig:method_arch}(a)` 的引用；
     - 在 `2.2` 节第一段介绍主客体解耦多头图 Transformer 层以及第二段介绍客体界面广延性读出机制的既有句子中，分别自然嵌入对 `图\ref{fig:method_arch}(b)` 与 `图\ref{fig:method_arch}(c)` 的引用。
   - **重要写作约束**：所有新增引用**绝对不要单独另起一段**，仅用简短自然的短语融入原有句子内部，且各处引导语应富于自然变化（例如“如图\ref{fig:method_arch}(a)所示”、“结合图\ref{fig:method_arch}(b)的解耦编码结构”、“遵循图\ref{fig:method_arch}(c)所示的客体界面读出机制”等，切忌处处机械重复同一句式）；正文不额外增加解释图片的长句。

5. **最小化改动原则**：
   - 严格保持 `2.1`～`2.4` 节的所有公式编号、符号定义与技术推导原封不动，不要触碰第 3 章实验部分的内容。
````

## 五、图 3 提示词组（方法章后半部：两阶段微调与碰撞门控玻尔兹曼池化图，参考 two_stage_train.jpg）

### Prompt 3-1：图 3 绘制视觉草图（draw_draft）

> **独立文件**：igure_refer/prompts/fig3_two_stage_1_draw_draft.txt  
> **投喂配合材料**：上传 `docs/manuscript_ZeoHGE.tex` + `figure_refer/two_stage_train.jpg`

````text
你现在是一名“顶级学术论文可视化设计专家 + 科学插图设计师 + PowerPoint 矢量图重构专家”，熟悉《中国科学：技术科学》、IEEE Transactions、Elsevier、Information Fusion、Nature Communications、NeurIPS、ICML、ICLR 等顶刊与顶会中的两阶段训练范式图（Two-Stage Training & Fine-Tuning Mechanism Diagram）和物理门控池化示意图设计。

我的目标不是简单生成一张好看的图片，而是建立一套完整的论文配图工作流：
论文原文 → 科学逻辑解析 → 图示信息架构 → 视觉风格设计 → AI 视觉草图 → 可编辑 PowerPoint 重构 → 最终论文图。

我会提供以下材料：

【A. 论文原文】
论文题目：《面向分子筛有机结构导向剂筛选的主客体解耦多构象周期图神经网络》
第 2.3 节“基于空间碰撞惩罚的玻尔兹曼多构象池化”与第 2.4 节“双联合损失函数与两阶段训练策略”原文核心内容摘录如下（同时我也上传了完整论文原文 `manuscript_ZeoHGE.tex`）：
1. 为什么需要两阶段渐进训练：
   - 在力场结构优化单构象上预训练的高精度主客体解耦界面编码器对短程原子排斥高度敏感；而在实际高通量筛选中，分子对接（如 VOID）快速生成的均为未经力场结构优化的多构象集合 S = {G_k}_{k=1}^K，其中既包含几何合理的低能优势姿态，也混杂与孔壁发生局部原子穿模重叠（d_{min,k} < d_clash）的异常构象，直接推理会导致严重预测失准，简单等权平均池化又会抹平高低能构象的热力学权重差异。
2. 第一阶段（平衡态单构象预训练）与未优化多构象训练集合构造（2.4 节）：
   - 第一阶段：在经经典力场结构优化的平衡态单构象数据集 G* 上，对单构象编码主干（最小镜像周期图 + 四通道解耦图 Transformer + 客体界面读出）开展端到端预训练（初始学习率 η_1 = 8×10^-4），使模型充分掌握周期性孔道几何约束与平衡态主客体界面能量分解规律。
   - 多构象扰动与碰撞姿态构造（非可训练采样）：面向真实分子对接场景，通过对孔腔内客体分子施加随机刚体平移与旋转扰动（x̃_g = R_k x_g + Δt_k），并按一定比例注入局部空间碰撞姿态（d_{min,k} < d_clash，阈值 d_clash = 1.85 Å），构造每体系 K 个未优化候选构象集合 S = {G_k}_{k=1}^K。
3. 第二阶段（融合空间碰撞门控与可学习逆温度玻尔兹曼池化的分层学习率协同微调，2.3 节 & 2.4 节）：
   - 加载第一阶段预训练主干权重，采用分层学习率协同微调：主干网络维持较小学习率（η_backbone = 5×10^-5）以稳固已学平衡态物理表征；顶层多构象玻尔兹曼池化与门控模块采用 10 倍较大学习率（η_pool = 5×10^-4）快速收敛空间碰撞惩罚项与逆温度参数 β。
   - 并行特征与距离统计提取：共享主干对 K 个构象并行前向推理，输出各构象预测结合能 E_k = Ê_k^(OSDA)、客体图级平均池化特征 h̄_k = |V_G|^-1 Σ_{g ∈ V_G} h_{g,k}^(L) 以及主客体跨界最短接触距离统计量 ξ_k = [d_{min,k}, d_{q05,k}]^T。
   - 双支路空间碰撞惩罚门控偏置（严格非正 s_k ≤ 0）：结合神经特征门控项与物理短程排斥门控项：
     s_k = -Softplus(MLP_clash([h̄_k || ξ_k])) - κ_phys Softplus((d_clash - d_{min,k}) / τ_c) ≤ 0
     （其中 κ_phys = Softplus(κ̃) > 0 为可学习物理碰撞刚度系数，τ_c > 0 为平滑尺度参数；当 d_{min,k} < d_clash 时 s_k 陡降至显著负值，直接门控阻断穿模构象）。
   - 可学习逆温度与玻尔兹曼门控加权池化：引入受下界约束的可学习逆温度 β = β_min + Softplus(β̃) > 0，计算归一化玻尔兹曼权重 w_k 并输出多构象有效双单位结合能：
     w_k = exp(-β E_k + s_k) / Σ_{k'=1}^K exp(-β E_{k'} + s_{k'})
     Ê_eff^(OSDA) = Σ_{k=1}^K w_k E_k，   Ê_eff^(Si) = (n_OSDA / N_Si) Ê_eff^(OSDA)
   - 优良数学不变性与物理机制：K = 1 时恒满足 w_1 = 1（单构象恒等退化 Ê_eff ≡ E_1）；K > 1 时满足构象集合严格置换不变性；物理上同时实现“碰撞门控屏蔽穿模伪低能姿态”与“玻尔兹曼因子聚焦低能热力学优势态”。
4. 双单位回归与排序一致性联合损失函数（两阶段统一监督目标，2.4 节）：
   L = L_Huber(Ê^(OSDA), E*^(OSDA)) + λ_Si L_Huber(Ê^(Si), E*^(Si)) + λ_rank L_rank(Ê^(OSDA), E*^(OSDA))

【B. 风格参考图】
我上传的参考图 `two_stage_train.jpg`。
参考图主要用于借鉴其**外层圆角虚线总容器 + 上下堆叠双色浅底圆角面板 `(a)` 与 `(b)` + 上层三步分子构象递进演化（配宽箭头及箭头下方紧凑数学式）+ 下层虚线子框模块化机制解析**的版式语言：
1. 借鉴上半区“平衡态结构 → 宽箭头（附扰动公式）→ 姿态扰动结构（附旋转弯曲小箭头）→ 宽箭头（附第二重噪声/碰撞条件）→ 最终含噪/多构象输入”的直观物理递进表达；
2. 借鉴下半区“浅色圆角大底板内嵌套虚线圆角功能子框，清晰串联模型微调推理与物理机制等价说明框”的紧凑双层构图；
3. **极其重要的排他与清理要求**：
   - **彻底去掉参考图顶部的 PPT 幻灯片大标题栏（`Frad: Fractional Denoising` 及蓝色横线）和右下角页码 `36`**！我们的图是严谨的学术期刊正文插图，绝不能像汇报 PPT 截图；
   - **严禁照搬参考图中的去噪内容与公式**（严禁出现 dihedral angle noise Δψ、coordinate noise Δx ~ N(0, τ²I)、Fractional Denoising、approximate force field 弹簧球等内容！必须 100% 替换为本文孔腔内 OSDA 的“第一阶段平衡态预训练 + 刚体平移旋转与空间碰撞多构象构造”与“第二阶段分层学习率玻尔兹曼门控协同微调”）；
   - **严禁模仿参考图中的灰色文字（如参考图中的浅灰字）与 3D 光泽球棍渲染**！所有分子筛孔腔与客体分子采用清爽的 2D 扁平科研矢量图示，且**全图所有文字与公式必须严格仅用纯黑 `#000000`（及深色实心胶囊内的纯白 `#FFFFFF`）**！

【C. 图的用途】
Figure 编号：
图 3（Figure 3）
主要用途：
插入论文 **第 2 章 方法（Section 2.3 与 2.4 节）**，采用**双栏通栏排版**（`figure*`，版心宽度 `17.2 cm`）。用于专门阐明 `ZeoHGE` 的**两阶段渐进微调训练思路**，重点突出第一阶段平衡态表征预训练与多构象碰撞采样如何衔接至第二阶段**基于双支路空间碰撞门控 $s_k$ 与可学习逆温度 $\beta$ 的玻尔兹曼加权池化及分层学习率协同微调**。

【D. 我的特殊要求（硬性铁律）】
1. **文字颜色铁律（极其重要）**：**全图所有文字（包括面板主标题、子框标题、箭头说明、图标标签、全部数学变量与公式）只能出现纯黑色 `#000000` 和纯白色 `#FFFFFF` 两种颜色！** 白色背景与所有浅色面板/模块框上的文字必须 100% 使用**纯黑色 `#000000`**（严禁像 `two_stage_train.jpg` 那样使用灰色字体，也严禁使用任何彩色字体）；仅当局部阶段徽章采用深海蓝 `#1F4E78` 实心底框时，徽章内文字可使用**纯白色 `#FFFFFF`**。
2. **图内语言与术语规范**：全部说明文字采用规范精炼的**中文**，保留标准英文专名（`ZeoHGE`、`OSDA`、`MLP`、`Softplus`、`Softmax`、`Huber`）；严禁出现“弛豫”，统一使用“力场结构优化 / 未优化”。
3. 严禁使用复杂 3D 光泽渲染，孔道横截面与季铵盐客体姿态统一采用干净的 2D 扁平矢量科学示意图。
4. 人工智能顶会、IEEE Transactions 与《中国科学：技术科学》双栏出版级风格，数学符号与正文 2.3、2.4 节 100% 一致。

请按照以下四个阶段推进工作：

### 第一阶段：科学逻辑解析
首先不要直接画图。阅读论文 2.3 与 2.4 节原文及参考图版式，回答：
1. 为什么单阶段训练无法同时兼顾“平衡态高精度”与“未优化多构象抗碰撞鲁棒性”，而两阶段分层学习率微调 + 碰撞门控玻尔兹曼池化能够破解这一矛盾？
2. 读者阅读完上半区 `(a)` 与下半区 `(b)` 后，必须清晰看懂哪两条耦合主线（数据构象演化流 + 权重迁移与分层学习率微调流）？
3. 哪些关键数学符号与门控/池化/损失公式（$\mathcal{G}^*$, $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$, $d_{\min,k}$, $d_{\mathrm{clash}}$, $\bar{\boldsymbol{h}}_k$, $\boldsymbol{\xi}_k$, $s_k \le 0$, $\kappa_{\mathrm{phys}}$, $\beta$, $w_k$, $E_k$, $\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})}$, $\hat{E}_{\mathrm{eff}}^{(\mathrm{Si})}$, $\eta_{\mathrm{backbone}} \ll \eta_{\mathrm{pool}}$, $\mathcal{L}$）必须在图中准确呈现？
4. 哪些工程训练细节（如批次动态子采样索引重映射、`float64` 减最大值防上溢细节、具体 Huber 阈值数值）必须省略以保持画面清爽？

### 第二阶段：沿用全文统一视觉系统（与图 1、图 2 完全统一）
严格沿用全文统一低饱和科研色板：
- 外层圆角虚线总边框：纯白底 `#FFFFFF`，石板灰虚线边框 `#8C97A4`
- 上半区面板 `(a)` 底色：极浅清透钢蓝/青绿过渡或统一浅灰蓝底 `#F5F7FA`（配 `#4A7C9B` 细边框）；其中分子筛孔道壁用钢蓝系（`#E8EEF5` / `#4A7C9B`），合理客体分子用青翠绿系（`#E3F2EE` / `#1B9E77`），发生孔壁原子穿模的碰撞姿态高亮区用珊瑚橙红系（`#FCECE3` / `#D95F02`）
- 下半区面板 `(b)` 底色：暖琥珀极浅底 `#FDF8EC` 或浅紫灰容器，内部嵌套三个清晰模块：
  - 共享编码主干（慢速微调）：浅紫罗兰 `#EDEAF6`，深边框 `#7570B3`
  - 双支路空间碰撞惩罚门控（$s_k \le 0$）：浅珊瑚橙 `#FCECE3`，深边框 `#D95F02`
  - 可学习逆温度玻尔兹曼池化（$w_k$）：浅暖琥珀 `#FDF3E1`，深边框 `#C88A04`
  - 最终有效结合能与联合损失监督输出 / 物理不变性框：浅深海蓝 `#DCE6F1`，深边框 `#1F4E78`（实心阶段角标 `#1F4E78` 内用纯白字 `#FFFFFF`，其余全图所有文字与公式 100% 纯黑 `#000000`）

### 第三阶段：生成精确布局的草图（借鉴 `two_stage_train.jpg` 上下双圆角面板结构）
请按如下精确结构描述布局比例、对齐关系、箭头含义与文本位置，并生成 16:9 宽屏双栏通栏视觉草图（**注意：顶部无 PPT 标题横条，右下无页码**）：

- **外层圆角虚线框**内上下排布两个等宽圆角面板：
- **上层圆角面板 `(a) 第一阶段：平衡态单构象预训练与未优化多构象集合构建`（约占高度 46%）**：
  - **左侧（平衡态预训练模块，约占宽度 30%）**：
    - 绘制扁平二维示意图：分子筛八元环微孔笼横截面中央端正停驻力场结构优化平衡态季铵盐客体 $\mathcal{G}^*$（标注 $d_{\min} \ge d_{\mathrm{clash}}$），向右/向上连接紧凑的 `ZeoHGE 单构象编码主干（端到端预训练）` 模块框（标注预训练学习率 $\eta_1$ 与双单位+排序联合损失 $\mathcal{L}$）。
  - **中左宽实心箭头 1**：上方纯黑标签 `刚体平移与旋转扰动（非可训练采样）`，下方纯黑紧凑公式 $\tilde{\boldsymbol{x}}_g = \boldsymbol{R}_k \boldsymbol{x}_g + \boldsymbol{\Delta t}_k$。
  - **中部（姿态涨落构象，约占宽度 22%）**：绘制微孔笼内客体发生平移偏移与旋转摆动的扁平示意图 $\mathcal{G}_k$（客体周围配简洁的弧形旋转小箭头与平移小箭头）。
  - **中右宽实心箭头 2**：上方纯黑标签 `局部空间碰撞姿态注入`，下方纯黑紧凑判据 $d_{\min,k} < d_{\mathrm{clash}}$。
  - **右侧（未优化多构象集合，约占宽度 26%）**：绘制同一微孔笼内叠加/并列排布的 $K$ 个未优化候选构象集合 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$（同时包含青翠绿低能合理姿态，以及与孔壁桥氧发生重叠穿模、带珊瑚橙警示圈的空间碰撞姿态）。

- **层间纵向衔接箭头（清晰无交叉）**：
  1. **左侧权重迁移虚线/实线箭头**：从上层预训练好的 `单构象编码主干` 垂直向下指入下层的 `共享编码主干`，旁附纯黑标签：`加载预训练权重 · 小学习率稳固表征`（$\eta_{\mathrm{backbone}}$）；
  2. **右侧多构象数据输入箭头**：将上层右侧生成的未优化多构象集合 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$ 清晰引入下层训练管线（保持下层从左到右或清晰顺畅的单向模块化流向，避免混乱交叉）。

- **下层圆角面板 `(b) 第二阶段：融合空间碰撞门控与玻尔兹曼池化的分层学习率协同微调`（约占高度 50%）**：
  - 采用自左向右清晰对齐的四个虚线/实线圆角子模块：
  1. **子模块 1（共享主干并行编码，慢速微调 $\eta_{\mathrm{backbone}}$）**：
     - 输入多构象集合 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$，并行输出各构象单构象能量 $E_k$、客体平均特征 $\bar{\boldsymbol{h}}_k$ 及跨界最短接触统计量 $\boldsymbol{\xi}_k = [d_{\min,k},\, d_{\mathrm{q05},k}]^{\mathrm{T}}$。
  2. **子模块 2（双支路空间碰撞惩罚门控，快速微调 $\eta_{\mathrm{pool}} = 10\eta_{\mathrm{backbone}}$）**：
     - 展示神经门控支路 $\mathrm{MLP}_{\mathrm{clash}}([\bar{\boldsymbol{h}}_k\|\boldsymbol{\xi}_k])$ 与物理短程排斥支路 $\kappa_{\mathrm{phys}}\,\mathrm{Softplus}((d_{\mathrm{clash}}-d_{\min,k})/\tau_{\mathrm{c}})$ 经负 `Softplus` 汇合输出严格非正惩罚偏置 $s_k \le 0$，附带简洁门控阶跃示意小曲线（$d_{\min,k} < d_{\mathrm{clash}}$ 时 $s_k \ll 0$ 强力阻断）。
  3. **子模块 3（可学习逆温度玻尔兹曼加权池化，快速微调 $\eta_{\mathrm{pool}}$）**：
     - 展示可学习逆温度 $\beta = \beta_{\min} + \mathrm{Softplus}(\tilde{\beta}) > 0$ 与门控偏置 $s_k$ 共同计算玻尔兹曼权重：
       $w_k = \frac{\exp(-\beta E_k + s_k)}{\sum_{k'=1}^K \exp(-\beta E_{k'} + s_{k'})}$
     - 内配直观的 $K$ 构象权重分布迷你柱状图（碰撞姿态权重 $w_k \approx 0$ 被压零，低能合理优势姿态获高权重），汇总输出有效双单位结合能 $\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})} = \sum_{k=1}^K w_k E_k$ 与 $\hat{E}_{\mathrm{eff}}^{(\mathrm{Si})}$，连接至双单位 `Huber` + 成对排序联合损失 $\mathcal{L} = \mathcal{L}_{\mathrm{Huber}}^{(\mathrm{OSDA})} + \lambda_{\mathrm{Si}}\mathcal{L}_{\mathrm{Huber}}^{(\mathrm{Si})} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}$ 完成端到端微调。
  4. **子模块 4（物理机制与数学不变性虚线子框，呼应 `two_stage_train.jpg` 底部虚线物理等价框）**：
     - 简明总结三项核心性质（纯黑文字 + 简洁小图标）：
       ① `物理屏蔽穿模伪低能 · 玻尔兹曼聚焦优势态`；
       ② `$K=1$ 单构象恒等退化（$w_1 \equiv 1$）`；
       ③ `$K>1$ 构象集合严格置换不变性`。

### 第四阶段：确认最终草图
生成草图并严格对照以下科研配图约束进行自检，供我审阅修改，确认无误后再进入 PowerPoint 矢量重构：
1. **Overall Style & Background**：纯白画布 `#FFFFFF`，去除一切 PPT 汇报页眉与页码；符合 IEEE Transactions / Nature Communications / NeurIPS 级扁平矢量方法机制图，图标丰富（孔道内客体平衡/旋转/穿模姿态对比、门控曲线、玻尔兹曼权重柱状图）且无任何杂乱装饰。
2. **Text Color Iron Rule**：**100% 核查全图文字——白底、浅灰蓝面板、浅珊瑚面板、浅琥珀面板上的所有中文、英文和数学公式必须全部为纯黑色 `#000000`（深海蓝 `#1F4E78` 实心阶段徽章内为纯白色 `#FFFFFF`），彻底消除 `two_stage_train.jpg` 中的浅灰色字体及任何彩色字体！**
3. **Arrow & Hierarchy Semantics**：前向数据与采样流用实线箭头，权重迁移与梯度/损失监督分支用清晰虚线箭头并配简短纯黑标签，分层学习率（$\eta_{\mathrm{backbone}}$ vs. $\eta_{\mathrm{pool}}$）对比一目了然。
4. **PowerPoint Reconstruction Compatibility**：所有外框、圆角面板、虚线子框、宽箭头、柱状小图与公式均可由 PowerPoint 原生 Shape 与原生文本框无损重建。

现在请依次完成上述四个阶段，并生成双栏通栏排版的图 3（两阶段微调与碰撞门控玻尔兹曼池化机制图）视觉草图。
````

### Prompt 3-2：图 3 重构可编辑 PPT（generate_ppt）

> **独立文件**：igure_refer/prompts/fig3_two_stage_2_generate_ppt.txt  
> **投喂配合材料**：上传阶段一确认定稿的 `图 3 视觉草图`

````text
你是一名顶刊 PowerPoint 科学绘图与矢量语义重构专家。
我会提供一张已经确认视觉布局与科学内容的论文 **图 3（`ZeoHGE` 两阶段渐进微调与空间碰撞门控玻尔兹曼池化机制图，借鉴 `two_stage_train.jpg` 上下双圆角面板排版）** 的视觉草图图片。

你的任务不是简单插入位图，也不是用自动描摹生成杂乱路径，而是基于论文方法语义，使用 **PowerPoint 原生可编辑形状（Shapes）与原生文本框组合（Text Boxes）** 100% 重新构建整张图。

### 一、核心原则：Semantic Reconstruction（语义重构）
请首先识别草图中的 12 类结构要素：
1. 外层圆角虚线总容器以及上下堆叠的两个大圆角面板 `(a)` 与 `(b)`；
2. 面板内部的功能模块框与物理机制虚线子框；
3. 子支路模块（神经特征碰撞门控支路、物理短程排斥支路、可学习逆温度支路、分层学习率标注胶囊）；
4. 构象扰动宽箭头（Block Arrows）与前向推理实线箭头；
5. 阶段间预训练权重迁移虚线箭头与联合损失反向监督虚线连接线；
6. 阶段状态与分层学习率短标签；
7. `(a)`、`(b)` 面板主标题及各子模块标题；
8. 刚体扰动、碰撞惩罚 $s_k$、逆温度 $\beta$、玻尔兹曼权重 $w_k$ 与联合损失 $\mathcal{L}$ 等核心数学表达式；
9. 科学扁平插图（微孔笼内平衡态客体 $\mathcal{G}^*$、刚体平移旋转姿态 $\mathcal{G}_k$、含孔壁碰撞穿模的多构象集合 $\mathcal{S}$、碰撞门控阶跃小曲线、$K$ 构象玻尔兹曼权重迷你柱状图）；
10. 纯白画布背景（确认无任何 PPT 幻灯片页眉标题条或页码）；
11. 模块与数学公式的语义分组（Group）；
12. 图层叠加顺序（Z-Order）。

然后使用 PowerPoint 原生元素重新建立：`Rectangle`、`Rounded Rectangle`（实线与虚线边框）、`Circle`、`Capsule`、`Block Arrow`、`Line Arrow`、`Elbow Connector`、`Text Box`、`Group`、`SVG`（仅限独立分子结构装饰小图）。

### 二、页面尺寸、字体与黑白文字硬性规范
1. **推荐 PPT 页面尺寸**：宽屏双栏比例画布 `34.4 cm × 18.0 cm`（对应期刊双栏通栏版心宽度 `17.2 cm` 的 2 倍无损缩放比例；PPT 内正文字号 `15~18 pt` 缩印后对应出版级 `7.5~9 pt`，边框线宽设为 `1.5~2.0 pt`）。
2. **文字颜色铁律（严禁灰色字与彩色字）**：
   - **全图所有中文、英文、数字、希腊字母、上下标与运算符，只能使用纯黑色 `#000000` 或纯白色 `#FFFFFF` 两种颜色！**
   - 白色画布、浅色圆角面板及所有浅色模块框上的文字与数学公式，**必须 100% 设置为纯黑色 `#000000`**；
   - 仅当阶段徽章采用深海蓝 `#1F4E78` 实心胶囊底框时，胶囊内部文字设为**纯白色 `#FFFFFF`**；
   - **绝对禁止照搬 `two_stage_train.jpg` 参考图中的浅灰色文字（如灰色的标签说明）或任何彩色文字！**
3. **字体与 PowerPoint 原生文本框公式重构规范（严禁使用 PPT“插入→公式”内置公式对象）**：
   | 公式/文本组成部分 | 字体名称与原生实现方式 |
   |---|---|
   | 中文标题与机制说明 | **宋体（SimSun）**（面板 `(a)/(b)` 标题与子模块标题加粗，辅助标注常规） |
   | 英文算子与专名 | **Times New Roman 正体**（如 `ZeoHGE`, `OSDA`, `MLP`, `Softplus`, `Softmax`, `Huber`, `exp`） |
   | 标量变量与希腊字母 | **Times New Roman 斜体**（如 *d*, *s*, *w*, *E*, *K*, *n*, *N*, *β*, *κ*, *τ*, *η*, *λ*） |
   | 向量与旋转/平移量 | **Times New Roman 粗斜体（Bold Italic）**（如 **x**, **R**, **Δt**, **h**, **ξ**） |
   | 花体集合、图与损失符号 | **Cambria Math**（如 $\mathcal{G}, \mathcal{S}, \mathcal{V}, \mathcal{L}$） |
   | 正体上下标修饰符 | **Times New Roman 正体**，独立文本框、字号为主体的 **65%**（如 `min`, `q05`, `clash`, `phys`, `c`, `eff`, `OSDA`, `Si`, `Huber`, `rank`, `backbone`, `pool`） |
   | 变量上下标（如 $k, k', g, 1, *$） | **Times New Roman 斜体**（数字与 `*` 正体），独立文本框、字号为主体的 **65%**，精确对齐角标位置 |
   | 顶标符号（如 $\tilde{\boldsymbol{x}}, \bar{\boldsymbol{h}}, \tilde{\beta}, \tilde{\kappa}, \hat{E}$） | **独立原生字符文本框**（`~`, `¯`, `^`），置于对应字母正上方居中 |
   - **组合要求**：每一条数学表达式（如 $\mathcal{S}=\{\mathcal{G}_k\}_{k=1}^K$、$s_k$ 门控公式、$\beta$ 逆温度公式、$w_k$ 玻尔兹曼权重公式、$\hat{E}_{\mathrm{eff}}$ 有效结合能公式、$\mathcal{L}$ 联合损失公式）均须独立组合为一个二级 `Group`，既可整体移动对齐，又可随时展开修改任意字符。

### 三、全文统一配色表（与图 1、图 2 完全一致）
| 语义类别 | 填充颜色 (Fill) | 边框颜色 (Stroke) | 文字颜色 (Text) | 对应元素 |
|---|---|---|---|---|
| 画布背景 & 外层虚线框 | `#FFFFFF` | `#8C97A4`（虚线） | `#000000` | 纯白画布与最外层圆角虚线容器 |
| 面板 `(a)` / 中性底板 | `#F5F7FA` | `#8C97A4` | `#000000` | 上层面板底框及下层物理不变性虚线子框 |
| 分子筛孔道壁 ($\mathcal{V}_{\mathrm{H}}$) | `#E8EEF5` | `#4A7C9B` | `#000000` | 八元环微孔笼孔壁横截面环结构 |
| 合理平衡/扰动客体 ($\mathcal{V}_{\mathrm{G}}$) | `#E3F2EE` | `#1B9E77` | `#000000` | 平衡态客体 $\mathcal{G}^*$、合理候选姿态、高权重优势柱条 |
| 编码主干与权重迁移 | `#EDEAF6` | `#7570B3` | `#000000` | 第一阶段预训练主干、第二阶段慢学习率共享编码主干（$\eta_{\mathrm{backbone}}$） |
| 空间碰撞姿态与碰撞门控 ($s_k$) | `#FCECE3` | `#D95F02` | `#000000` | 孔壁原子穿模警示圈、双支路空间碰撞惩罚门控模块、压零碰撞柱条 |
| 玻尔兹曼池化与逆温度 ($\beta, w_k$) | `#FDF3E1` | `#C88A04` | `#000000` | 可学习逆温度 $\beta$ 与玻尔兹曼加权池化模块（$\eta_{\mathrm{pool}}$）、上层过渡宽箭头 |
| 有效结合能输出与联合损失 ($\mathcal{L}$) | `#DCE6F1`（深徽章 `#1F4E78`） | `#1F4E78` | `#000000`（深徽章 `#FFFFFF`） | $\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})}/\hat{E}_{\mathrm{eff}}^{(\mathrm{Si})}$ 输出框、双单位 `Huber` + 排序损失框 |

### 四、论文 2.3 & 2.4 节核心公式与术语权威核对表（纠错基准）
若 AI 草图中存在字符模糊或公式简写偏差，重构 PPT 时必须严格按以下 `manuscript_ZeoHGE.tex` 原文标准纠正：
1. **刚体扰动与碰撞阈值**：$\tilde{\boldsymbol{x}}_g = \boldsymbol{R}_k \boldsymbol{x}_g + \boldsymbol{\Delta t}_k$，局部空间碰撞判据 $d_{\min,k} < d_{\mathrm{clash}}$（论文实验设定 $d_{\mathrm{clash}} = 1.85\;\text{\AA}$），多构象集合 $\mathcal{S} = \{\mathcal{G}_k\}_{k=1}^K$。
2. **分层学习率关系**：主干网络小学习率 $\eta_{\mathrm{backbone}}$（稳固平衡态物理表征），多构象门控与池化模块较大学习率 $\eta_{\mathrm{pool}} = 10\,\eta_{\mathrm{backbone}}$（快速收敛碰撞惩罚项与逆温度 $\beta$）。
3. **单构象并行输出三元组**：预测结合能 $E_k = \hat{E}_k^{(\mathrm{OSDA})}$，客体平均表征 $\bar{\boldsymbol{h}}_k = |\mathcal{V}_{\mathrm{G}}|^{-1}\sum_{g\in\mathcal{V}_{\mathrm{G}}}\boldsymbol{h}_{g,k}^{(L)}$，最短接触距离统计量 $\boldsymbol{\xi}_k = [d_{\min,k},\, d_{\mathrm{q05},k}]^{\mathrm{T}}$。
4. **空间碰撞惩罚偏置（严格非正）**：
   $s_k = -\mathrm{Softplus}\!\big(\mathrm{MLP}_{\mathrm{clash}}([\bar{\boldsymbol{h}}_k\,\|\,\boldsymbol{\xi}_k])\big) - \kappa_{\mathrm{phys}}\,\mathrm{Softplus}\!\left(\frac{d_{\mathrm{clash}} - d_{\min,k}}{\tau_{\mathrm{c}}}\right) \le 0$
5. **可学习逆温度**：$\beta = \beta_{\min} + \mathrm{Softplus}(\tilde{\beta}) > 0$。
6. **玻尔兹曼门控权重与有效双单位结合能**：
   $w_k = \frac{\exp(-\beta E_k + s_k)}{\sum_{k'=1}^K \exp(-\beta E_{k'} + s_{k'})}$，$\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})} = \sum_{k=1}^K w_k E_k$，$\hat{E}_{\mathrm{eff}}^{(\mathrm{Si})} = \frac{n_{\mathrm{OSDA}}}{N_{\mathrm{Si}}}\hat{E}_{\mathrm{eff}}^{(\mathrm{OSDA})}$。
7. **联合优化损失**：
   $\mathcal{L} = \mathcal{L}_{\mathrm{Huber}}^{(\mathrm{OSDA})} + \lambda_{\mathrm{Si}}\mathcal{L}_{\mathrm{Huber}}^{(\mathrm{Si})} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}$。
8. **数学不变性表述**：`$K=1$ 单构象恒等退化（$w_1 \equiv 1$）` 与 `$K>1$ 构象集合置换不变性`。

### 五、图层顺序与语义分组（Group）规范
1. **清晰图层栈**：`Background` → `Outer_Dashed_Frame & Panel_Backgrounds` → `Submodule_Boxes` → `Pore_Pose_Illustrations & Charts` → `Block_Arrows & Connectors` → `Text_Boxes & Math_Groups` → `Annotations`
2. **标准 Group 树结构**：
   - `Group_Outer_Container`
   - `Group_PanelA_Stage1_And_PoseSampling`
     - `Group_Equilibrium_Pretrain`
     - `Group_Arrow1_RigidPerturb`
     - `Group_Perturbed_Pose`
     - `Group_Arrow2_ClashInjection`
     - `Group_Unoptimized_Ensemble_S`
   - `Group_InterStage_Transfer_Connectors`
   - `Group_PanelB_Stage2_Boltzmann_Finetune`
     - `Group_Shared_Backbone_SlowLR`
     - `Group_DualBranch_ClashGate_FastLR`
     - `Group_LearnableBeta_BoltzmannPool`
     - `Group_JointLoss_Supervision`
     - `Group_PhysicalMechanism_And_Invariance`
3. **图形实现要求**：孔壁环框、碰撞警示圈、旋转弧线箭头、门控阶跃示意小图、玻尔兹曼权重迷你柱状图以及所有圆角实线/虚线框与宽箭头，**优先 100% 使用 PowerPoint 原生 Shape 绘制**（仅内部二维季铵阳离子分子骨架可用可编辑矢量 `SVG` 或原生圆球+线条组合），确保后期每一个节点和柱高均可自由调整。

### 六、最终交付物清单
完成后请同时给出：
1. 可完全编辑的 `.pptx` 文件；
2. 页面尺寸与导出 PDF 说明；
3. 字体与角标字号规范表；
4. Hex 配色核对表（确认文字 100% 仅为 `#000000` 与 `#FFFFFF`）；
5. 完整 `Group` 层级结构；
6. 哪些分子局部元素使用了 `SVG`；
7. 哪些科学结构与公式使用了 PowerPoint 原生 `Shape` 与 `Text Box` 组合。
````

### Prompt 3-3：图 3 生成双栏 LaTeX 引用与双语 Caption（generate_latex）

> **独立文件**：igure_refer/prompts/fig3_two_stage_3_generate_latex.txt  
> **投喂配合材料**：将 PPT 导出为 `figures/fig3_two_stage_train.pdf`（及 `.png`），在工作区对 `docs/manuscript_ZeoHGE.tex` 执行

````text
现在你是《中国科学：技术科学》与 IEEE 顶刊论文写作及 LaTeX 双栏排版专家。请阅读我绘制好的第三张配图（`figures/fig3_two_stage_train.pdf` 及 `figures/fig3_two_stage_train.png`）以及工作区论文源文件 `docs/manuscript_ZeoHGE.tex`（注：引言已插入图 1 `fig:intro_compare`，方法章前半部分已插入图 2 `fig:method_arch`，第 3 章实验部分的图片内容保持不动）。

现在请帮我在 `docs/manuscript_ZeoHGE.tex` 的 **第 2 章 `\section{方法}` 后半部分（2.3 节与 2.4 节）** 插入 **第 3 张图片（图 3：`ZeoHGE` 两阶段渐进微调策略与碰撞门控玻尔兹曼池化机制图）**。
这张图片的核心作用是直观展示模型的两阶段训练与抗噪聚合机制：`(a)` 第一阶段在力场结构优化平衡态单构象上的主干预训练，以及通过刚体平移旋转扰动与局部空间碰撞姿态注入构建未优化多构象训练集合；`(b)` 第二阶段加载预训练主干权重后采用分层学习率协同微调，利用双支路空间碰撞惩罚门控压制穿模构象并结合可学习逆温度玻尔兹曼池化稳健输出体系有效结合能。

请严格遵守以下要求：

1. **双栏通栏排版的 LaTeX 代码与页面布局**：
   - 使用双栏通栏浮动体环境 `\begin{figure*}[!t] ... \end{figure*}` 插入该图，确保双栏排版下横跨双栏宽度 `\textwidth` 且固定置于**所在页面顶部**；
   - 调整浮动体在 `2.3` / `2.4` 节源码中的放置位置，确保编译后**图 2 与图 3 分别位于不同页面的顶部（严格保证一页最多只有一张通栏大图）**；
   - 优先使用矢量 `PDF` 格式（`\includegraphics[width=\textwidth]{fig3_two_stage_train.pdf}`，确认 `\graphicspath` 包含 `figures/` 或对应矢量图路径）；
   - 图片标签统一设为 `\label{fig:two_stage_train}`。

2. **规范的正文引用格式与全篇图片序号一致性检查**：
   - 正文中引用该图时严格采用 `图\ref{fig:two_stage_train}`、`图\ref{fig:two_stage_train}(a)` 与 `图\ref{fig:two_stage_train}(b)`（编译后显示为“图3”、“图3(a)”、“图3(b)”）；
   - **顺延编号一致性核对**：由于引言新增了图 1、方法章替换为图 2 与图 3，第 3 章实验部分的 6 张实验图通过 `\ref{...}` 会自动顺延为“图4”～“图9”。请在不改动第 3 章实验正文和实验图片文件的前提下，仅检查第 3 章实验图双语 `\caption{...}` 第二行英文标题中硬编码的 `Figure 2`～`Figure 7` 字样，将其同步更新为 `Figure 4`～`Figure 9`，确保整篇论文中英文图号完全闭合一致。

3. **撰写精炼自然的中英双语图片标题（Caption）**：
   - 严格匹配 `docs/manuscript_ZeoHGE.tex` 的中英双语图题格式（中文图题在上，`\\` 换行后接 `Figure 3 ...` 英文图题）；
   - 图题写法要求：**先用一句凝练自然的话概括 `ZeoHGE` 两阶段渐进训练与碰撞门控玻尔兹曼池化的整体机制，再自然分开说明 `(a)` 与 `(b)` 的核心过程**；
   - 表达要专业洗练，**严禁写成机械的“上：XXX；下：XXX”或“Top: XXX; Bottom: XXX”**，不要在图题中复述冗长数学推导，突出“平衡态预训练与未优化碰撞构象集构建”及“分层学习率协同微调与碰撞门控玻尔兹曼加权”核心信息即可。

4. **在 2.3 节与 2.4 节既有段落中自然嵌入引用（严禁大改、严禁单独起段）**：
   - 请在 `\subsection{基于空间碰撞惩罚的玻尔兹曼多构象池化}`（`\label{sec:boltzmann}`）和 `\subsection{双联合损失函数与两阶段训练策略}`（`\label{sec:loss}`）中自然嵌入图片引用：
     - 在 `2.4` 节第二段阐述第一阶段平衡态单构象预训练与第二阶段构造多构象扰动/碰撞集合时，自然嵌入对 `图\ref{fig:two_stage_train}(a)` 的引用；
     - 在 `2.3` 节介绍空间碰撞惩罚偏置 $s_k$ 与玻尔兹曼加权池化（或 `2.4` 节第二段后半部分阐述分层学习率协同微调）的既有句子中，自然嵌入对 `图\ref{fig:two_stage_train}(b)` 的引用。
   - **重要写作约束**：引用图片的内容**绝对不要单独另起一段话**，必须用简练自然的短语嵌入原有句子中，且前后引导句式要有自然变化（例如“如图\ref{fig:two_stage_train}(a)所示，……”与“结合图\ref{fig:two_stage_train}(b)所示的分层学习率微调与门控池化机制，……”），上下文逻辑浑然一体，正文中不额外展开解释图面细节。

5. **最小化改动原则**：
   - 保持 `2.3` 与 `2.4` 节所有公式、符号与段落结构稳定，不改动实验章节正文分析与实验插图文件。
````
