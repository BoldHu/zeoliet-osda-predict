# 面向《中国科学：技术科学》的完整技术方案与实验设计规范

> **项目代号**：`ZeoHGE`（模型命名：**HGE-Former**，*Host–Guest Ensemble Periodic Graph Transformer*，中文名称：**主客体解耦多构象周期图变换器**）
> **目标期刊**：《中国科学：技术科学》（*Scientia Sinica Technologica*，中文版）
> **核心定位**：结果导向、物理逻辑自洽、计算筛选闭环完整。在代码底层可借鉴已有周期图处理工具链加速开发，但在模型架构、数学表述与论文叙事上完全围绕**“主客体跨界非键物理场解耦”**与**“多构象统计热力学玻尔兹曼系综聚合”**原创构建，不出现任何“基于某基线模型改进”的表述。

---

## 一、论文拟定题目与学术叙事包装

### 1.1 备选中文题目（契合《中国科学：技术科学》工程与方法并重的风格）
1. **推荐题目 A**：《基于主客体解耦与多构象系综聚合的分子筛有机结构导向剂结合能预测及百万级高通量筛选》
2. **推荐题目 B**：《物理场解耦多构象周期图网络构建及其在分子筛结构导向剂高通量设计中的应用》
3. **推荐题目 C**：《融合跨界交互解耦与统计热力学池化的分子筛-模板剂结合自由能高精度预测与虚拟筛选》

### 1.2 核心科学问题与方法论立意
分子筛水热合成中，有机结构导向剂（OSDA）通过范德华色散与静电诱导作用稳定微孔骨架，其主客体结合能是决定拓扑相选择性的关键热力学判据。现有预测手段面临三重瓶颈：
1. **手工特征外推失效**：传统分子/孔道几何描述符（如 WHIM、孔径包络球）难以刻画受限孔道与柔性客体间的三维空间精细互补，面对新型分子骨架（OOD）泛化误差骤增。
2. **通用晶体图网络物理混同**：现有晶体图神经网络（CGCNN、Matformer 等）将分子筛骨架强共价键（$\mathrm{Si-O}$，键能 $\sim 450\ \mathrm{kJ\cdot mol^{-1}}$）与主客体弱非键相互作用（范德华与弱静电，单原子贡献 $< 5\ \mathrm{kJ\cdot mol^{-1}}$）混同编码，且在读出阶段对全晶胞原子做无差别全局池化。由于晶胞内骨架硅氧原子数往往占总原子数的 $80\% \sim 92\%$，微弱的主客体结合信号极易被静态骨架本征能量噪声淹没；此外，简单距离倒数编码在短程排斥区存在奇异性且空间频率分辨率不足。
3. **单构象静态打分的统计失真**：在高通量虚拟筛选场景下，分子对接程序（如 VOID）仅能生成未经力场弛豫的粗粒度几何构象。同一分子筛-OSDA 体系在不同旋转取向与孔道驻留位点下的单点能量波动可达数十 $\mathrm{kJ\cdot mol^{-1}}$，依赖单一静态构象预测结合能极易受局部空间位阻异常构象干扰。

针对上述问题，本文提出 **HGE-Former（主客体解耦多构象周期图变换器）**，从**微观界面物理场解耦**、**介观统计热力学系综聚合**到**宏观百万级虚拟分子库漏斗筛选**构建完整闭环。

---

## 二、HGE-Former 模型架构与数学定义

模型整体采取**“两级层次化架构”**：底层为单构象物理场编码器 $\mathcal{E}_{\theta}(\mathcal{G}_k)$，负责从周期边界条件下的三维主客体复合物构象提取客体原子级界面能量贡献；顶层为置换不变多构象系综聚合器 $\mathcal{A}_{\phi}(\{\mathcal{G}_k\}_{k=1}^K)$，模拟统计力学正则系综输出体系有效结合自由能。

### 2.1 周期边界条件与最小镜像主客体异质图构建
设分子筛-OSDA 复合物单胞晶格矩阵为 $\mathbf{L} = [\mathbf{a}, \mathbf{b}, \mathbf{c}]^\top \in \mathbb{R}^{3 \times 3}$，晶胞内共含 $N = N_{\mathrm{H}} + N_{\mathrm{G}}$ 个原子，其中主相骨架原子集合 $\mathcal{V}_{\mathrm{H}} = \{i \mid Z_i \in \{\mathrm{Si}, \mathrm{O}\}\}$，客体分子原子集合 $\mathcal{V}_{\mathrm{G}} = \{g \mid Z_g \in \{\mathrm{C}, \mathrm{N}, \mathrm{H}, \mathrm{O}_{\mathrm{guest}}, \dots\}\}$（通过共价连通分量及元素拓扑自动精准划分，避免客体含氧官能团与骨架桥氧混淆）。

对于任意原子对 $(i, j)$，采用最小镜像约定（Minimum Image Convention, MIC）计算周期位移向量与精确欧氏距离，无需构建 $3 \times 3 \times 3$ 超胞，显存开销降低约 27 倍：
$$
\mathbf{s}_{ij} = \mathbf{f}_j - \mathbf{f}_i - \mathrm{round}(\mathbf{f}_j - \mathbf{f}_i), \quad \mathbf{r}_{ij} = \mathbf{s}_{ij}\mathbf{L}, \quad d_{ij} = \|\mathbf{r}_{ij}\|_2
$$
其中 $\mathbf{f}_i = \mathbf{x}_i \mathbf{L}^{-1} \in [0, 1)^3$ 为分数坐标。（注：针对极小晶胞参数 $\|\mathbf{a}\| < 2 r_c$ 的少数拓扑如小单胞分子筛，在图预处理阶段对最近邻整数格矢 $\mathbf{n} \in \{-1, 0, 1\}^3$ 取精确最小距离 $d_{ij} = \min_{\mathbf{n}} \|\mathbf{x}_j - \mathbf{x}_i + \mathbf{n}\mathbf{L}\|_2$，确保物理截断半径 $r_c = 8.0\ \mathrm{\AA}$ 内无周期截断误差）。

### 2.2 创新点一：物理场解耦单构象编码器（Physics-Decoupled Conformer Encoder）

#### （1）主客体角色与局部电性联合原子嵌入
每个原子 $i$ 的初始节点特征 $\mathbf{h}_i^{(0)} \in \mathbb{R}^{D}$（默认 $D=256$）融合原子序数嵌入、主客体相态角色嵌入及局部化学环境特征：
$$
\mathbf{h}_i^{(0)} = \mathbf{W}_{\mathrm{init}} \Big[ \mathbf{e}_{\mathrm{elem}}(Z_i) \mathbin{\Vert} \mathbf{e}_{\mathrm{role}}(r_i) \mathbin{\Vert} \boldsymbol{\psi}_{\mathrm{chem}}(i) \Big]
$$
- **相态角色编码 $r_i \in \{0, 1, 2, 3\}$**：显式区分骨架四面体中心（$\mathrm{Host\text{-}Si}$）、骨架桥氧（$\mathrm{Host\text{-}O}$）、客体带电氮中心（$\mathrm{Guest\text{-}N^+}$）与客体其余碳氢骨架原子（$\mathrm{Guest\text{-}Other}$）。
- **物理化学先验向量 $\boldsymbol{\psi}_{\mathrm{chem}}(i)$**：客体原子引入由 RDKit 快速计算的 Gasteiger 部分电荷 $q_i$、形式电荷、杂化态与芳香性；骨架原子引入局部配位键长均值与孔道局域空腔可达性特征。这一设计直接对应季铵盐阳离子 $\mathrm{R_4N^+}$ 与分子筛骨架负电性桥氧 $\mathrm{O^{\delta-}}$ 之间的静电匹配机制。

#### （2）多项式包络球贝塞尔径向基与色散-排斥物理先验核
摒弃在短程存在数值奇异且缺乏多尺度空间分辨的 $1/d_{ij}$ 标量编码，引入带光滑多项式截断包络 $u(d_{ij}; r_c)$ 的正交球贝塞尔径向基函数（Envelope-Modulated Spherical Bessel RBF），并针对主客体跨界通道叠加有界色散-排斥物理基（模拟 Dreiding 力场中范德华 12-6 势阱形态）：
$$
\phi_m^{\mathrm{Bessel}}(d_{ij}) = u(d_{ij}; r_c) \sqrt{\frac{2}{r_c}} \frac{\sin\left(\frac{m \pi d_{ij}}{r_c}\right)}{d_{ij}}, \quad m = 1, 2, \dots, M_{\mathrm{rbf}}
$$
$$
u(d; r_c) = 1 - \frac{(p+1)(p+2)}{2}\left(\frac{d}{r_c}\right)^p + p(p+2)\left(\frac{d}{r_c}\right)^{p+1} - \frac{p(p+1)}{2}\left(\frac{d}{r_c}\right)^{p+2}, \quad (p=5, \ d < r_c)
$$
对于主客体跨界原子对，额外拼接经软截断保护的无量纲伦敦色散与泡利排斥特征：
$$
\boldsymbol{\phi}^{\mathrm{vdW}}(d_{ij}) = \left[ \tanh\left(\left(\frac{d_0}{d_{ij} + \epsilon}\right)^6\right), \ \tanh\left(\left(\frac{d_0}{d_{ij} + \epsilon}\right)^{12}\right) \right], \quad d_0 = 3.4\ \mathrm{\AA}, \ \epsilon = 0.5\ \mathrm{\AA}
$$
令综合边几何特征为 $\mathbf{e}_{ij} = [\boldsymbol{\phi}^{\mathrm{Bessel}}(d_{ij}) \mathbin{\Vert} \mathbb{I}_{\mathrm{HG}}(i,j)\boldsymbol{\phi}^{\mathrm{vdW}}(d_{ij})] \in \mathbb{R}^{M_{\mathrm{rbf}} + 2}$（取 $M_{\mathrm{rbf}} = 32$）。包络函数保证在 $d_{ij} \to r_c$ 处函数值及一、二阶导数平滑归零，消除晶胞呼吸形变带来的截断噪声。

#### （3）三域交互显式解耦注意力层（Tri-Regime Decoupled Graph Attention）
将晶胞内所有原子对按物理作用本质划分为三类交互域（加上跨界方向不对称共四类有向通道）：
$$
\tau(i, j) = \begin{cases}
\mathrm{HH} \ (\text{骨架共价域}), & i \in \mathcal{V}_{\mathrm{H}}, j \in \mathcal{V}_{\mathrm{H}}, \ d_{ij} < r_c^{\mathrm{HH}} = 5.0\ \mathrm{\AA} \\
\mathrm{GG} \ (\text{客体分子内域}), & i \in \mathcal{V}_{\mathrm{G}}, j \in \mathcal{V}_{\mathrm{G}}, \ d_{ij} < r_c^{\mathrm{GG}} = 5.0\ \mathrm{\AA} \\
\mathrm{HG} \ (\text{主}\leftarrow\text{客跨界域}), & i \in \mathcal{V}_{\mathrm{H}}, j \in \mathcal{V}_{\mathrm{G}}, \ d_{ij} < r_c^{\mathrm{HG}} = 8.0\ \mathrm{\AA} \\
\mathrm{GH} \ (\text{客}\leftarrow\text{主受限域}), & i \in \mathcal{V}_{\mathrm{G}}, j \in \mathcal{V}_{\mathrm{H}}, \ d_{ij} < r_c^{\mathrm{HG}} = 8.0\ \mathrm{\AA}
\end{cases}
$$
在第 $l \in \{1, \dots, L\}$ 层（默认 $L=4$，注意力头数 $H=8$），各交互域拥有**独立的参数化径向偏置投影算子 $\mathcal{B}_{\tau}^{(l)}$ 与边特征门控投影 $\mathcal{G}_{\tau}^{(l)}$**，而非全图共享同一注意力核：
$$
\alpha_{ij}^{(l, h)} = \frac{ u(d_{ij}; r_c^{\tau(i,j)}) \exp\left( \frac{(\mathbf{W}_{Q, \mathrm{role}(i)}^{(l,h)} \mathbf{h}_i^{(l-1)})^\top (\mathbf{W}_{K, \mathrm{role}(j)}^{(l,h)} \mathbf{h}_j^{(l-1)})}{\sqrt{d_h}} + b_{\tau(i,j)}^{(l,h)}(\mathbf{e}_{ij}) \right) }{ \sum_{k \in \mathcal{N}(i)} u(d_{ik}; r_c^{\tau(i,k)}) \exp\left( \dots \right) }
$$
$$
\mathbf{m}_i^{(l)} = \operatorname{Concat}_{h=1}^H \sum_{j \in \mathcal{N}(i)} \alpha_{ij}^{(l,h)} \left( \mathbf{W}_{V, \mathrm{role}(j)}^{(l,h)} \mathbf{h}_j^{(l-1)} \odot \mathbf{g}_{\tau(i,j)}^{(l,h)}(\mathbf{e}_{ij}) \right)
$$
随后经过 Pre-LayerNorm 残差连接与 SwiGLU 前馈网络更新节点隐状态 $\mathbf{h}_i^{(l)}$。短程截断（$5.0\ \mathrm{\AA}$）约束共价域专注于局部键角刚性拓扑，长程截断（$8.0\ \mathrm{\AA}$）允许跨界域完整捕捉分子筛孔壁与笼腔的包覆限域效应，且大幅稀疏化注意力邻接边，降低显存占用。

#### （4）客体原子级跨界能量分解读出层（Interfacial Guest-Centric Readout）
为彻底剥离分子筛纯硅骨架庞大的自能背景，读出层**仅在客体原子子图 $\mathcal{V}_{\mathrm{G}}$ 上提取界面交互表征**。定义客体原子 $g \in \mathcal{V}_{\mathrm{G}}$ 所受孔壁限域上下文向量 $\mathbf{c}_g$ 为最后一层 `GH`（客$\leftarrow$主）跨界通道的聚合特征：
$$
\mathbf{c}_g = \sum_{u \in \mathcal{V}_{\mathrm{H}} \cap \mathcal{N}(g)} \bar{\alpha}_{gu}^{(L)} \left( \mathbf{W}_{\mathrm{ctx}} [\mathbf{h}_u^{(L)} \mathbin{\Vert} \mathbf{e}_{gu}] \right)
$$
单构象 $k$ 中每个客体原子 $g$ 对主客体结合能的局域贡献 $\varepsilon_{k, g}$ 由双层 SiLU 感知机直接回归：
$$
\varepsilon_{k, g} = \operatorname{MLP}_{\mathrm{energy}}\left( [\mathbf{h}_{k, g}^{(L)} \mathbin{\Vert} \mathbf{c}_{k, g}] \right) \in \mathbb{R}
$$
假设单胞内填充了 $n_{\mathrm{OSDA}}$ 个客体分子、包含 $N_{\mathrm{Si}}$ 个骨架硅原子，则构象 $k$ 归一化至单摩尔 OSDA 与单摩尔骨架硅的结合能精确满足热力学广延性转换关系：
$$
E_k^{(\mathrm{OSDA})} = \frac{1}{n_{\mathrm{OSDA}}} \sum_{g \in \mathcal{V}_{\mathrm{G}}^{(k)}} \varepsilon_{k, g} \quad (\text{单位：}\mathrm{kJ \cdot mol^{-1}\ OSDA})
$$
$$
E_k^{(\mathrm{Si})} = \frac{n_{\mathrm{OSDA}}}{N_{\mathrm{Si}}} E_k^{(\mathrm{OSDA})} = \frac{1}{N_{\mathrm{Si}}} \sum_{g \in \mathcal{V}_{\mathrm{G}}^{(k)}} \varepsilon_{k, g} \quad (\text{单位：}\mathrm{kJ \cdot mol^{-1}\ Si})
$$
**可解释性优势**：无需任何事后梯度归因（如 Grad-CAM），$\{\varepsilon_{k, g}\}_{g \in \mathcal{V}_{\mathrm{G}}}$ 本身即构成物理意义明确的**原子级结合能贡献谱**——负值显著区域对应与孔壁稳定契合的锚定基团（如季铵盐支链烷基或桥环），正值区域直接指示与孔口窄窗发生立体位阻碰撞（Steric Clash）的不利取代基，可直接渲染三维分子表面热力图指导化学修饰！

---

### 2.3 创新点二：含位阻置信门控的多构象玻尔兹曼系综聚合（Confidence-Gated Boltzmann Set Aggregation）

设同一对（分子筛骨架 $\mathcal{Z}$，有机分子 $\mathcal{M}$）通过 VOID 对接或多构象采样获得 $K$ 个候选三维复合物构象集合 $\mathcal{S} = \{\mathcal{G}_1, \mathcal{G}_2, \dots, \mathcal{G}_K\}$。由于对接算法基于几何 Voronoi 节点启发式放置，部分构象可能存在非物理短程原子重叠（$d_{\mathrm{HG}}^{\min} < 1.8\ \mathrm{\AA}$），若赋予其异常极低预测值会污染指数加权。

为此，我们在集合层设计**“位阻置信门控 + 可学习逆温度玻尔兹曼加权池化”**：
1. **构象级几何合理性门控 $s_k$**：提取构象 $k$ 的客体池化表征 $\bar{\mathbf{h}}_k = \frac{1}{|\mathcal{V}_{\mathrm{G}}|} \sum_{g \in \mathcal{V}_{\mathrm{G}}} \mathbf{h}_{k,g}^{(L)}$ 与最短主客体原子距离统计量 $\boldsymbol{\xi}_k = [\min_{(u,g)} d_{ug}, \ \operatorname{quantile}_{0.05}(d_{ug})]$，计算构象置信度对数偏置：
   $$
   s_k = -\operatorname{Softplus}\big(\operatorname{MLP}_{\mathrm{clash}}([\bar{\mathbf{h}}_k \mathbin{\Vert} \boldsymbol{\xi}_k])\big) \le 0
   $$
   当构象存在严重非物理原子穿模时，$s_k \ll 0$ 自动压低其系综统计权重；当构象合理时，$s_k \approx 0$。
2. **置换不变玻尔兹曼系综权重与有效结合自由能**：
   引入可学习逆温度标量 $\beta = \beta_{\min} + \operatorname{Softplus}(\tilde{\beta}) > 0$（初始化对应物理特征温度使得 $\beta_0 \approx 0.15\ \mathrm{mol\cdot kJ^{-1}}$，$\beta_{\min} = 0.01$ 防止退化为简单均值），构象 $k$ 的正则系综概率权重 $w_k$ 为：
   $$
   w_k = \frac{\exp(-\beta E_k + s_k)}{\sum_{m=1}^K \exp(-\beta E_m + s_m)}, \quad \sum_{k=1}^K w_k = 1
   $$
   体系的有效结合能输出（及可选自由能熵修正项）定义为：
   $$
   \hat{E}_{\mathrm{eff}}(\mathcal{S}) = \sum_{k=1}^K w_k E_k
   $$
   （同时支持切换自由能变体 $\hat{F}_{\mathrm{eff}}(\mathcal{S}) = -\frac{1}{\beta} \ln \left(\frac{1}{\sum_m e^{s_m}} \sum_{k=1}^K e^{s_k} \exp(-\beta E_k)\right)$ 供消融实验对比）。
3. **关键数学性质**：
   - **严格置换不变性**：对构象输入顺序任意排列 $\pi$，$\hat{E}_{\mathrm{eff}}(\pi(\mathcal{S})) \equiv \hat{E}_{\mathrm{eff}}(\mathcal{S})$。
   - **单/多构象无缝退化兼容**：当 $K=1$ 时，$w_1 \equiv 1$，$\hat{E}_{\mathrm{eff}}(\{\mathcal{G}_1\}) \equiv E_1$。这使模型能够采取极具工程效率的**两阶段训练策略**：
     - **Stage 1（单构象骨干预训练）**：在全部 11.2 万条 OSDB 复合物（及 Zenodo 扩展集）上高效训练物理场解耦骨干 $\mathcal{E}_{\theta}$，无需每个样本重复前向传播 $K$ 次，训练速度提升 $6 \sim 8$ 倍。
     - **Stage 2（多构象系综微调，解决 Dock-to-Relax 域偏移）**：构建多构象集合数据集（包含数据库内多装载度/多取向构象对 + VOID 对代表性分子筛-OSDA 对生成的 $K=8$ 未弛豫粗构象集合 + 刚体微扰构象集 $\Delta \mathbf{t} \sim \mathcal{U}(-0.35, 0.35)\ \mathrm{\AA}, \Delta \boldsymbol{\omega} \sim \mathcal{U}(-12^\circ, 12^\circ)$），以 GULP 力场弛豫后的真实稳定结合能 $E_{\mathrm{GULP}}^*$ 为监督标签，联合微调骨干顶层、置信门控 $\operatorname{MLP}_{\mathrm{clash}}$ 与逆温度 $\beta$。

#### 损失函数设计
结合 Huber 损失（抑制极端高能排斥样本梯度爆炸）与同批次成对排序一致性损失（保障虚拟筛选 Top-$N$ 排序准确度）：
$$
\mathcal{L} = \mathcal{L}_{\mathrm{Huber}}(\hat{E}_{\mathrm{eff}}, E^*) + \lambda_{\mathrm{Si}} \mathcal{L}_{\mathrm{Huber}}\left(\frac{n_{\mathrm{OSDA}}}{N_{\mathrm{Si}}}\hat{E}_{\mathrm{eff}}, E_{\mathrm{Si}}^*\right) + \lambda_{\mathrm{rank}} \mathcal{L}_{\mathrm{Rank}}(\hat{E}_{\mathrm{eff}}, E^*)
$$
默认权重：$\delta_{\mathrm{Huber}} = 5.0\ \mathrm{kJ\cdot mol^{-1}}$，$\lambda_{\mathrm{Si}} = 1.0$，$\lambda_{\mathrm{rank}} = 0.1$。

---

### 2.4 创新点三：230 万虚拟季铵盐分子库三阶漏斗筛选与相竞争验证

选用 **ZeoBind（*Nat. Comput. Sci.* 2025）公开的约 230 万个可合成虚拟季铵盐分子库**，针对两类极具工业价值的典型分子筛体系开展定向筛选案例研究（默认配置为 **CHA 菱沸石** 与 **AEI 梨形笼沸石**，既都是甲醇制烯烃 MTO 与柴油车尾气 $\mathrm{NH_3\text{-}SCR}$ 核心工业催化剂，又互为经典水热合成竞争相，故事性极强）：

1. **第一阶：百万级理化、合成可及性与孔腔几何快速初筛（CPU 多进程，约 10～20 分钟完成 230 万条过滤）**
   - 电荷与化学稳定性过滤：分子总形式电荷 $+1$ 或 $+2$，$8 \le N_{\mathrm{heavy}} \le 24$，可旋转键数 $N_{\mathrm{rot}} \le 6$（排除过柔易坍塌长链烷基季铵盐，增强结构刚性导向力），C/N 摩尔比满足水热溶解度区间 $4 \le \mathrm{C/N} \le 16$。
   - 合成可及性约束：RDKit 计算 `SA Score ≤ 3.8`（确保原料廉价易得，优于复杂多步合成模板剂）。
   - 孔腔三维尺寸互补初筛：为存活分子快速生成单个 ETKDGv3 三维构象，计算惯性主轴包围盒尺度 $(L_1 \ge L_2 \ge L_3)$ 及范德华分子体积 $V_{\mathrm{mol}}$，与目标分子筛 Zeo++ 最大包含球直径 $D_i$（如 CHA 笼 $D_i \approx 7.37\ \mathrm{\AA}$）及孔容匹配，设定体积占据率 $0.45 \le \frac{n \cdot V_{\mathrm{mol}}}{V_{\mathrm{void}}} \le 0.82$，将 230 万库精准压缩至 **1.5 万～3.0 万个高质量候选分子**。

2. **第二阶：VOID 多构象对接与 HGE-Former 系综精排 + 新颖度/选择性双维优选**
   - 调用独立隔离环境中的 `VOID`，将候选分子批量对接至目标分子筛（CHA 与 AEI）孔笼内，每对生成 $K = 8$ 个不同取向的三维对接构象。
   - 利用训练好的 **HGE-Former** 直接对 $K=8$ 个未弛豫构象集合并行推理（单 GPU 每秒可评估数百对集合），同时输出目标相结合自由能 $\hat{E}_{\mathrm{eff}}^{\mathrm{AEI}}$、竞争相结合自由能 $\hat{E}_{\mathrm{eff}}^{\mathrm{CHA}}$ 及**相竞争选择性能 $\Delta \hat{E}_{\mathrm{sel}} = \hat{E}_{\mathrm{eff}}^{\mathrm{AEI}} - \hat{E}_{\mathrm{eff}}^{\mathrm{CHA}}$**。
   - 计算候选分子摩根指纹（ECFP4, radius=2, 2048 bits）与 OSDB 全部 1,194 种已知 OSDA 的最大 Tanimoto 相似度 $S_{\max}$，限定 **$S_{\max} < 0.55$** 保障结构原创性，按帕累托前沿（强结合能 + 强拓扑选择性 + 低 SA Score + 低相似度）筛出 **Top 60 候选分子**（例如 CHA Top 30 + AEI 高选择性 Top 30）。

3. **第三阶：GULPy + GULP 6.2 力场结构弛豫闭环验证**
   - 调用本地上传并编译的 **GULP 6.2**（通过 `GULPy` 自动化驱动，采用与 OSDB 基准一致的 **Dreiding 力场**与电荷平衡方案），对筛出的 Top 60 候选复合物（及其气相孤立 OSDA 与纯硅空骨架）执行结构能量最小化，精确计算真实结合能：
     $$
     E_{\mathrm{bind}}^{\mathrm{GULP}} = \frac{E_{\mathrm{complex}} - E_{\mathrm{zeolite}} - n_{\mathrm{OSDA}} E_{\mathrm{OSDA}}}{n_{\mathrm{OSDA}}}
     $$
   - 对比模型预测值 $\hat{E}_{\mathrm{eff}}$ 与 GULP 实测值 $E_{\mathrm{bind}}^{\mathrm{GULP}}$ 的相关性与误差，统计单体系耗时加速比（GULP 单复合物力场优化约需 $30 \sim 180\ \mathrm{s}$，HGE-Former 仅需 $< 5\ \mathrm{ms}$），并挑选 **Top 5 明星新型季铵盐分子**，利用 HGE-Former 原子级能量分解 $\{\varepsilon_g\}$ 绘制孔笼内主客体空间契合机理图！

---

## 三、完整实验矩阵设计（对标《中国科学：技术科学》审稿标准）

### 实验 1：OSDB 主基准与三大泛化场景对比实验（核心定量表）
- **数据集**：OSDB 标准数据集（112,426 个复合物，涵盖 209 种分子筛骨架、1,194 种 OSDA）。此外引入 Zenodo `15657107` 中 MoLeR 生成的新型 OSDA 复合物子集作为外部独立零样本（Zero-shot OOD）测试集。
- **四种数据划分协议（固定随机种子 `seed=42`，训练/验证/测试 = `80% / 10% / 10%`）**：
  1. `Random Split`：按（分子筛, OSDA）配对级别随机划分（严禁同一配对的不同构象同时出现在训练集与测试集，杜绝数据泄露！）。
  2. `OSDA Scaffold Split (OOD-Guest)`：基于 RDKit Bemis–Murcko 分子骨架聚类划分，测试集 OSDA 母核在训练集中从未出现。
  3. `Zeolite Topology Split (OOD-Host)`：按 IZA 三字母骨架代码分组划分，测试集包含约 20 种未见分子筛拓扑。
  4. `External MoLeR Test`：直接用 OSDB 训练好的模型预测 Zenodo 扩展库中的生成式新分子复合物。
- **7 个代表性对比基线模型**：
  1. `XGBoost-Desc`：手工特征基线（RDKit 2D/3D WHIM 分子形状描述符 + Zeo++ 孔道几何特征 $D_i, D_f, \mathrm{ASA}, \mathrm{AV}$）。
  2. `CGCNN`（*Phys. Rev. Lett.* 2018）：经典晶体图卷积网络。
  3. `SchNet`（*NeurIPS* 2017）：连续径向基滤波图网络。
  4. `DimeNet++`（*ICLRW* 2020）：含键角方向信息的三体球贝塞尔消息传递网络。
  5. `ALIGNN`（*npj Comput. Mater.* 2021）：原子-键角线图对偶晶体网络。
  6. `Matformer`（*NeurIPS* 2022）：周期不变性材料图 Transformer 代表作。
  7. `PotNet`（*ICLR* 2023）：融合物理势函数求和的周期晶体网络（若运行时间紧张，可用轻量级 `Periodic-GT (1/d + GlobalPool)` 作为第 7 个周期图 Transformer 代表基线）。
- **评价指标**：`MAE`、$\mathrm{RMSE}$、决定系数 $R^2$、Spearman 秩相关系数 $\rho$（同时汇报 $\mathrm{kJ\cdot mol^{-1}\ OSDA}$ 与 $\mathrm{kJ\cdot mol^{-1}\ Si}$ 双单位指标）。

### 实验 2：系统消融实验（Ablation Study）
在 `Random Split` 与更具区分度的 `OSDA Scaffold OOD Split` 上设置 6 组严格受控变体：
- **Model A（基础周期 Transformer 基线）**：仅用标量距离倒数 $1/d_{ij}$ + 全图共享注意力 + 全晶胞原子平均池化 + 单构象打分。
- **Model B（+ 包络球贝塞尔 RBF 与 vdW 物理核）**：替换 $1/d_{ij}$ 为平滑截断贝塞尔基与色散-排斥先验。
- **Model C（+ 主客体角色嵌入与三域注意力解耦）**：引入 `HH / GG / HG / GH` 独立注意力偏置与双尺度物理截断（$5.0\ \mathrm{\AA} / 8.0\ \mathrm{\AA}$）。
- **Model D（+ 客体跨界原子能量分解读出，即完整单构象版 HGE-Former-Single）**：将全晶胞池化替换为仅针对客体界面原子的广延性求和读出。
- **Model E（+ 多构象算术平均池化 Mean-Set）**：引入 $K$ 构象集合，简单等权平均 $\frac{1}{K}\sum_k E_k$。
- **Model F（完整版 HGE-Former：+ 置信门控可学习玻尔兹曼池化）**：完整模型。

### 实验 3：多构象集合抗噪性与构象数 $K$ 敏感性分析（验证创新点二）
- 从测试集中抽取 300 对代表性（分子筛, OSDA）体系，使用 `VOID` 重新从零对接生成 $K \in \{1, 2, 4, 8, 12, 16\}$ 个**未经力场弛豫的粗构象**，以 GULP 力场弛豫结合能为真值。
- 对比 5 种构象聚合策略：`Single-Random`（单构象随机抽样，重复 10 次汇报误差棒）、`Min-Pooling`（$\min_k E_k$，测试是否受穿模异常值误导）、`Mean-Pooling`、`DeepSets-Attention`、`Boltzmann-Gate (Ours)`。
- 分析预测误差 MAE 与排序相关性 $\rho$ 随 $K$ 增大的收敛曲线，确定计算开销与精度的最优平衡点（预期 $K=6 \sim 8$ 即达平台期）。

### 实验 4：物理可解释性与主客体空间互补机理分析
- 选取 2～3 个工业经典体系（如 `CHA + TMAda+`、`MFI + TPA+`、`BEA + TEA+`）与 2 个虚拟筛选新发现分子。
- 可视化：① `GH` 跨界注意力权重在分子筛孔口八元环/十元环桥氧上的空间富集分布；② 客体各原子能量贡献 $\varepsilon_g$ 在金刚烷笼状疏水核、季铵正电氮中心及受阻支链甲基上的定量数值分布，与力场范德华/静电分项能量进行物理印证。

### 实验 5：230 万虚拟库漏斗筛选与 GULP 6.2 验证闭环（验证创新点三）
- 统计漏斗各层级分子数量、耗时、化学空间覆盖范围（t-SNE / UMAP 降维图）。
- 展示 Top 60 候选分子的 HGE-Former 预测结合能 vs GULP 6.2 实测结合能对比散点图及 Top 6 新型模板剂的二维分子结构式、SA Score、Tanimoto 相似度、相竞争选择性能与孔道内三维弛豫构象。

---

## 四、直接用于《中国科学：技术科学》的 7 张出版级论文配图规范

所有绘图代码统一封装于 `src/visualization/paper_plots.py`，强制遵循以下中文顶刊排版规范：
- **字体**：中文统一采用 `SimSun`（宋体）或 `Noto Serif CJK SC`，英文与数字统一采用 `Times New Roman`（Colab 自动下载开源字体文件挂载至 `matplotlib.font_manager`，彻底避免中文方块乱码！）。
- **尺寸与分辨率**：单栏图宽 `8.5 cm`（`3.35 inch`），双栏通栏图宽 `17.2 cm`（`6.77 inch`），字号 `8 pt ~ 9 pt`，线宽 `1.0 ~ 1.2 pt`，同时导出矢量格式 `.pdf` / `.svg` 与高分辨率位图 `.tiff` / `.png`（`600 DPI`）。
- **科研配色**：采用 Nature / Science 级低饱和色盲友好色板（深海蓝 `#1F4E78`、珊瑚红 `#D95F02`、青翠绿 `#1B9E77`、紫罗兰 `#7570B3`、暖琥珀 `#E6AB02`）。

| 图号 | 图题（中文论文标准图题） | 子图结构与核心展示内容 |
| :--- | :--- | :--- |
| **图 1** | **HGE-Former 整体架构与百万级虚拟筛选工作流示意图**（双栏通栏） | (a) 周期边界最小镜像异质图与主客体角色划分；(b) 包络贝塞尔物理核与三域（HH/GG/HG）解耦注意力机制；(c) 置信门控玻尔兹曼多构象系综池化；(d) 230 万虚拟库三阶漏斗筛选至 GULP 力场验证闭环。 |
| **图 2** | **OSDB 基准集与分布外（OOD）泛化性能对比图**（双栏 2×2 组合图） | (a) Random 划分预测值 vs 真值二维核密度散点图（含边际分布直方图）；(b) OSDA 分子骨架 OOD 划分各模型 MAE/RMSE 分组柱状图；(c) 未见分子筛拓扑 OOD 划分误差箱线/小提琴图；(d) 外部生成分子集排序 Spearman $\rho$ 雷达/条形对比图。 |
| **图 3** | **关键模块消融实验与特征表征流形分析**（双栏 1×2 组合图） | (a) Model A → Model F 在常规与 OOD 测试集上的阶梯误差下降曲线与相对增益百分比标注；(b) 全晶胞池化 vs 客体跨界读出隐层特征的 UMAP 二维投影（以结合能连续着色，直观展示去骨架噪声后能量流形高度连续平滑）。 |
| **图 4** | **多构象系综聚合抗噪性能与构象采样数 $K$ 敏感性分析**（单栏或双栏 1×3 图） | (a) 同一分子筛-OSDA 对在 VOID 不同对接姿态下的能量离散分布与玻尔兹曼权重 $w_k$ 分配实例；(b) 不同池化算子在未弛豫构象集上的 MAE 随 $K=1\dots16$ 变化曲线（含阴影方差带）；(c) 可学习逆温度 $\beta$ 训练收敛轨迹与置信门控对位阻冲突构象（$d_{\min} < 1.8\ \mathrm{\AA}$）的自动抑制散点图。 |
| **图 5** | **原子级结合能分解与主客体孔道空间互补可解释性分析**（双栏组合图） | (a-b) CHA 笼内 TMAda⁺ 与 MFI 交叉孔道内 TPA⁺ 的客体原子能量贡献 $\varepsilon_g$ 三维球棍着色图及官能团贡献拆解条形图；(c) `GH` 跨界注意力权重投射至分子筛八元环/十元环骨架桥氧的空间热力分布。 |
| **图 6** | **230 万虚拟季铵盐分子库漏斗筛选全景与化学空间映射**（双栏 2×2 图） | (a) 三阶漏斗筛选数量衰减与计算耗时对数对比图；(b) 230 万库 vs 已知 OSDB vs Top 候选分子的分子体积-合成可及性（$V_{\mathrm{mol}}\text{–SA Score}$）二维联合分布；(c) AEI vs CHA 双相竞争结合能帕累托前沿散点图（右上/左下高选择性象限标注）。 |
| **图 7** | **Top 候选新型模板剂的 GULP 6.2 力场验证与优选分子展示**（双栏组合图） | (a) Top 60 候选分子 HGE-Former 预测值与 GULP 6.2 力场弛豫实测结合能一致性回归图；(b) 单体系筛选耗时加速比对比（跨 3～4 个数量级）；(c) 优选出的 6 个高潜新型季铵盐二维化学结构、综合指标卡（$E_{\mathrm{GULP}}, \Delta E_{\mathrm{sel}}, \mathrm{SA}, S_{\max}$）及孔笼内弛豫三维构象。 |

---

## 五、三阶段里程碑量化判据、计算资源与超参数指南

### 5.1 初步验证（Smoke Test）→ 全量实验（Full Run）Go/No-Go 准入判据
在启动耗时数小时的全量训练前，先在每个 Notebook 中设置 `RUN_MODE = "smoke"`（总耗时约 **35～50 分钟**，免费 Colab T4 或 Colab Pro L4 均可运行）。**当且仅当满足以下全部 4 条量化判据时，立即切换 `RUN_MODE = "full"` 进入全量实验**：

1. **图构建与物理边界零异常**：随机抽取 5,000 条 OSDB 样本构建周期异质图，主客体原子分割准确率 `100%`（无孤立错分氧原子），弛豫样本跨界最近邻距离均值位于 $2.2 \sim 3.6\ \mathrm{\AA}$，`NaN/Inf` 比例为 `0%`。
2. **微批量过拟合健全性测试（Overfit Sanity Check）**：固定 64 个复合物样本关闭 Dropout 训练 120 步，训练集 `MAE < 0.50 kJ/(mol OSDA)` 且 $R^2 > 0.995$（证明前向物理核与反向梯度链路完全畅通）。
3. **5,000 样本快速验证集优势显著（15 Epochs，约 8 分钟）**：
   - `HGE-Former (单构象)` 在 500 条验证集上达到 $R^2 > 0.86$，且 `MAE` 相比同批数据训练的 `CGCNN` 基线与 `全原子池化基线` **相对降低 ≥ 15%**。
   - 在 200 对多构象微调子集（$K=5$）上，加入玻尔兹曼池化后验证误差相比单构象随机抽样 **进一步降低 ≥ 10%**，且逆温度参数 $\beta$ 保持在合理正值区间 $[0.03, 0.80]$（未坍缩至 $\beta_{\min}$ 或发散）。
4. **筛选与力场工具链端到端跑通**：独立 `VOID` 环境成功为 `CHA` 骨架对接 3 个测试分子生成各 5 个 `.cif` 构象；编译好的 `GULP 6.2` 经 `GULPy` 调用成功完成 2 个测试构象的 Dreiding 力场结构优化，返回物理合理的负结合能（约 $-80 \sim -220\ \mathrm{kJ\cdot mol^{-1}\ OSDA}$）。

### 5.2 全量实验达到《中国科学：技术科学》动笔写论文的核心指标线
坚持实用主义原则，无需死磕极限刷榜，**全量实验达到下表“达标线（可稳妥投稿）”即可立即锁定权重、导出全部图表并开始撰写中文论文初稿**（若达到“优秀线”则竞争力极强）：

| 核心实验模块 | 核心评价指标 | 达标线（达到即可写论文） | 优秀线（冲击亮点评价） |
| :--- | :--- | :--- | :--- |
| **1. OSDB 主基准（Random Split）** | 测试集 `MAE` / $R^2$ | `MAE ≤ 4.2 kJ/(mol OSDA)`（或 `≤ 0.32 kJ/(mol Si)`），**$R^2 \ge 0.960$**；较最强晶体 GNN/Transformer 基线 MAE 降低 **≥ 18%** | `MAE ≤ 3.0 kJ/(mol OSDA)`（或 `≤ 0.22 kJ/(mol Si)`），**$R^2 \ge 0.980$**；较基线降低 **≥ 28%** |
| **2. 未见分子骨架外推（OSDA Scaffold OOD）** | 测试集 $R^2$ / Spearman $\rho$ | **$R^2 \ge 0.87$**，$\rho \ge 0.90$；较传统描述符 XGBoost 的 MAE 降低 **≥ 40%**，较晶体网络降低 **≥ 20%** | **$R^2 \ge 0.92$**，$\rho \ge 0.94$ |
| **3. 未见分子筛拓扑外推（Zeolite OOD）** | 排序相关性 Spearman $\rho$ | **$\rho \ge 0.84$**，$R^2 \ge 0.78$（能够对新拓扑准确区分优劣模板剂） | **$\rho \ge 0.90$**，$R^2 \ge 0.85$ |
| **4. 消融实验（Model A → Model F）** | 各模块增量贡献 | 四个核心设计（贝塞尔物理核、三域注意力、客体读出、玻尔兹曼池化）在 OOD 集上呈现**严格单调误差递减** | 其中“客体读出”与“三域解耦”各自带来显著误差下降，玻尔兹曼池化在未弛豫构象上优势悬殊 |
| **5. VOID 未弛豫多构象鲁棒性（$K=8$）** | 相对单构象误差降幅 / $\rho$ | 预测方差降低 **≥ 50%**，对 GULP 弛豫真值的 Spearman **$\rho \ge 0.86$** | 误差 MAE 较单构象降低 **≥ 30%**，$\rho \ge 0.91$ |
| **6. 230 万库筛选 + GULP 6.2 验证** | 命中率 / 一致性 / 加速比 | Top 60 中筛出 **≥ 5 个新型分子**（$S_{\max} < 0.55, \mathrm{SA} < 3.8$）GULP 实测结合能媲美或优于工业模板剂；Top 60 预测与 GULP 实测 $\rho \ge 0.78$；**单分子评估加速 $\ge 10^3$ 倍** | 筛出 $\ge 10$ 个高选择性候选分子；Top 60 预测与实测 $\rho \ge 0.86$；加速 $\ge 3 \times 10^3$ 倍 |

### 5.3 Colab 计算资源选型与耗时预算
强烈建议开通 **Colab Pro（约 $10/月，大约消耗 60～90 Compute Units 即可跑完全套论文实验）**，按任务阶段灵活切换硬件以极致节省算力配额：

| 任务笔记本阶段 | 推荐 Colab 实例类型 | 显存 / 内存需求 | Smoke 耗时 | Full 全量耗时 | 备注与防断连机制 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `00_env_and_smoke_test` | **CPU High-RAM** 或 **T4 GPU** | 12 GB RAM | 15 min | 20 min（仅首次） | 编译好的 `VOID` 环境包与 `GULP 6.2` 二进制持久化至云盘，后续秒级加载 |
| `01_data_prep_and_cache` | **CPU High-RAM (32GB+)** | 25 GB RAM | 5 min | 45～75 min | 多进程将 11.2 万 CIF/JSON 转为紧凑 LMDB 图缓存存入云盘，训练时再复制到 `/content/local_cache` 高速本地 SSD 读取 |
| `02_train_hge_backbone` | **NVIDIA L4 (24GB)**（性价比首选）或 **A100 (40GB)** | 14～18 GB VRAM | 8 min | L4 约 **4.0～5.5 h**；A100 约 **2.0～2.8 h** | 开启 `AMP (bfloat16)` + `torch.compile(mode="reduce-overhead")`，每 Epoch 自动存云盘 `last.ckpt` 与 `best.ckpt` |
| `03_train_ensemble_and_ablation` | **NVIDIA L4 (24GB)** | 16 GB VRAM | 10 min | 约 **5.0～7.0 h**（含 Stage 2 与消融变体） | 消融实验统一跑 50 Epochs（Cosine 退火收敛充分），节省一半算力 |
| `04_benchmark_baselines` | **NVIDIA L4 (24GB)** | 12～16 GB VRAM | 10 min | 约 **6.0～8.0 h**（7 个对比基线） | 支持命令行指定单个基线断点续跑，跑完一个立即将预测 CSV 落盘云盘 |
| `05_virtual_screening_2m` | 初筛/VOID/GULP 用 **CPU High-RAM**；精排用 **T4 / L4 GPU** | 25 GB RAM / 12 GB VRAM | 12 min | 初筛 15 min + VOID 对接 2.5 h + 模型推理 10 min + Top 60 GULP 优化 **1.5～2.5 h** | VOID 和 GULP 完全是 CPU 计算密集型，切换至 CPU High-RAM 实例不烧昂贵 GPU 配额！ |
| `06_interpretability_and_figures` | **T4 GPU** 或 **CPU** | 8 GB RAM | 3 min | 15 min | 一键从云盘汇总 JSON/CSV 生成 7 张出版级大图与 LaTeX/Word 三线表 |

### 5.4 核心超参数推荐设置（`configs/hge_default.yaml`）
- **图几何超参数**：共价域截断半径 $r_c^{\mathrm{HH}} = r_c^{\mathrm{GG}} = 5.0\ \mathrm{\AA}$，主客体跨界截断半径 $r_c^{\mathrm{HG}} = 8.0\ \mathrm{\AA}$，每个节点最大跨界邻居数 `max_neighbors_hg = 48`（共价邻居 `max_neighbors_cov = 24`），球贝塞尔基数量 $M_{\mathrm{rbf}} = 32$，包络阶数 $p = 5$。
- **网络主体超参数**：隐藏层维度 `hidden_dim = 256`，解耦注意力层数 `num_layers = 4`，注意力头数 `num_heads = 8`（单头维度 $d_h = 32$），前馈网络膨胀比 `ffn_multiplier = 2.67`（SwiGLU），`dropout = 0.05`，`attention_dropout = 0.05`。
- **Stage 1（单构象骨干训练）**：优化器 `AdamW`（`lr = 5e-4`，`weight_decay = 1e-4`，`betas = (0.9, 0.999)`），学习率调度 `Linear Warmup (5 epochs) + CosineAnnealingLR (min_lr = 1e-6)`，总轮数 `epochs = 90`（早停 `patience = 15`），有效批大小 `effective_batch_size = 128`（L4 单卡 `batch_size = 64` + `grad_accum = 2`），梯度裁剪 `max_grad_norm = 1.0`，混合精度 `bf16`。
- **Stage 2（多构象系综微调）**：集合大小 $K = 8$（训练时动态随机子采样 $K \in [4, 8]$ 增强对不同有效构象数的适应性），骨干学习率 `5e-5`，置信门控与逆温度 $\tilde{\beta}$ 学习率 `5e-4`，逆温度初值 $\beta_0 = 0.15$，微调轮数 `epochs = 25`，集合批大小 `set_batch_size = 16`（即单步包含 $16 \times 8 = 128$ 个复合物图）。

---

## 六、《中国科学：技术科学》中文学术写作规范（去 AI 腔硬性准则）

在代码生成图注、实验报告模板与后续论文撰写时，严格执行以下语言风格约束：
1. **禁用典型 AI 翻译腔与互联网黑话**：严禁出现“赋能”、“抓手”、“鲁棒性拉满”、“深入剖析”、“总而言之我们可以清晰地看到”、“令人瞩目的是”、“无缝集成”、“范式转移”、“不仅……而且……更进一步地”等冗长虚词。
2. **替换为地道中文材料化学与计算力学标准术语**：
   - *Robustness / Out-of-distribution generalization* → **抗噪稳定性 / 跨化学空间外推能力（或未见骨架泛化性能）**
   - *Host-guest decoupling* → **主客体跨界非键作用显式解耦**
   - *Pooling noise* → **纯硅骨架本征能量背景干扰**
   - *Docking pose jitter / clash* → **分子对接取向离散性与局部空间位阻冲突**
   - *Boltzmann set pooling* → **正则系综玻尔兹曼统计加权聚合**
   - *Synthetic accessibility* → **合成可及性评分（SA 评分）**
3. **句式要求**：主谓宾紧凑，定量先行（如直接写“在未见分子骨架测试集上，HGE-Former 的平均绝对误差降至 $3.62\ \mathrm{kJ\cdot mol^{-1}}$，较 Matformer 降低 $24.8\%$”，不加感叹性修饰语）。
