# BOSON 超导器件纳米诊断：计算建模与读出子项目简介

2026-11-12 · Henry Hu

## 0. 给 Claude Code 的使用说明

本文件定义项目范围、输入和验收标准。请从 WP1 / M1 开始，按第 6 节的里程碑一次只做一个，每个里程碑结束时停下汇报。

- **每个里程碑结束时提交**：可运行的代码、图，以及 1 页总结（做了什么、与论文对上了什么、没对上什么、待确认的问题）。
- **以下情况先停下来问 Henry**：改动物理假设；引入重型依赖；启动 WP4；使用外部算力（如 SeaWulf）；任何需要实验数据而手头没有的步骤。
- **数据诚信**：不得编造数据。从论文图中数字化的数据必须标注图号和 `digitized`；推断出的参数标注 `ASSUMED` 并给出扫描范围。
- **第一目标是复现趋势**，不要求精确复现论文数值；同时量化哪些参数最影响结果。

## 1. 项目背景

BOSON 把超导纳米桥变成片上探测器，能以纳米分辨率映射超导器件的局部转变温度。但论文只给了一阶物理模型，留下了建模、读出噪声、分辨率和频段扩展四个可以做的空白。

### 1.1 课题组与技术

- **课题组**：Prof. Mengkun Liu，Stony Brook University 物理与天文系，Ultrafast & Near-field Infrared Laboratory (UNI-Lab)。
- **技术**：bolometric superconducting optical nanoscopy (BOSON)，把散射式扫描近场光学显微镜 (scattering-type scanning near-field optical microscopy, s-SNOM) 与超导转变边缘的测辐射热探测结合。
- **信号链**：针尖增强光场 → 超导纳米桥局部受热 → 电流偏置下电阻变化 → 电极读出光电流 → 在针尖振动频率的谐波处解调 → 逐点扫描成图。
- **主要参考**：Jing et al., Phys. Rev. X 15, 031027 (2025)；预印本 [arXiv:2504.14547](https://arxiv.org/abs/2504.14547)（含补充材料 SI）。

### 1.2 应用动机

课题组计划用 BOSON 诊断 Nb/Ta 超导量子比特器件：局部转变温度不均匀、耗散热点、表面缺陷和准粒子损耗（来源：Liu 与 Xu Du 的 2025 春季种子基金摘要）。

### 1.3 论文留下的空白

| 空白 | 论文现状（arXiv:2504.14547） | 对应工作包 |
| --- | --- | --- |
| 缺少定量电–热模型 | 一阶近似：信号 ∝ 局部电流 × dR/dT，温升 ∝ 针尖场强平方；SI 第 8 节直接假设热化长度 0.5 μm | WP1 |
| 符号翻转未解释 | 转变边缘附近出现额外的符号翻转，论文推测与 R(T) 的强非线性有关 | WP1 |
| 低温端读出噪声 | 8.09 K 以下噪声变大，归因于电流偏置下的热失控；论文建议改用电压偏置并改进低噪声电子学 | WP2 |
| 频段扩展 | 论文把更宽频段列为未来方向；实验用的正是 Akiyama 针尖 | WP3 |
| 分辨率受热扩散限制 | 信号铺展到微米尺度；Tc 地图靠逐点找"信号最大时的温度" | WP4 |

### 1.4 执行人

- **Henry Hu**（Stony Brook 物理本科）：在同组做 Akiyama 探针的 THz 电磁仿真和神经网络；熟悉 Python、机器学习和科学计算；正在修电路课；没有低温或洁净室经验。
- **成果要求**：每一部分 Henry 都要能逐条解释、可以署名，用于组会、论文贡献和研究生申请。

## 2. 项目目的

用四个可以独立交付的子项目，把 BOSON 从"定性演示"推进到"可预测、可设计、可反演"。

- **O1（WP1）**：建立能复现 BOSON 实验趋势的定量电–热正向模型，并给出器件几何的优化建议。
- **O2（WP2）**：从电–热稳定性和噪声两方面设计电压偏置读出前端，给出可以上台架的方案（仿真部分）。
- **O3（WP3）**：判断 BOSON 扩展到 THz 是否可行，给出能做 / 不能做的结论和参数窗口。
- **O4（WP4）**：建立从模糊的光电流图反演局部 Tc 并标注缺陷的分析管线。
- **总原则**：结果可复现；每个参数有出处或标明是假设；关键设计决策写进文档，方便 Henry 解释和答辩。

## 3. 项目内容（工作包）

WP1 是地基：WP2 用它判断何时失稳，WP3 用它把吸收功率换算成信号，WP4 用它生成训练数据。顺序是先 WP1，再 WP2 和 WP3，最后 WP4。

### WP1 电–热正向模型（阶段 1，最高优先级）

**目标**：输入器件几何、R(T)、偏置和光照条件，输出逐点光电流图（1 次和 2 次谐波）。

**物理组成**

1. **电学**：薄膜内电流连续方程，电阻率 ρ(T) 取自实测 R(T) 曲线。允许输入空间变化的局部转变温度图 Tc(x, y)，例如桥区更低、缺陷点异常。超导态电阻为零会导致数值奇异，需要设电阻率下限并做敏感性检查。
2. **热学**：薄膜内热传导 + 焦耳热 + 针尖局部热源 + 向衬底散热（有效热边界电导）。针尖热源取半径约 20 nm 的分布，幅度 ∝ 针尖场强平方。
3. **耦合**：电–热迭代到自洽稳态。先验证准静态假设，即热响应时间远小于针尖振动周期（约 20 μs）。
4. **调制与解调**：针尖高度随时间正弦变化，近场耦合随高度快速衰减（衰减形式标 ASSUMED 并扫描）。对每个像素做 FFT，取 1 次和 2 次谐波。
5. **读出**：按论文电路（电流源串 2 kΩ 电阻）把电阻变化换算成测得的电压或电流变化。

**关键子任务**：从材料参数算出薄膜的横向热扩散长度（由薄膜热导与衬底热边界电导之比决定），与 SI 假设的 0.5 μm 对比。

**验证目标**（先趋势，后半定量）

- Fig. 2 温度序列：6.70–7.79 K 时信号集中在桥区；约 8.25 K 铺满整片；8.48 K 消失（均为校准后温度）。
- 桥区转变温度低于体区（体区 Tc = 8.5 K）。
- 零偏置时无信号；信号极性随偏置反转；转变边缘附近出现额外的符号翻转。
- 信号空间铺展达到微米尺度。

**几何优化（M3）**：扫描桥宽 250 → 50 nm、膜厚 50 → 20 nm、偏置点和温度，输出响应度与有效分辨率随参数的变化图。

**方法建议**：先做 2D 薄膜的有限体积或有限差分模型（基于几何掩模，用 NumPy/SciPy 稀疏求解），需要时再升级到 FEniCSx 或 scikit-fem。云端没有 COMSOL 许可证，不使用 COMSOL。

**产出与验收**：模型代码、参数文件、复现图、敏感性分析和 `reports/wp1_report.md`。一条命令能端到端运行；能量守恒与网格收敛测试通过；每个参数在 `docs/assumptions.md` 中有来源或标 ASSUMED。

### WP2 读出前端：稳定性与噪声（仿真部分）

**目标**：解释电流偏置为什么在低温端失控，设计电压偏置前端，给出噪声预算和台架测试方案。

1. **集总电–热模型**：单热节点 C·dT/dt = P_焦耳 + P_光 − G·(T − T_bath)。电流偏置时 P_焦耳 = I²R，电压偏置时 P_焦耳 = V²/R，R(T, I) 关系取自 WP1。
2. **稳定性**：按转变边缘传感器 (transition-edge sensor, TES) 的电–热反馈理论，回路增益 L = P·α/(G·T)，其中 α = (T/R)·dR/dT。电流偏置下有效时间常数为 τ/(1 − L)，L > 1 即失稳；电压偏置下为 τ/(1 + L)。公式以 Irwin & Hilton (2005) 为准核对。输出"偏置方式 × 温度 × 偏置大小"的稳定区图，并与论文 8.09 K 以下噪声变大的观察对照。
3. **电路仿真**：用 ngspice（经 PySpice 或子进程调用）搭两种前端：现有的电流源串 2 kΩ，以及电压偏置（分流电阻远小于器件电阻）加跨阻放大器 (transimpedance amplifier, TIA) 读电流。器件用随温度和电流变化的行为模型。
4. **噪声预算**：在 50 kHz 和 100 kHz（Ω 与 2Ω）处列出 Johnson 噪声、放大器电压与电流噪声等各项，结合 WP1 的信号估计信噪比。运放型号可以自选，但要注明数据手册参数来源。
5. **台架方案**：为 Henry 写一份测试计划，用正温度系数热敏电阻 (positive temperature coefficient thermistor, PTC) 在室温模拟"转变边缘"，验证电流偏置失控、电压偏置自稳定；并提供测量数据的分析脚本。

**产出**：稳定区图、可运行的 netlist、噪声预算表、原理图（用 schemdraw 出图即可）、`reports/wp2_noise_budget.md` 和台架测试计划。焊接、搭台架和低温上机由 Henry 负责，不在 Claude Code 范围内。

### WP3 THz 版 BOSON 可行性评估

**目标**：回答"BOSON 用 THz 光行不行，需要什么针尖和光源"。

- **输入**：Henry 的 Akiyama 探针 THz 仿真结果，CSV 列为 `frequency_THz, tip_type, field_enhancement, absorbed_power_per_incident_W`。数据未到位时用参数化占位，并标注 ASSUMED。
- **方法**：把针尖送入超导桥的吸收功率代入 WP1，得到预测信号；与 WP2 的噪声底比较，给出 0.5–3 THz 的信噪比曲线；比较 Akiyama 针尖与更长的谐振型针尖。光源功率作为扫描变量。
- **物理注意**：超导态在能隙附近吸收会变化。Nb 的 2Δ 约对应 0.7 THz 量级，按 Mattis–Bardeen 理论处理，并以文献核对数值。
- **产出**：`reports/wp3_feasibility_memo.md`（1–2 页：结论、参数窗口、假设清单）和信噪比图。依赖 WP1 与 WP2 的噪声底。

### WP4 反演：去模糊、Tc 地图与缺陷识别（阶段 3，确认后启动）

**目标**：从被热扩散抹开的光电流图中恢复局部 Tc 分布，并标出缺陷。

1. **合成数据**：用 WP1 批量生成随机 Tc(x, y)、缺陷和噪声，以及对应的多温度光电流图。
2. **三条基线**：论文做法（逐点找信号峰值对应的温度）；基于模型点扩散函数的反卷积（Wiener 或 Richardson–Lucy）；在合成数据上训练的 U-Net。
3. **指标**：Tc 均方根误差、缺陷检出的精确率与召回率、有效分辨率。
4. **验证**：先在论文图的数字化数据上做定性检验；真实原始数据到位后再做定量验证。

**产出**：可复现的训练与评估脚本、指标表、消融实验和 `reports/wp4_inversion.md`，并在报告中写明真实数据验证尚未完成。

## 4. 关键实验参数

以下参数均出自 BOSON 论文正文或补充材料，用作建模初值。原始数据可向通讯作者合理申请，由 Henry 负责申请。

| 参数 | 数值 | 出处 |
| --- | --- | --- |
| Nb 膜厚 | 50 nm（另有 20 nm 样品，Tc = 6.7 K） | 正文 Fig. 1；SI 4 |
| 衬底与工艺 | Si/SiO₂；直流磁控溅射；电子束光刻 + 反应离子刻蚀 | SI 3 |
| 纳米桥宽度 | 200 nm（Fig. 1c、Fig. 2）；250 nm（hBN 器件，Fig. 3） | 正文 |
| 宽桥表征器件 | 宽 8.5 μm | Fig. 1b |
| 体区 Tc | 8.5 K（50 nm Nb） | 正文；SI 4 |
| Nb 相干长度 | 50–100 nm | 正文 |
| 偏置电流 | 约 10 μA | Fig. 1b；Fig. 2 |
| 光源与功率 | 880 cm⁻¹：10–50 μW；1555 cm⁻¹：100 μW；1491.9 cm⁻¹（量子级联激光器）：约 50 nW–200 μW | Fig. 1–4 |
| 针尖 | 镀金 Akiyama 针尖，半径约 20 nm | SI 1 |
| 敲击频率与解调 | Ω ≈ 50 kHz；光电流取 Ω 或 2Ω，s-SNOM 信号取 3Ω | SI 1 |
| 显微镜 | 自建，样品温度可到约 5 K，磁场可到 7 T | SI 1 |
| 读出电路 | Keithley 2400 电流源串 2 kΩ 电阻；直流滤波后放大，Zurich 锁相解调；远场光电流用 300–1000 Hz 斩波 | SI 1 |
| 温度校准 | T_sample = (T_raw^α + ΔT^α)^(1/α)，α = 1.398，ΔT ≈ 5.224 K | SI 4 |
| Fig. 2 温度序列 | 6.70、7.79、8.01、8.25、8.33、8.48 K（已校准） | Fig. 2 |
| SI 简化模型 | a_tip = 20 nm；热化长度 l_D = 0.5 μm（假设）；δI = ∫ j_bias(r)·δR(T(r)) d²r | SI 8 |
| 热失控噪声 | 8.09 K 以下出现 | 正文 Fig. 4 讨论 |
| 最大光电流趋势 | PC_max ≈ I_c(T)·R_N | 正文 Fig. 4 讨论 |

来源：[arXiv:2504.14547](https://arxiv.org/pdf/2504.14547)（正文与补充材料）。

## 5. 范围与分工

Claude Code 负责代码、仿真、分析和报告草稿；凡是涉及实验室、数据申请和最终物理判断的事，都由 Henry 负责。

| 事项 | 负责方 |
| --- | --- |
| 代码、仿真、数据分析、图表、报告草稿 | Claude Code |
| 物理假设与参数的最终把关 | Henry（必要时与刘老师、Ran Jing 确认） |
| 与课题组确认课题范围，申请原始数据（R(T) 曲线、扫描图） | Henry |
| 提供 THz 针尖仿真结果（WP3 输入） | Henry |
| 台架原型搭建与测量（WP2 硬件部分） | Henry |
| 器件制备、低温实验 | 课题组（不在本项目范围） |

**禁止事项**

- 不代表 Henry 联系任何人；未经许可不使用 SeaWulf 等外部算力。
- 不编造数据；不把数字化数据当作原始数据；不做超出证据支持的定量结论。

## 6. 里程碑与阶段闸门

先做 M1–M2，通过闸门后再继续；WP1–WP3 的仿真部分预计约 10 周完成。

1. **M1（第 1–2 周）**：搭好仓库；WP1 的 2D 稳态模型在简化几何（200 nm 桥 + 两侧电极区）上跑通；能量守恒与网格收敛测试通过；输出一个温度点的模拟光电流图。
2. **M2（第 3–4 周）**：WP1 温度扫描，复现 Fig. 2 的定性趋势；参数敏感性分析；算出的热扩散长度与 0.5 μm 假设对比。
3. **闸门（M2 之后）**：Henry 带着 M2 结果与刘老师、Ran Jing 确认课题归属和方向，通过后再继续。
4. **M3（第 5–6 周）**：谐波解调仿真；转变边缘附近的符号翻转；几何扫参与设计建议。
5. **M4（第 6–7 周）**：WP3 可行性备忘录（需要 Henry 的 THz 针尖数据）；WP2 集总电–热稳定性分析。
6. **M5（第 8–10 周）**：WP2 的 netlist、噪声预算、原理图和台架测试计划。
7. **M6（确认后启动）**：WP4 的合成数据、三条基线和评估指标。

## 7. 仓库结构与协作约定

四个工作包放在同一个仓库里，统一单位、中文注释，并维护"假设"和"决策"两份文档。

```text
boson-modeling/
├── README.md              # 项目说明与运行方式（中文）
├── docs/
│   ├── assumptions.md     # 每个参数：数值、单位、来源或 ASSUMED、扫描范围
│   ├── decisions.md       # 关键设计决策与理由
│   └── physics_notes.md   # 物理模型推导说明
├── params/                # default.yaml、materials.yaml（含来源）
├── data/digitized/        # 从论文图数字化的数据（含图号与出处）
├── src/boson/
│   ├── geometry.py
│   ├── electrical.py
│   ├── thermal.py
│   ├── coupling.py
│   ├── demod.py
│   ├── readout/           # WP2
│   ├── thz/               # WP3
│   └── inverse/           # WP4
├── scripts/               # 每个里程碑一个入口脚本
├── tests/
├── figures/
└── reports/               # wp1_report.md、wp2_noise_budget.md、wp3_feasibility_memo.md、wp4_inversion.md
```

- **语言**：文档和代码注释用简体中文；变量名、函数名用英文。
- **单位**：内部计算统一用 SI 单位；图中可以用 K、μm、nW。
- **依赖**：Python ≥ 3.10、numpy、scipy、matplotlib、pyyaml、pytest；WP2 加 ngspice、PySpice、schemdraw；WP4 加 PyTorch。新增其他重型依赖前先问。
- **测试**：每个物理模块配最小单元测试，包括能量守恒、网格收敛和与解析解对比。
- **汇报**：每个里程碑结束时更新 README 和对应报告，并列出"待 Henry 确认的问题"。

## 8. 参考文献

- R. Jing, B. Zhou, …, D. N. Basov, X. Du, M. Liu, "[Bolometric Superconducting Optical Nanoscopy (BOSON)](https://arxiv.org/abs/2504.14547)", Phys. Rev. X 15, 031027 (2025)；arXiv:2504.14547。本项目的主要依据。
- M. Liu, X. Du, "[Quantum Sensing with BOlometric Superconducting Optical Nanoscopy (BOSON)](https://www.stallercenter.com/commcms/proposal-development/_pdf/11-Spring-2025-Seed/Spring%202025%20Seed%20Mengkun%20Liu_715.pdf)"，Stony Brook 2025 春季种子基金摘要。应用动机来源。
- J. R. Clem, K. K. Berggren, "Geometry-dependent critical currents in superconducting nanocircuits", Phys. Rev. B 84, 174510 (2011)。被 BOSON 论文引用，用于纳米桥临界电流。
- A. Shurakov, Y. Lobanov, G. Goltsman, "Superconducting hot-electron bolometer: from the discovery of hot-electron phenomena to practical applications", Supercond. Sci. Technol. 29, 023001 (2015)。被 BOSON 论文引用，用于测辐射热机理。
- A. S. McLeod et al., "Model for quantitative tip-enhanced spectroscopy and the extraction of nanoscale-resolved optical constants", Phys. Rev. B 90, 085136 (2014)。被 BOSON 论文引用，用于针尖近场耦合模型。
- K. D. Irwin, G. C. Hilton, "Transition-Edge Sensors", in Cryogenic Particle Detection, Topics in Applied Physics 99 (Springer, 2005)。用于 WP2 的电–热反馈公式。
- D. C. Mattis, J. Bardeen, "Theory of the Anomalous Skin Effect in Normal and Superconducting Metals", Phys. Rev. 111, 412 (1958)。用于 WP3 的超导吸收。

最后两条没有在本次检索中打开核对，使用前请核实卷号和页码。
