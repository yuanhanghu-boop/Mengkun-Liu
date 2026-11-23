# BOSON 计算建模与读出子项目 — 项目记忆

完整简介见 @PROJECT_BRIEF.md（Henry Hu，2026-11-12）。范围、输入、验收标准以该文件为准；下面是每次开工前必须记住的要点。

当前进度、未决事项和环境备忘见 `HANDOFF.md`（交接快照，开工前先读；每个里程碑结束时更新）。

## 背景

- 课题组：Prof. Mengkun Liu，Stony Brook University 物理与天文系，UNI-Lab。
- 技术：BOSON = s-SNOM + 超导转变边缘测辐射热探测，以纳米分辨率映射超导器件的局部 Tc。
- 主要依据：Jing et al., Phys. Rev. X 15, 031027 (2025)；arXiv:2504.14547（含 SI）。
- 执行人：Henry Hu（物理本科）。每一部分 Henry 都要能逐条解释、可以署名。

## 工作包与顺序

WP1 电–热正向模型（地基）→ WP2 读出前端稳定性与噪声、WP3 THz 可行性 → WP4 反演（确认后才启动）。

里程碑：M1 仓库 + 2D 稳态模型跑通 → M2 温度扫描复现 Fig. 2 趋势 → **闸门**（Henry 与刘老师、Ran Jing 确认）→ M3 → M4 → M5 → M6。

第二阶段（Henry 2026-11-17 批准，设计见 `docs/phase2_plan.md`）：把 WP4 的反演做到能用于真实数据。M7 自校准的反卷积（不靠真值定噪声、热化长度、截止长度）→ M8 真实数据接口 → M9 论文 Fig. 2(a) 的定性检验与阶段总结。真实数据是可选分支，数据到了并且 Henry 说开始才启动。这一阶段不改物理假设、不改合成数据的分布、不重新训练 U-Net；每个里程碑结束前做一轮精简的独立评审（2–4 个代理）。

第三阶段（Henry 2026-11-23 批准，D88、D89，设计见 `docs/phase3_plan.md`）：补上 M9 暴露的三个缺口。M10 沟槽和轮廓外的膜（先过闸门再写二维代码）→ M11 正则化的权重 → M12 两类新缺陷、吸收图、在 Fig. 2(a) 上重看、阶段总结。"轮廓以外有沟槽和不通电的膜"这条物理假设的改动已同意，但默认值都不动：新模型和新权重只能通过显式的参数选，入库的 M1–M9 结果不碰，第三阶段的回归结果另放（`reports/phase3/`）。U-Net 不重新训练。M7 冻结的规则、M8 的报警界限不自行重调。每个里程碑结束前一轮精简评审（2–4 个代理）。

## 工作规则

- 一次只做一个里程碑，结束时停下汇报：可运行代码、图、1 页总结（做了什么、对上了什么、没对上什么、待确认问题）。
- 先停下来问 Henry：改动物理假设；引入重型依赖；启动 WP4；使用外部算力（如 SeaWulf）；需要实验数据而手头没有。
- 数据诚信：不编造数据；数字化数据标图号和 `digitized`；推断参数标 `ASSUMED` 并给扫描范围；不做超出证据的定量结论。
- 第一目标是复现趋势，不追求精确数值；同时量化哪些参数最影响结果。
- 不代表 Henry 联系任何人。
- 不使用 COMSOL；先用 NumPy/SciPy 稀疏求解的 2D 有限体积/有限差分。
- 节约 token（Henry 2026-11-14 要求，整个项目有效）：不重读已在上下文中的文件；不复述简介；不建空占位文件；命令输出只留摘要；只在某一步确实需要时才查论文或联网；汇报只写结论、数字和待确认问题。
- 缺实验室数据时：先做不依赖数据的部分，用参数化模型代替并标 `ASSUMED`，列入"待 Henry 确认"。

## 2026-11-21 的参数决定（Henry，D82）

- Fig. 2 器件的窄桥长 1.30 μm（M2–M8）；桥宽仍按 0.2 μm。
- 整片膜用 Fig. 2(c) 桥区台阶校准的电阻率（方块电阻 1.29 Ω），不再拟合展宽段的比值；M3–M5 的基准也用它，对照算例是 2.0 Ω（文献上限）。
- 薄膜到衬底的传热系数：M2–M5 用 1×10⁵ W/(m²·K)（`params/default.yaml` 的 `paper_film`）；M1 和 M6–M8 仍用 `params/materials.yaml` 的 2×10⁵，M6–M8 的热化长度保持 0.86 μm，M7 冻结的规则和 M8 的报警界限不重调。
- M3 的检验温度 8.39 K（`fig4_device.check_temperature`）；薄膜参数再变时要跟着核对。
- 改动前的版本是提交 `2290549`。

## 约定

- 仓库：`yuanhanghu-boop/Mengkun-Liu`，其根目录即简介第 7 节的 `boson-modeling/`（不再套子目录）。
- 文档和代码注释用简体中文；变量名、函数名用英文。
- 内部计算统一 SI 单位；图中可用 K、μm、nW。
- 依赖：Python ≥ 3.10、numpy、scipy、matplotlib、pyyaml、pytest；WP2 加 ngspice（经子进程调用，没有用 PySpice，D30）、schemdraw；WP4 加 PyTorch。
- 每个物理模块配最小单元测试（能量守恒、网格收敛、与解析解对比）。
- 每个参数在 `docs/assumptions.md` 有来源或标 ASSUMED；关键决策写入 `docs/decisions.md`。
- 论文 PDF 从 arxiv.org 获取（云端环境 `mengkun-liu` 已放行该域名）；论文图片有版权，不入库，只入库数字化脚本和 `data/digitized/` 的 CSV。

## 已核实的文献（2026-11-14）

- K. D. Irwin, G. C. Hilton, "Transition-Edge Sensors", in Cryogenic Particle Detection, ed. C. Enss, Topics in Applied Physics vol. 99 (Springer, 2005), pp. 63–150，DOI 10.1007/10933596_3。
- D. C. Mattis, J. Bardeen, Phys. Rev. 111, 412–417 (1958)，DOI 10.1103/PhysRev.111.412。
- 核实方式：出版社元数据和引用它们的 arXiv 论文；两篇原文都没有打开（云端环境只放行 arxiv.org）。公式另由数值检查独立验证。

## 已核实的数据手册（2026-11-15，M5）

- TI OPA211：SBOS377L（2020-01 修订）。1.1 nV/√Hz、1.7 pA/√Hz（1 kHz，到 100 kHz 平坦；100 Hz 处 1.4 nV/√Hz）；增益带宽积 45 MHz（G = 1）/ 80 MHz（G = 100）；失调 ±30 μV、偏置电流 ±60 nA（典型）；开环增益 130 dB（典型，10 kΩ 负载）。
- TI LMH6629：SNOSB18I（2014-12 修订）。0.69 nV/√Hz（10 kHz 以上平坦）、2.6 pA/√Hz（1 MHz 以上；50 / 100 kHz 读图约 3.1 / 2.9）；增益带宽积 4 GHz（COMP 高，最小稳定增益 10：欠补偿运放，不能直接接成低噪声增益的跨阻放大器）；失调 ±150 μV（典型，全温度范围最大 ±0.8 mV）、温漂 ±0.45 μV/°C、偏置电流 −15 μA（典型）；开环增益 78 dB（典型）。
- 核实方式：从 www.ti.com 下载 PDF，读电气特性表和噪声–频率图。Analog Devices 的数据手册打不开，不引用。

## 已核实的论文原文（2026-11-16，M6）

- 论文正文：Fig. 2(a) 里标出的两个缺陷处近场光电流更弱（"exhibiting lower NFPC responses"）；光电流信号不限于针尖或窄桥的大小，原因是准粒子的扩散长度或热学长度在微米量级。
- 论文 SI 第 8 节：假设热化长度 l_D = 0.5 μm。本项目的 0.86 μm（M6–M8）和 1.27 μm（M2–M5，2026-11-21 起）都是由 ASSUMED 的传热系数算出来的，不是论文的值。
- 核实方式：arXiv:2504.14547 的 PDF，用 pdftotext 提取文本后查到原句；原句记在 `docs/references.md` 末尾。

## 已核实的论文原文和图（2026-11-18，M8）

- 论文 SI 第 4 节：温度校准 T_sample = (T_raw^α + ΔT^α)^(1/α)，α = 1.398，ΔT ≈ 5.224 K；正文："All temperatures in this report are calibrated"。
- 论文 Fig. 2(a)、2(b) 上画的器件轮廓（digitized，两个代理分别读）：窄桥宽 0.195 μm、**长 1.30 μm**，展宽段每侧斜率 0.30（四条斜边里一条是 0.31）。项目原来用的窄桥长 1.2 μm 来自一份过粗的数字化 CSV；Henry 2026-11-21 决定改成 1.30 μm 并重跑 M2–M8（D82）。
- Fig. 2(a) 是七幅图（6.70、7.35、7.79、8.01、8.25、8.33、8.48 K）斜着叠在一起，色标 0–50 nA 两端截断；数字化脚本 `scripts/digitize_fig2a.py`，输出在被忽略的 `data/fig2a/`，图和二维数组都不入库。
- 核实方式：arXiv:2504.14547 的 PDF 文本层和内嵌图片（`pdfimages`）。

## 已核实的论文原文和图（2026-11-21，M9）

- 器件的结构：Fig. 1(c) 图注和 SI 第 3 节都说，窄桥和引线是用刻出来的沟槽从整片 Nb 膜里隔出来的（"trench that separate the active region and inactive region of the Nb film"；"both isolated from the rest of the Nb film"），SI Fig. S2 的 SEM 图上看得到沟槽。**论文的虚线轮廓以外不是裸衬底，是沟槽，再往外是不通电的 Nb 膜。** 本项目 M1–M8 的模型假设轮廓以外没有吸收体，与此不符；改模型属于改物理假设，要 Henry 定。
- 论文没有说 Fig. 2(a) 的各幅图之间是否对齐、平滑或插值过；两个缺陷只说"exhibiting lower NFPC responses"，没有说转变温度低。
- 核实方式：arXiv:2504.14547 的 PDF 文本层（pdftotext）和 SI 第 16 页的内嵌图片（pdfimages）；原句记在 `docs/references.md` 末尾。

## 已核实的文献（2026-11-23，M10）

- arXiv:2101.07071（Baeva 等，2021）：非晶 SiO₂ 的导热率约 0.09–0.1 W/(m·K)（5–10 K）；硅在 10 K 约 10⁴ W/(m·K)；金属与 SiO₂ 之间的 Kapitza 系数 Σ_K = 230–300 W/(K⁴·m²)，热导 G = 4Σ_K·T³。这些是那篇文章转引或估算的，它引的原始文献没有打开；Kapitza 的数是 NbN、Ni、In₂O₃ 的，不是 Nb 的。
- 论文（arXiv:2504.14547）：衬底是 Si/SiO₂，沟槽用电子束光刻加 SF₆ 反应离子刻蚀；**没有给氧化层的厚度、沟槽的宽度和过刻的深度**，M10 里这些全是 ASSUMED。
- 核实方式：arXiv 的 PDF 文本层（pdftotext）；原句记在 `docs/references.md` 末尾。
