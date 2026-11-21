# 第二阶段设计：把反演做到能用于真实数据（M7–M9）

2026-11-17 · Henry 批准。简介（`PROJECT_BRIEF.md`）的里程碑到 M6 为止；这份文件是第二阶段的范围、里程碑和验收标准，以它为准。

## Context

简介里的里程碑 M1–M6 已做完。M6（WP4）在合成数据上比较了三种反演方法，结论是：按器件轮廓做的反卷积在窄桥内部最准，而且对任何器件轮廓都能用，是唯一有希望直接用到真实数据上的路线。但它现在还不能用于真实数据（`reports/wp4_inversion.md`）：

1. 截止长度 l_c 是用合成数据的真值、在已知信噪比下选的；真实数据上没有真值。
2. 对逐行的扫描漂移敏感（偏移加倍，窄桥内部误差从 11–14 mK 升到 24–34 mK）。
3. 怕把热化长度 L_th 估大；L_th 是 ASSUMED 的（0.86 μm，论文 SI 假设 0.5 μm）。
4. 找峰要求温度等间隔；真实的温度序列不等间隔。
5. 没有读入真实扫描图的接口：没有配准、没有从实测轮廓建掩模、没有从数据估计噪声。
6. 与论文的对照只有两项文字层面的定性比较，Fig. 2(a) 没有数字化。

Henry 的决定（2026-11-17）：主线是"把反演做到能用于真实数据"；真实数据的前景不确定，做成可选分支；规模 2–3 个里程碑；每个里程碑结束前做一轮精简的独立评审。

预期结果：一条不依赖真值的反卷积管线（噪声、L_th、l_c 都从数据里定）；一个读真实多温度扫描图的入口脚本（数据没到时用"仿真的真实数据"演练）；对论文 Fig. 2(a) 的一次定性检验。

## 范围

- **不改物理假设**：不往合成模型里加临界电流效应，不改方块电阻和传热系数的基线，不改已有合成数据的分布，不重新训练 U-Net（它只作为 M6 的参照出现）。
- 不加重型依赖（只用 numpy、scipy、matplotlib、pyyaml、pillow）；M7 不需要 PyTorch。只用本机 CPU。
- 论文图片不入库。Fig. 2(a) 数字化出来的二维图比曲线更接近图的复制品，**默认也不入库**（放在被忽略的 `data/` 子目录里），只入库脚本和由它导出的结果；Henry 要入库的话再改。
- 每个里程碑结束时停下汇报，等 Henry 说开始下一个。

## 设计依据（规划时的初步试算）

规划代理在验证集的 10–16 个样本上做过内存里的试算，没有留脚本，**数字只用来定方向，M7 里要按冻结的规程重做**：

- 一次稀疏分解 0.4 s，20 幅图的反卷积 0.03 s：计算量不是约束。
- **按"预测误差"选 l_c 的规则瞄错了目标**（偏差原理、UPRE、GCV、留行交叉验证）：预测风险的最优点比 Tc 误差的最优点短一档，正好落在误差陡升的一侧（信噪比 30：65 对 85 nm，误差 44 对 24 mK）。这些规则只做成一张"为什么不行"的表。
- **对逐行偏移做白化**（把行偏移当随机效应的广义最小二乘）能消掉逐行噪声的代价（偏移加倍、信噪比 30：窄桥内部 31 → 11 mK）。
- **稳定性规则**跟得上真值选出的最优点：按估计的噪声水平再加一份噪声，看 Tc 图变了多少；这条曲线在最优点处有一个明显的拐点。备选是参数自助法。
- **L_th 可以从信号在桥外的尾巴估出来**（只有窄桥在转变的那些温度上，拟合只在桥里的源），中位数偏差几个百分点，但有偏大的离群值；所以工作值取估计区间的下端（估小只差 1–9 mK，估大差 30–50 mK）。

## M7 自校准的反卷积（只用合成数据）

**改动** `src/boson/inverse/baselines.py`
- `ThermalDeconvolver.deconvolve(stack, cutoff, row_fraction=0.0, fast_axis=1, weights=None)`：行偏移的白化用 Woodbury 修正接在现有的 LU 上（多 56 次回代）；`weights` 是逐像素权重，一个机制同时管标注遮挡、坏行、扫描窗口外的填充。默认参数下结果与 M6 逐位相同。
- `peak_temperature`：不等间隔温度（ln S 上的三点 Lagrange 插值），等间隔时与现在的结果相同。

**新增** `src/boson/inverse/selfcal.py`
- `estimate_noise(stack, mask, fast_axis, …)`：从数据估白噪声 σ 和行偏移的比例（针尖够不着的衬底像素、没有信号的温度、有往返扫描时用两者之差）。
- `draw_noise(…)`、`stability_curve(…)`、`choose_cutoff(dec, stack, temps, noise, cutoffs, rule="stability", tol=None)`、`bootstrap_risk(…)`、`predictive_rules(…)`（后者只为负结果的表）。
- `estimate_healing_length(geom, stack, temps, tip_radius, noise, lengths, source_mask, fit_mask)`：返回估计值、区间上下端、是否可辨识。

**新增** `scripts/run_m7.py`（阶段 `noise|cutoff|healing|eval|tables|all`，`--quick`）。复用 `scripts/run_m6.py` 的 `Bench`、`Tally`（含配对自助法）、`noisy`、`generate` 和 `data/wp4/` 里已有的数据（`val`、`test`、`paired_*`、`val_healing_*`）；按 `tests/test_inverse.py` 的方式导入 `run_m6`。输出 `reports/m7_results.json`、`figures/m7_*.png`。

**评估规程（防止自己骗自己）**
1. 规则和容差只在 `val`、`val_healing_*` 上定；定下来写进决策记录，之后才跑 `test` 和 `paired_*`，只跑一次。
2. 规则自己估噪声，不用仿真里已知的信噪比；另加一组"盲"测试：每个样本的信噪比和行偏移比例随机。
3. 报告相对真值最优点的差（配对自助法），以及"灾难率"（单个样本的误差超过最优点 1.5 倍的比例）。
4. 噪声压力测试（只用于评估，标 ASSUMED）：行偏移随机游走、快轴方向相关、逐行增益起伏。

**验收标准（跑测试集之前定死，没达到的写进"没对上"，不回头调参）**
- 白化：偏移加倍时窄桥内部误差与无偏移时相差 ≤ 2 mK；无偏移时损失 ≤ 1 mK。
- l_c 规则：相对真值最优点的差，评估窗口 ≤ 3 mK、窄桥内部 ≤ 2 mK；灾难率 ≤ 5%；各项模型失配下相对该情形自己的最优点 ≤ 5 mK。
- 噪声估计：σ 在 10% 以内，行偏移比例 ±0.15 以内。
- L_th：中位数在 15% 以内；用区间下端时，`paired_healing_0.5um` 上展宽段的误差由 55–72 mK 降到参照值 36.9 mK 以下。

**测试**（`tests/test_selfcal.py`）：Woodbury 解等于稠密的广义最小二乘解；纯行偏移被滤掉；零权重像素被污染不影响结果；噪声估计能还原 σ 和比例；不等间隔找峰在对数高斯上精确、等间隔时与旧函数相同；稳定性规则在纯噪声上选最长的、噪声趋零时选最短的；L_th 在只含桥内源的 `blur` 数据上能还原，源遍布时判为不可辨识。

**运行时间**：4 核约 45–60 分钟（数据已有时）；新容器里要先重新生成数据（约 50 分钟）。`--quick` 约 2 分钟。

**文档**：`reports/wp4_selfcal.md`；`docs/physics_notes.md` 新增两节；`docs/assumptions.md` 第 7 节；决策 D67–D72（白化与权重、噪声估计、选择规程与冻结的容差、预测风险类规则的否定结果、L_th 估计与取下端的策略、不等间隔找峰）；README、HANDOFF。

**评审**（3 个代理）：统计与信息泄漏；线性代数；报告数字。

## M8 真实数据接口

**新增** `src/boson/inverse/measured.py`（不叫 scan，避免与已有的 `boson/scan.py` 混淆）
- `load_scan(folder)`：读"文件夹 + `setup.yaml` + 每个温度一个二维数组"的中间格式，支持 `.npy`、文本矩阵、`.gsf`、`.mat`；不写厂商格式的解析器。缺元数据时报清楚的错。
- `calibrate_temperature(t_raw, alpha=1.398, dT=5.224)`（简介第 4 节的公式）。
- `register(ref, img)`：相位相关配准（numpy 实现，优先用形貌通道）。
- `film_mask(shape, pixel, design=…, outline=…, centre, angle)` 和 `scan_geometry(mask, pixel, pad)`：**掩模建在数据的网格上**，不把数据重采样到模型网格（会让噪声相关），只做整数合并。
- `analyze(scan, healing=None, cutoff=None, mode="auto")`：温度间隔不超过约 4 个转变宽度时出 Tc 图；否则退到"逐幅反卷积"，给每幅图的单元灵敏度图和每个像素的转变温度区间。诊断量以线性残差及其按行、按距离的相关结构为主。
- `demo_scan(…)`：把合成样本做成"仿真的真实数据"（漂移、合并像素、不等间隔温度、缺行），标 SYNTHETIC。

**新增** `scripts/analyze_scan.py`（给文件夹，或 `--demo [--keep 目录]`；照 `scripts/analyze_bench.py` 的做法，结果 JSON 和图写在数据文件夹里）；`scripts/digitize_fig2a.py`（四角单应变换、颜色反演成 nA、遮掉轮廓线和文字箭头；输出成 M8 的文件夹格式，标 `digitized`；复用 `scripts/digitize_paper_figures.py` 的做法）；`reports/wp4_data_delivery.md`（给 Henry 的数据交付说明：每幅图的温度及是否已校准、偏置电流和符号、单位或前放增益、扫描尺寸和像素数、快轴方向、谐波、时间常数、采集顺序；最好有往返扫描、形貌通道、一幅无信号的图；快轴方向只要求记下来，不给建议：M7 评审后补做的对照显示，合成数据上快轴沿窄桥时白化的拟合更好，真实数据上还没核对，见 `reports/wp4_selfcal.md`）。

**测试**：读写往返；亚像素位移还原到 0.1 像素；旋转网格上按设计尺寸建的掩模差不超过 1 像素；颜色反演和单应变换在自己渲染的合成面板上往返（不需要论文图）；演示数据端到端。

**验收**：演示数据上 Tc 误差与同一样本在原始网格上的结果相差 ≤ 5 mK；配准残差 < 0.5 像素；故意给错掩模或 L_th 时诊断量能报出来。

**决策** D74–D80（数据格式、数据不重采样、配准、模型按亚像素位移取样、少温度模式、诊断量、数字化；D73 已用于 M7 评审后的更正）。**实际做的与这里的设计有一处不同**：模型不是只建在数据的网格上、按整数像素对齐，而是可以比数据细、按各幅图的亚像素位移取样（D77，原因和数字见 `reports/wp4_measured.md`）。**评审**（2–3 个代理）：接口与元数据；配准与掩模；数字化。

## M9 Fig. 2(a) 的定性检验与阶段总结

**新增** `scripts/run_m9.py`
- 数字化的 7 幅图与已有的 Fig. 2(c) 积分信号对照（只是一致性检查）。
- 逐幅反卷积（L_th 取 0.5、0.86 μm 和从 6.70、7.35、7.79 K 的尾巴估出的值），合并到约 25 nm 像素，l_c 取保守的固定值；这张图是插值过的，不在它上面跑自校准规则。
- 与 `data/digitized/fig2b_te_axis.csv`、论文标出的两个缺陷、低 Tc 区伸出 0.60 μm（半长 1.25 μm 减窄桥半长 0.65 μm）对照；按温度分别估 L_th，看桥外的尾巴是热扩散还是展宽段窄端本来 Tc 就低。

全部结果是定性的，标 `digitized`。交付 `reports/wp4_fig2a_check.md` 和第二阶段的 1 页总结；更新 HANDOFF。**评审**（2 个代理）：数字化的保真度；有没有说过头。

> 2026-11-21 做 M9 时的调整（D83）：动手前先做了一轮预审（4 个代理），做法按它改了。先做不用模型的量；用模型时定一个主配置，别的配置一次只改一样，残差在同一批像素上比；M8 的两条报警各做一个零假设（答案已知的仿真）。结果：上面第三条问的"尾巴是热扩散还是窄端 Tc 本来就低"没有答案；另外发现论文的器件是用沟槽从整片膜里隔出来的，模型里没有这一块（D86）。评审做了 4 个方向（代码与数值、数字化与仿真、有没有说过头、数字核对），各配一个复核。

## 可选分支：真实数据

Henry 给了真实的多温度扫描图并说可以开始，才启动：用 `analyze_scan.py` 跑一遍，做定量验证。它只依赖 M8，不挡其他里程碑。

## 顺序、取舍和要问 Henry 的事

- 顺序 M7 → M8 → M9。`digitize_fig2a.py` 只需要图，在 M8 一开始就写，让读入接口对着一个真实的不规则例子来设计。
- 时间不够时先砍：用 WP1 重新仿真的一致性检查 → 参数自助法 → 预测风险类规则的表（留一张图）→ 噪声压力测试（留一种）→ 演示数据里的扫描旋转 → Fig. 2(c) 对照。不砍：白化、冻结规程的评估、数据交付说明。
- M7 汇报时问：有没有任意一份原始扫描文件（别的器件也行）可以看格式；存了哪些通道和单位；快轴相对窄桥的方向；有没有往返扫描和形貌；温度是原始值还是校准后的。
- M9 之前问：Fig. 2(a) 的各幅图是否共用一个线性色标，原始像素和平滑设置。

## 验证

每个里程碑结束前：
1. `python -m pytest -q`（现有 111 个测试不变，加新增的）。
2. `python scripts/run_m7.py all --quick` 走通流程，再跑正式的 `all`；M8 用 `python scripts/analyze_scan.py --demo`；M9 用 `python scripts/run_m9.py`。
3. 对照上面的验收标准逐条核对，结果写进报告的"对上了什么 / 没对上什么"。
4. `python scripts/run_m6.py tables` 的输出不变（确认没有改动 M6 的结果；`deconvolve` 默认参数下逐位相同由测试保证）。
5. 一轮精简的独立评审，发现的问题改完再汇报。
6. 提交并推送，用 `git ls-remote origin main` 核对远端与本地一致。

## 关键文件

- `src/boson/inverse/baselines.py`（`ThermalDeconvolver`、`peak_temperature`）
- `src/boson/inverse/synth.py`（`add_noise`、`forward_stack`）
- `scripts/run_m6.py`（`Bench`、`Tally`、`generate`、`test_with`）
- `scripts/digitize_paper_figures.py`、`scripts/analyze_bench.py`（两种现成的写法）
- 新增：`src/boson/inverse/selfcal.py`、`src/boson/inverse/measured.py`、`scripts/run_m7.py`、`scripts/analyze_scan.py`、`scripts/digitize_fig2a.py`、`scripts/run_m9.py`、`tests/test_selfcal.py`、`tests/test_measured.py`
