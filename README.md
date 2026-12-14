# BOSON 超导器件纳米诊断：计算建模与读出

为 BOSON（bolometric superconducting optical nanoscopy，Jing et al., PRX 15, 031027 (2025)）建立电–热正向模型、读出前端分析、THz 可行性评估和反演管线。项目范围见 `PROJECT_BRIEF.md`。

## 当前状态

| 里程碑 | 状态 |
| --- | --- |
| M1 二维稳态电–热模型（WP1） | 完成，见 `reports/wp1_report.md` |
| M2 温度扫描与敏感性分析（WP1） | 完成，见 `reports/wp1_report.md` |
| M3 临界电流、谐波解调、几何扫参（WP1） | 完成，见 `reports/wp1_report.md` |
| M4 集总稳定性（WP2）、THz 可行性（WP3） | 完成，见 `reports/wp2_noise_budget.md`、`reports/wp3_feasibility_memo.md` |
| M5 电路仿真、噪声预算、原理图、台架测试计划（WP2） | 完成，见 `reports/wp2_noise_budget.md`、`reports/wp2_bench_test_plan.md` |
| M6 合成数据、三条反演基线、评估指标（WP4） | 完成，经三轮独立评审后修订（只有合成数据；真实数据的验证尚未做），见 `reports/wp4_inversion.md` |
| M7 自校准的反卷积（第二阶段，设计见 `docs/phase2_plan.md`） | 见 `reports/wp4_selfcal.md`（只有合成数据） |
| M8 真实数据接口（第二阶段） | 见 `reports/wp4_measured.md`、数据交付说明 `reports/wp4_data_delivery.md`（只有合成数据和数字化的论文图，没有实测数据） |
| M9 论文 Fig. 2(a) 的定性检验（第二阶段） | 见 `reports/wp4_fig2a_check.md`（数字化的论文图，只作定性判断）；第二阶段的总结在 `reports/phase2_summary.md` |
| M10 沟槽和轮廓外的膜能解释多少（第三阶段，设计见 `docs/phase3_plan.md`） | 见 `reports/wp1_trench.md`（模型参数全部 ASSUMED；与数字化的论文图比，只作定性判断） |
| M11 正则化的权重（第三阶段） | 见 `reports/wp4_regulariser.md`（合成数据；没有候选通过全部验收，默认的权重仍是 \|j\|²；第三阶段的结果都在 `reports/phase3/`、`figures/phase3/`） |
| M12 两类新缺陷、吸收图、在 Fig. 2(a) 上重看（第三阶段） | 见 `reports/wp4_fig2a_recheck.md` 和阶段总结 `reports/phase3_summary.md`（合成数据和数字化的论文图，只作定性判断；吸收图没有通过验收，不采用，只能显式调用；Fig. 2(a) 上事先定的两类判断在仿真上读不对，没有给） |
| M13 把实验室的文件读进来并摆正（第四阶段，设计见 `docs/phase4_plan.md`） | 见 `reports/wp4_lab_import.md`（合成数据；导入脚本另用 Henry 上传的一幅原始扫描对过读入；第四阶段的结果都在 `reports/phase4/`、`figures/phase4/`） |
| M14 信号怎么处理；眼前这批数据的条件下能读出什么（第四阶段） | 见 `reports/wp4_lab_conditions.md`（合成数据；这份报告是 A 部分。七个温度下连续的 Tc 图读不出来，能读的是转变温度落在哪两幅图之间；四处可能的改动都不推荐，默认值没有改。其中"无噪声的参照一样差，所以不是噪声造成的"一句已更正，见报告末尾）；B 部分（采集对照表）见 `reports/wp4_acquisition_table.md` 和给采集用的说明 `reports/wp4_acquisition_guide.md`（合成数据、名义 20 nm 像素：每个点的响应在温度上窄（半高全宽约 0.07 K）时，转变附近每 0.04 K 一幅默认设置就出得来 Tc 图，每 0.08 K 一幅要把截止长度固定、热化长度已知；响应宽时试过的排法都出不来，原因没有查清；真实器件属于哪一类不知道） |
| M15 真实数据和阶段总结（第四阶段） | 真实数据没有到，真实数据上的各步没有做。做了一次按假设的参数的演练（Henry 2026-12-14，D111）：见 `reports/wp4_m15_rehearsal.md`（全部是合成数据；规程从实验室格式的文件到结果走得通，但只在我们自己照格式写的文件上，真实的 PC2Y、回程、Z 文件没有见过；按假设的采集条件，定位和处理读得对，"转变温度落在哪两幅图之间"只有响应窄时读得对，在窄桥内部不比不反演的一步多说什么，在窄桥两端比它差；灵敏度的大小不能给；三套替身数据按规则给的 10 项里 9 项对答案是对的）和阶段总结 `reports/phase4_summary.md` |

M1 的材料参数和 R(T) 都是 `ASSUMED`。M2 改用论文图数字化的 R(T) 和器件轮廓（`data/digitized/`，不是原始数据），热学参数仍是 `ASSUMED`。结果只能看趋势，不能当作定量预测。出处见 `docs/assumptions.md`，文献清单见 `docs/references.md`。WP3 的数字用的是占位的针尖模型，并以论文的红外实验为锚点，不确定度是量级的。2026-11-21 按 Henry 的决定改了三处参数并重跑（`docs/decisions.md` D82）：Fig. 2 器件的窄桥长 1.2 → 1.30 μm（M2–M8）；整片膜用桥区台阶校准的方块电阻 1.29 Ω，不再用拟合出的 0.26 Ω（它在文献范围之外）；M2–M5 的薄膜到衬底传热系数取文献经验值的上限 1×10⁵ W/(m²·K)。改动前的版本在提交 `2290549`。M5 的电路寄生参数（回路电感、引线电感和电阻）都是 `ASSUMED` 的量级；台架分析脚本附带的演示用的是模型生成的数据，不是测量结果。M6 的反演全部在 WP1 模型生成的合成数据上评估，随机 Tc 图和噪声的分布都是 `ASSUMED`，指标不能当作真实数据上的预期。

## 安装与运行

需要 Python ≥ 3.10。M5（WP2 的电路仿真）另需 ngspice 和 schemdraw；没有 ngspice 时相关测试自动跳过。M6（WP4 的 U-Net）另需 PyTorch，只用 CPU；没有 PyTorch 时 U-Net 的测试自动跳过。

```bash
pip install -e ".[dev,wp2]"
```

PyTorch（PyPI 上的版本带 CUDA 库，约 8 GB；能访问 PyTorch 官方下载站时可以改装 CPU 版）：

```bash
pip install torch
```

```bash
sudo apt-get install -y ngspice
```

运行测试（约 3 分钟）：

```bash
pytest
```

运行 M1（约 1 分钟），生成 `figures/m1_overview.png` 和 `reports/m1_results.json`：

```bash
python scripts/run_m1.py
```

运行 M2（4 核约 2.5 分钟），生成 `params/rt_fit.yaml`、`figures/m2_*.png` 和 `reports/m2_results.json`：

```bash
python scripts/run_m2.py
```

运行 M3（4 核约 17 分钟；参考温度从几个候选温度里自动选，`params/default.yaml` 的 `fig4_device.check_temperature` 要与它一致，不一致时脚本报错说明），生成 `figures/m3_*.png` 和 `reports/m3_results.json`：

```bash
python scripts/run_m3.py
```

运行 M4（约 40 秒），生成 `figures/m4_*.png`、`reports/m4_results.json` 和占位的针尖数据 `data/thz/tip_placeholder.csv`。真实的针尖仿真结果存为 `data/thz/tip_data.csv`（列相同），脚本会优先读它：

```bash
python scripts/run_m4.py
```

运行 M5（4 核约 3 分钟），生成 `netlists/*.cir`、`figures/m5_*.png` 和 `reports/m5_results.json`。它读 `reports/m4_results.json` 和 `reports/m3_results.json`：

```bash
python scripts/run_m5.py
```

单独运行一个网表（输出写到当前目录的 `out.txt`，列的含义在网表开头的注释里；`v(temp)` 是桥区温度相对工作点的变化）：

```bash
ngspice -b netlists/shunt_tran_8.15K.cir
```

运行 M6。四步（`data`、`train`、`eval`、`seeds`）可以分开做，也可以用 `all` 连着做；只在本机 CPU 上算，不用外部算力。合成数据写到 `data/wp4/`（约 1.2 GB，不入库）：

```bash
python scripts/run_m6.py data
```

训练 U-Net（4 核约 30 分钟），权重写到 `models/wp4_unet.pt`（已入库，不重新训练也能做下一步）：

```bash
python scripts/run_m6.py train
```

评估三条基线并做消融，生成 `figures/m6_*.png` 和 `reports/m6_results.json`（4 核约 20 分钟；消融里要另外训练两个减少温度点的 U-Net，每个约 35 分钟，权重存在 `data/wp4/`，已有就直接读）：

```bash
python scripts/run_m6.py eval
```

另外训练两个随机种子的 U-Net（每个约 30 分钟），把三个种子的结果补进 `reports/m6_results.json`（`eval` 重跑以后这一步也要重跑，网络已有时只要 1 分钟）：

```bash
python scripts/run_m6.py seeds
```

把结果文件里的数字排成表格（`reports/m6_tables.md` 就是这样生成的，报告正文里的数取自这些表）：

```bash
python scripts/run_m6.py tables > reports/m6_tables.md
```

改了代码以后，先用很少的样本把流程走一遍（主数据已经生成时约 5 分钟，否则它会先生成全部数据；结果写到 `data/wp4/quick/`，不覆盖正式结果）：

```bash
python scripts/run_m6.py eval --quick
```

运行 M7（自校准的反卷积：不靠真值，从数据本身定噪声水平和截止长度；热化长度在主结果里仍用假设的 0.86 μm，"从数据里估热化长度"是另列的一种做法）。用的是 M6 生成的数据，不需要 PyTorch。先在验证集上比较各种选法（4 核约 17 分钟）。规则和容差是在改动前（窄桥 1.2 μm）的验证集上定的，D82 重跑时没有重调：

```bash
python scripts/run_m7.py val
```

再用定下来的规则在测试集、模型失配的数据和一组全新种子的确认集上评估（4 核约 80 分钟；第一次运行另要生成确认集的 100 个样本），生成 `reports/m7_results.json` 和 `figures/m7_selfcal.png`：

```bash
python scripts/run_m7.py test
```

每个条件算完都存在 `data/wp4/m7_cache/` 里。中途断了，加 `--resume` 重跑，已算完的条件直接读（改过 `src/boson/inverse/` 或脚本里逐样本的计算以后不要用，先删掉这个目录）。

把两个结果文件里的数字排成表格：

```bash
python scripts/run_m7.py tables > reports/m7_tables.md
```

事后的诊断（规则的代价来自哪些样本、给截止长度加上限会怎样、热化长度工作值的分布）。它读 `val` 和 `test` 存在 `data/wp4/m7_cache/` 里的逐样本结果，所以要先跑过这两步：

```bash
python scripts/run_m7.py diag > reports/m7_diagnostics.md
```

分析一组多温度的扫描图（M8，真实数据接口）。数据先整理成一个文件夹（`setup.yaml` 加每个温度一幅二维数组，格式见 `reports/wp4_data_delivery.md`），结果写在该文件夹的 `analysis/` 里。`--demo` 用模型现生成一个合成样本、做成"仿真的真实数据"（漂移、合并像素、不等间隔的温度、缺行）走一遍流程，约 30 秒，不留文件；加 `--keep 目录` 把示例数据文件夹和结果留下来看格式：

```bash
python scripts/analyze_scan.py 数据目录
python scripts/analyze_scan.py --demo --keep 某个目录
```

M8 的检验（除 `fig2a` 以外全部是合成数据；用 M6、M7 生成的 `data/wp4/` 里的样本，没有就自动生成）。`demo`：各种情形下的 Tc 误差与原始网格比较（4 核、40 个样本约 37 分钟）；`diag`：故意给错掩模的位置、角度、桥宽或热化长度，看诊断量报不报（30 个样本约 37 分钟）；`reg`：配准的精度（不到 1 分钟）；`fig2a`：数字化的 Fig. 2(a) 经接口读一遍，只把汇总的数记进 `reports/m8_results.json`（要先有下面一步生成的 `data/fig2a/`）。默认用 M7 的确认集，写 `reports/m8_results.json`；`--set val` 用验证集（诊断界限是在窄桥 1.2 μm 的那一版验证集上定的，改成 1.30 μm 后没有重调），写 `reports/m8_dev.json`：

```bash
python scripts/run_m8.py demo
python scripts/run_m8.py diag -n 30
python scripts/run_m8.py reg
python scripts/run_m8.py fig2a
python scripts/run_m8.py tables > reports/m8_tables.md
python scripts/run_m8.py figure
```

把论文 Fig. 2(a) 的七幅 NFPC 图数字化成同样的文件夹格式（M8 的 `fig2a` 和 M9 要用）。论文图片有版权，图和数字化出来的二维数组都不入库，输出在被忽略的 `data/fig2a/`：

```bash
pdfimages -png -f 3 -l 4 2504.14547.pdf fig        # 得到 fig-001.png (Fig. 2)
python scripts/digitize_fig2a.py 图片所在目录
```

M9：数字化的 Fig. 2(a) 的定性检验（要先有上一步生成的 `data/fig2a/`）。`simple` 是不用模型的量（约 2 秒）；`model` 是主配置加 11 个"只改一样"的配置，残差在同一批像素上比；`emulate` 是 7 组答案已知的仿真数据照 M8 的原样分析（要先跑 `model`）；`defects` 是三种缺陷的仿真。每个分析放在单独的子进程里，占约 5 GB 内存，不要同时跑别的分析（运行时间见 `reports/wp4_fig2a_check.md` 的"复现"）。结果写 `reports/m9_results.json`（只有汇总的数和一维的剖面）：

```bash
python scripts/run_m9.py simple
python scripts/run_m9.py model
python scripts/run_m9.py emulate
python scripts/run_m9.py defects
python scripts/run_m9.py tables > reports/m9_tables.md
python scripts/run_m9.py figure
```

M10：沟槽和轮廓外的膜（要先有 `data/fig2a/` 和 `reports/m9_results.json`）。`gate` 是截面上的热学模型、参数扫描、图上三个量的截断拟合和闸门的判定（约 2 分钟）；`layer` 是二维的模型在 Fig. 2(a) 几何上的预测（约 5 分钟，子进程内存峰值约 5 GB，不要同时跑别的分析）：

```bash
python scripts/run_m10.py gate
python scripts/run_m10.py layer
python scripts/run_m10.py tables > reports/m10_tables.md
python scripts/run_m10.py figure
```

M11：正则化的权重 p = |j|^q 的比较（合成数据；数据没有就自动生成，存在被忽略的 `data/wp4/m11_*.npz`）。`select` 约 18 分钟，`test` 约 33 分钟；`test` 要在 `select` 的选择记进决策记录以后才跑。默认的权重不变；别的权重只能用 `--prior-power q --out 目录` 显式地选（`run_m7.py`、`run_m8.py`、`run_m9.py` 都有这两个选项，q 不是 2 时不给 `--out` 会拒绝运行）：

```bash
python scripts/run_m11.py select
python scripts/run_m11.py test
python scripts/run_m11.py tables > reports/phase3/m11_tables.md
python scripts/run_m11.py diag > reports/phase3/m11_diag.md
python scripts/run_m11.py figure
# p = |j| 下的回归，结果另放（共约 2 小时 15 分钟）
python scripts/run_m9.py model --prior-power 1 --out reports/phase3/m9_q1
python scripts/run_m9.py emulate --prior-power 1 --out reports/phase3/m9_q1
python scripts/run_m8.py demo --set confirm -n 40 --prior-power 1 --out reports/phase3/m8_q1
python scripts/run_m7.py test --prior-power 1 --out reports/phase3/m7_q1
python scripts/run_m7.py tables --prior-power 1 --out reports/phase3/m7_q1 > reports/phase3/m7_q1/m7_tables.md
```

M12：两类新缺陷和吸收图（合成数据，`run_m12.py`；`synth` 约 38 分钟，四项事后的诊断共约 40 分钟），在数字化的 Fig. 2(a) 上两种权重并列重看（`run_m12_fig2a.py`；要先有 `scripts/digitize_fig2a.py` 的输出，`emulate` 约 27 分钟，`real` 约 8 分钟，每个分析约 2.6 GB 内存）。中途断了加 `--resume`：

```bash
python scripts/run_m12.py data
python scripts/run_m12.py synth
python scripts/run_m12.py tables > reports/phase3/m12_tables.md
python scripts/run_m12.py figure
python scripts/run_m12_fig2a.py truths
python scripts/run_m12_fig2a.py emulate
python scripts/run_m12_fig2a.py real
python scripts/run_m12_fig2a.py tables > reports/phase3/m12_fig2a_tables.md
python scripts/run_m12_fig2a.py figure
# 事后的诊断，五节依次接成 reports/phase3/m12_diag.md
python scripts/run_m12.py diag > reports/phase3/m12_diag.md
python scripts/run_m12.py diag_variants >> reports/phase3/m12_diag.md
python scripts/run_m12_fig2a.py converge | sed -n '/^## 4/,$p' >> reports/phase3/m12_diag.md
python scripts/run_m12.py diag_converge >> reports/phase3/m12_diag.md
```

M13：把实验室（Daisy）导出的文件夹变成分析用的数据文件夹，并用形貌定器件的位置和长度的比例；验收在合成数据上（`geometry` 约 1.5 小时，`--quick` 约 10 分钟）：

```bash
python scripts/import_daisy.py 实验室的文件夹 输出的文件夹 --config import.yaml --align
python scripts/run_m13.py geometry
python scripts/run_m13.py import
python scripts/run_m13.py scan414 --source 放着那两个文件的目录   # 要 Henry 上传的 Scan_414 的两个文件（不在库里）
python scripts/run_m13.py tables > reports/phase4/m13_tables.md
python scripts/run_m13.py figure
```

M14：带锁相低通、相关噪声、慢漂移的合成扫描；相位和延迟的估计；七个温度下现有的方法能读出什么（全套 4 核约 4 小时，中断以后加 `--resume` 接着跑；`--quick` 约 35 分钟，用另外的种子）：

```bash
python scripts/run_m14.py all            # 或者分阶段：data、handling、align、select、report、m8check、alarms
python scripts/run_m14.py tables > reports/phase4/m14_tables.md
python scripts/run_m14.py figure
```

M14 的 B 部分：多少个温度、间隔多密，Tc 图才出得来（全套 4 核约 8 小时，中断以后加 `--resume` 接着跑；`--quick` 约 40 分钟，用另外的种子）：

```bash
python scripts/run_m14b.py all           # 或者分阶段：data、step1、step2、figure
python scripts/run_m14b.py widths        # 事后补的两种宽度
python scripts/run_m14b.py cutoffs       # 事后补的截止长度诊断
python scripts/run_m14b.py pixelwidth    # 评审以后加的：窄桥中间一个像素上量到的宽度（几秒钟）
python scripts/run_m14b.py tables > reports/phase4/m14b_tables.md
python scripts/run_m14b.py figure
```

M15：按假设的参数把真实数据的规程走一遍（合成的替身数据写成实验室的文件再读回来；全套 4 核约 1 小时，中断以后加 `--resume`；`--quick` 约 10 分钟，用另外的种子）。`lab` 是真数据的入口，现在只在合成的替身文件夹上跑过：

```bash
python scripts/run_m15.py all            # 或者分阶段：data、emulate、standin、figure、tables
python scripts/run_m15.py tables         # 只从结果文件重出表（写到 reports/phase4/m15_tables.md）
python scripts/run_m15.py figure         # 只重画图
python scripts/run_m15.py lab 实验室的文件夹 --config import.yaml --out 输出的文件夹 [--invert]
```

分析 PTC 台架数据（步骤和数据格式见 `reports/wp2_bench_test_plan.md`）。`--demo` 用模型生成的数据走一遍流程，不留文件；加 `--keep 目录` 把示例文件、图和结果留下来看格式：

```bash
python scripts/analyze_bench.py --demo
```

重新数字化论文图（可选；需要 poppler 的 `pdfimages` 和论文 PDF）：

```bash
pdfimages -png -f 3 -l 4 2504.14547.pdf fig
```

```bash
python scripts/digitize_paper_figures.py .
```

## 目录

```text
PROJECT_BRIEF.md       项目简介（范围、验收标准）
HANDOFF.md             交接快照：当前进度、未决事项、环境备忘
docs/assumptions.md    每个参数：数值、来源或 ASSUMED、扫描范围
docs/decisions.md      关键设计决策与理由
docs/physics_notes.md  物理模型推导
docs/references.md     M4、M5 文献核对的文献清单
params/                default.yaml（算例）、materials.yaml（材料）、rt_fit.yaml（R(T) 拟合结果）
data/digitized/        从论文图数字化的数据（含图号与精度）
data/thz/              THz 针尖数据（tip_placeholder.csv 是占位，ASSUMED；真实数据放 tip_data.csv）
data/wp4/              WP4 的合成数据（由 run_m6.py 生成，不入库）
models/                WP4 的 U-Net 权重
src/boson/             geometry、electrical、thermal、coupling、scan、rt_fit、critical、demod、devices、params
src/boson/readout/     WP2：集总电–热模型及其标定（lumped、calibrate）、ngspice 网表（spice）、解析噪声预算（noise）、
                       原理图（schematic）、PTC 台架数据分析（bench）
netlists/              M5 的 ngspice 网表（由 run_m5.py 生成，可单独运行）
src/boson/thz/         WP3：Mattis–Bardeen 电导率、THz 信号链
src/boson/inverse/     WP4：合成数据（synth）、逐点找峰和模型反卷积（baselines）、U-Net（unet）、评估指标（metrics）、自校准（selfcal）、
                       真实数据的读入和分析（measured）
scripts/               run_m1.py … run_m9.py、analyze_bench.py、analyze_scan.py、digitize_paper_figures.py、digitize_fig2a.py
tests/                 解析解对比、能量守恒、雅可比、伴随法、网格收敛、数据驱动模型、解调与临界电流、集总模型、THz 链、
                       网表与解析噪声的对照、台架分析流程、反演的正向模型和指标
figures/、reports/     图与报告
```

## 模型一句话

二维薄膜上解电流连续方程和热传导方程（焦耳热 + 针尖热源 + 向衬底散热），用牛顿法耦合到自洽稳态；再用伴随法一次求出"针尖放在每个位置时器件电压变化多少"的整幅图。推导见 `docs/physics_notes.md`。
