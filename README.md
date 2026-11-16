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
| M6 | 未开始 |

M1 的材料参数和 R(T) 都是 `ASSUMED`。M2 改用论文图数字化的 R(T) 和器件轮廓（`data/digitized/`，不是原始数据），热学参数仍是 `ASSUMED`。结果只能看趋势，不能当作定量预测。出处见 `docs/assumptions.md`，文献清单见 `docs/references.md`。WP3 的数字用的是占位的针尖模型，并以论文的红外实验为锚点，不确定度是量级的。M4 的文献核对发现 M3 基准用的薄膜方块电阻（0.26 Ω）低于文献范围，见 `reports/wp1_report.md` 末尾的更正。M5 的电路寄生参数（回路电感、引线电感和电阻）都是 `ASSUMED` 的量级；台架分析脚本附带的演示用的是模型生成的数据，不是测量结果。

## 安装与运行

需要 Python ≥ 3.10。M5（WP2 的电路仿真）另需 ngspice 和 schemdraw；没有 ngspice 时相关测试自动跳过。

```bash
pip install -e ".[dev,wp2]"
```

```bash
sudo apt-get install -y ngspice
```

运行测试（约 40 秒）：

```bash
pytest
```

运行 M1（约 1 分钟），生成 `figures/m1_overview.png` 和 `reports/m1_results.json`：

```bash
python scripts/run_m1.py
```

运行 M2（4 核约 2 分钟），生成 `params/rt_fit.yaml`、`figures/m2_*.png` 和 `reports/m2_results.json`：

```bash
python scripts/run_m2.py
```

运行 M3（4 核约 6 分钟），生成 `figures/m3_*.png` 和 `reports/m3_results.json`：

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
src/boson/             geometry、electrical、thermal、coupling、scan、rt_fit、critical、demod、devices、params
src/boson/readout/     WP2：集总电–热模型及其标定（lumped、calibrate）、ngspice 网表（spice）、解析噪声预算（noise）、
                       原理图（schematic）、PTC 台架数据分析（bench）
netlists/              M5 的 ngspice 网表（由 run_m5.py 生成，可单独运行）
src/boson/thz/         WP3：Mattis–Bardeen 电导率、THz 信号链
scripts/               run_m1.py … run_m5.py、analyze_bench.py、digitize_paper_figures.py
tests/                 解析解对比、能量守恒、雅可比、伴随法、网格收敛、数据驱动模型、解调与临界电流、集总模型、THz 链、
                       网表与解析噪声的对照、台架分析流程
figures/、reports/     图与报告
```

## 模型一句话

二维薄膜上解电流连续方程和热传导方程（焦耳热 + 针尖热源 + 向衬底散热），用牛顿法耦合到自洽稳态；再用伴随法一次求出"针尖放在每个位置时器件电压变化多少"的整幅图。推导见 `docs/physics_notes.md`。
