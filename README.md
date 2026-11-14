# BOSON 超导器件纳米诊断：计算建模与读出

为 BOSON（bolometric superconducting optical nanoscopy，Jing et al., PRX 15, 031027 (2025)）建立电–热正向模型、读出前端分析、THz 可行性评估和反演管线。项目范围见 `PROJECT_BRIEF.md`。

## 当前状态

| 里程碑 | 状态 |
| --- | --- |
| M1 二维稳态电–热模型（WP1） | 完成，见 `reports/wp1_report.md` |
| M2 温度扫描与敏感性分析 | 未开始 |
| M3–M6 | 未开始 |

M1 的所有材料参数和 R(T) 都是 `ASSUMED`（见 `docs/assumptions.md`），结果只能看趋势，不能当作定量预测。

## 安装与运行

需要 Python ≥ 3.10。

```bash
pip install -e ".[dev]"
```

运行测试（约 3 秒）：

```bash
pytest
```

运行 M1（约 1 分钟），生成 `figures/m1_overview.png` 和 `reports/m1_results.json`：

```bash
python scripts/run_m1.py
```

## 目录

```text
PROJECT_BRIEF.md       项目简介（范围、验收标准）
docs/assumptions.md    每个参数：数值、来源或 ASSUMED、扫描范围
docs/decisions.md      关键设计决策与理由
docs/physics_notes.md  物理模型推导
params/                default.yaml（算例）、materials.yaml（材料）
src/boson/             geometry、electrical、thermal、coupling、params
scripts/run_m1.py      M1 入口
tests/                 解析解对比、能量守恒、雅可比、伴随法、网格收敛
figures/、reports/     图与报告
```

## 模型一句话

二维薄膜上解电流连续方程和热传导方程（焦耳热 + 针尖热源 + 向衬底散热），用牛顿法耦合到自洽稳态；再用伴随法一次求出"针尖放在每个位置时器件电压变化多少"的整幅图。推导见 `docs/physics_notes.md`。
