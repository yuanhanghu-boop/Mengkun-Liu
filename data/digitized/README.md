# 数字化数据

这里的所有文件都是从论文图中数字化得到的（`digitized`），**不是原始数据**。
来源：Jing et al., arXiv:2504.14547。生成方法见 `scripts/digitize_paper_figures.py`；论文图片有版权，不放进仓库。

| 文件 | 论文图 | 内容 | 精度 |
| --- | --- | --- | --- |
| `fig1b_RT.csv` | Fig. 1(b) 上图 | 8.5 μm 宽 Nb 桥的四端 R(T)：无光照、100 μW 照明 | 1 像素 = 0.94 mK、0.152 Ω |
| `fig2c_RT.csv` | Fig. 2(c) 上图 | 200 nm 纳米桥器件的 R(T)：无光照、10 μW 照明 | 1 像素 = 3.3 mK、0.114 Ω |
| `fig2c_integrated_nfpc.csv` | Fig. 2(c) 下图 | 11 个温度点的积分 NFPC（归一化） | ±7 mK、±0.004 |
| `fig2b_outline.csv` | Fig. 2(b) | 光刻轮廓（黑色虚线）在各位置的宽度 | ±0.03 μm |
| `fig2b_te_axis.csv` | Fig. 2(b) | 转变温度图沿器件轴线的颜色分区 | 边界 ±0.05 μm |

曲线的线宽约 5 像素，每个像素列取中位数。两条曲线重叠处，被遮住的那条取遮挡曲线的值，并在 `occluded` 列标 1。
