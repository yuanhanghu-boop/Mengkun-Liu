"""沟槽截面的热学模型（boson.trench）和轮廓以外的单层等效模型（boson.inverse.outer）的测试（M10）。"""
import numpy as np
import pytest

from boson import trench as tr
from boson.inverse import outer as ou

H, L, K_OX = 1.0e5, 1.268e-6, 0.1
SHEET = H * L**2


def test_uniform_film_decays_with_the_healing_length_and_conserves_energy():
    """一整片膜上的线源：两侧按热化长度 √(κd/h) 衰减；流进硅的功率等于沉积的功率。"""
    sec = tr.CrossSection([tr.Segment(-1.0, 1.0, SHEET)], 300e-9, K_OX, H, tr.graded_grid(9e-6, 1.6e-6, 10e-9), 10e-9)
    q = np.zeros(len(sec.x))
    q[int(np.argmin(np.abs(sec.x)))] = 1.0
    film, oxide = sec.solve(q)
    assert sec.heat_to_sink(oxide) == pytest.approx(1.0, abs=1e-9)
    a, b = int(np.argmin(np.abs(sec.x - 0.5e-6))), int(np.argmin(np.abs(sec.x - 1.5e-6)))
    assert (sec.x[b] - sec.x[a]) / np.log(film[a] / film[b]) == pytest.approx(L, rel=0.01)
    assert film.max() == pytest.approx(1.0 / (2.0 * np.sqrt(SHEET * H)), rel=0.02)          # 两个半无限长翅片并联


def test_oxide_mode_decays_over_two_thicknesses_over_pi():
    """顶面绝热、底面等温的氧化层：离热源几个厚度以外，顶面温度按 exp(−πx/2t) 衰减。"""
    t = 300e-9
    sec = tr.CrossSection([tr.Segment(-25e-9, 25e-9, SHEET)], t, K_OX, H, tr.graded_grid(4e-6, 1.6e-6, 10e-9), 10e-9)
    q = np.zeros(len(sec.x))
    q[int(np.argmin(np.abs(sec.x)))] = 1.0
    _, oxide = sec.solve(q)
    a, b = int(np.argmin(np.abs(sec.x - 0.6e-6))), int(np.argmin(np.abs(sec.x - 1.2e-6)))
    assert (sec.x[b] - sec.x[a]) / np.log(oxide[0, a] / oxide[0, b]) == pytest.approx(tr.slab_decay_length(t), rel=0.01)


def test_interface_conductance_and_inconsistent_parameters():
    assert 1.0 / (1.0 / tr.interface_conductance(H, 300e-9, K_OX) + 300e-9 / K_OX) == pytest.approx(H)
    with pytest.raises(ValueError):
        tr.interface_conductance(2.0e5, 600e-9, K_OX)             # 氧化层自己的热导已经小于 h_sub
    with pytest.raises(ValueError):
        tr.CrossSection([tr.Segment(-1.0, 0.1e-6, SHEET), tr.Segment(0.0, 1.0, SHEET)], 300e-9, K_OX, H, tr.graded_grid(2e-6, 1e-6, 10e-9), 10e-9)


def test_trench_blocks_most_of_the_heat_and_wider_or_thinner_blocks_more():
    """没有沟槽时，紧靠分界处的热源有一半传到另一侧；有沟槽时只有百分之几，沟槽越宽、氧化层越薄越少。"""
    def fraction(width, t_ox, residual=0.0):
        sec = tr.lead_section(width, t_ox, SHEET, H, K_OX, residual=residual, dx=10e-9, dz=10e-9)
        s = sec.signal(np.array([1.0e-6, -width - 60e-9]), 20e-9)
        return s[1] / s[0]

    base = fraction(0.2e-6, 300e-9)
    assert 0.003 < base < 0.012
    assert fraction(0.4e-6, 300e-9) < base < fraction(0.1e-6, 300e-9)
    assert fraction(0.2e-6, 100e-9) < 0.1 * base and fraction(0.2e-6, 500e-9) > 2.0 * base
    assert fraction(0.2e-6, 300e-9, residual=0.1) > 10.0 * base               # 沟槽里留一层膜就传得多得多
    whole = tr.CrossSection([tr.Segment(-1.0, 1.0, SHEET)], 300e-9, K_OX, H, tr.graded_grid(9e-6, 1.6e-6, 10e-9), 10e-9)
    whole.detect = whole.x > 0
    g = whole.detector_response()
    near, deep = int(np.argmin(np.abs(whole.x + 5e-9))), int(np.argmin(np.abs(whole.x - 5e-6)))
    assert g[near] / g[deep] == pytest.approx(0.5, abs=0.02)


def test_signal_uses_reciprocity_consistently():
    """signal（互易性，解一次）与直接把针尖的功率放上去再量探测段的温度一致。"""
    sec = tr.bridge_section(0.2e-6, 0.2e-6, 300e-9, SHEET, H, K_OX, dx=10e-9, dz=10e-9)
    for x0 in (0.0, 0.45e-6, 1.0e-6):
        film, _ = sec.solve(sec.tip_weights(x0, 20e-9))
        direct = float(np.nansum(np.where(sec.detect, film * sec.dx, 0.0)))
        assert sec.signal(x0, 20e-9)[0] == pytest.approx(direct, rel=1e-9, abs=1e-15)


def straight_edge(width, t_ox, outer_factor):
    """直边的几何：下半是器件，沿列方向不变。"""
    px = 20e-9
    device = np.zeros((260, 24), bool)
    device[130:] = True
    s_t, h_t, _, _ = ou.trench_equivalent(width, t_ox, SHEET, H, K_OX, outer_factor=outer_factor, dx=10e-9)
    return px, device, ou.OuterDomain(device, px, L, width, s_t, h_t, outer_factor=outer_factor)


@pytest.mark.parametrize("width, t_ox, outer_factor", [(0.2e-6, 300e-9, 1.0), (0.1e-6, 500e-9, 0.3)])
def test_single_layer_model_reproduces_the_cross_section(width, t_ox, outer_factor):
    """单层的等效模型：针尖在沟槽外侧时的信号（相对器件上）比截面解低一些，但不低于 0.55 倍；沟槽中间几乎没有信号。"""
    px, device, dom = straight_edge(width, t_ox, outer_factor)
    column = dom.response(device.astype(float))[:, 12]
    cells = int(round(width / px))
    row = 130 - cells - 3
    sec = tr.lead_section(width, t_ox, SHEET, H, K_OX, outer_factor=outer_factor, dx=10e-9, dz=10e-9)
    s = sec.signal(np.array([1.0e-6, -width - 3 * px]), 20e-9)
    ratio = (column[row] / column[200]) / (s[1] / s[0])
    assert 0.55 < ratio < 1.0
    assert column[130 - cells // 2 - 1] < 0.1 * column[row]
    assert column[200] == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("width, t_ox", [(0.2e-6, 300e-9), (0.4e-6, 500e-9)])
def test_equivalent_trench_cells_reproduce_the_two_port(width, t_ox):
    """沟槽格点的等效系数：用它们搭的一维通道，两端之间的热导和每一端附加的漏热就是截面解给的那两个数。"""
    s_ratio, h_ratio, g_x, extra = ou.trench_equivalent(width, t_ox, SHEET, H, K_OX, dx=10e-9)
    s_t, h_t = s_ratio * SHEET, h_ratio * H
    decay = np.sqrt(s_t / h_t)
    assert (s_t / decay) / np.sinh(width / decay) == pytest.approx(g_x, rel=1e-9)
    assert (s_t / decay) * np.tanh(0.5 * width / decay) == pytest.approx(extra, rel=1e-9)
    assert 0 < s_ratio < 0.05 and 0 < h_ratio < 1.0                      # 比薄膜导热差得多；漏热比有膜的地方少


def test_interface_between_oxide_and_silicon_lets_more_heat_cross():
    """氧化层与硅之间有界面热阻、总热导不变时：一整片膜的衰减长度几乎不变，过沟槽的热多几倍。"""
    def fraction(h_bottom):
        sec = tr.lead_section(0.2e-6, 300e-9, SHEET, H, K_OX, h_bottom=h_bottom, dx=10e-9, dz=10e-9)
        s = sec.signal(np.array([1.0e-6, -0.2e-6 - 60e-9]), 20e-9)
        return s[1] / s[0]

    assert 1.0 / (1.0 / tr.interface_conductance(H, 300e-9, K_OX, 5.0e5) + 300e-9 / K_OX + 1.0 / 5.0e5) == pytest.approx(H)
    assert fraction(5.0e5) > 3.0 * fraction(np.inf) and fraction(1.0e6) > 1.5 * fraction(np.inf)
    whole = tr.CrossSection([tr.Segment(-1.0, 1.0, SHEET)], 300e-9, K_OX, H, tr.graded_grid(9e-6, 1.6e-6, 10e-9), 10e-9, 5.0e5)
    q = np.zeros(len(whole.x))
    q[int(np.argmin(np.abs(whole.x)))] = 1.0
    film, oxide = whole.solve(q)
    a, b = int(np.argmin(np.abs(whole.x - 0.5e-6))), int(np.argmin(np.abs(whole.x - 1.5e-6)))
    assert (whole.x[b] - whole.x[a]) / np.log(film[a] / film[b]) == pytest.approx(L, rel=0.03)
    assert whole.heat_to_sink(oxide) == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        tr.interface_conductance(H, 300e-9, K_OX, 1.0e5)                 # 底面的界面一项就占满了总热阻


def test_single_layer_limits():
    """沟槽不导热、外面没有膜时回到只有器件的模型；没有沟槽、外侧的膜相同时是一整片膜（灵敏的半平面外 0.5·exp(−d/L)）。"""
    px = 20e-9
    device = np.zeros((260, 24), bool)
    device[130:] = True
    alone = ou.OuterDomain(device, px, L, 1.0, 0.0, 1.0, outer_factor=None)
    g = alone.green(device.astype(float))
    assert np.allclose(g[device], 1.0, atol=1e-9) and np.all(g[~device] == 0)             # 绝热边缘、均匀灵敏度：处处是 1
    whole = ou.OuterDomain(device, px, L, 0.0, 1.0, 1.0, outer_factor=1.0)
    column = whole.response(device.astype(float))[:, 12]
    for d_px in (10, 25):
        assert column[130 - d_px] == pytest.approx(0.5 * np.exp(-(d_px - 0.5) * px / L), rel=0.04)
    with pytest.raises(ValueError):
        whole.green(np.ones(device.shape))


def test_device_only_domain_equals_the_existing_operator():
    """轮廓以外不导热、不吸收时，G = M̃⁻¹·w̃ 与现有的算符 I + (L/h)²·L 的解相同。"""
    from scipy.sparse import identity
    from scipy.sparse.linalg import spsolve

    from boson.geometry import Geometry

    rng = np.random.default_rng(0)
    mask = np.zeros((40, 60), bool)
    mask[14:26, :] = True
    mask[5:35, :15] = True
    mask[5:35, 45:] = True
    geom = Geometry(25e-9, mask, np.full(mask.shape, 8.0))
    w = np.zeros(mask.shape)
    w[mask] = rng.random(mask.sum())
    old = np.zeros(mask.shape)
    old[mask] = spsolve((identity(mask.sum()) + (0.5e-6 / 25e-9) ** 2 * geom.L).tocsc(), w[mask])
    new = ou.OuterDomain(mask, 25e-9, 0.5e-6, 1.0, 0.0, 1.0, outer_factor=None).green(w)
    assert np.allclose(new[mask], old[mask], rtol=1e-9, atol=1e-12)
