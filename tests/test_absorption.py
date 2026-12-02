"""M12：吸收图的估计（boson.inverse.absorption）。"""
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from boson.inverse import absorption as ab
from boson.inverse import baselines as bl
from boson.inverse import synth
from boson.params import load_config
from boson.thermal import healing_length

TEMPS = tuple(np.round(np.arange(7.90, 8.501, 0.05), 3))


@pytest.fixture(scope="module")
def toy():
    """缩短的器件上由 blur 生成的数据：窄桥 8.15 K、展宽段 8.35 K；另有一段 0.2 μm 长的"吸收少"和"不灵敏"。"""
    cfg = synth.SynthConfig(taper_length=0.6e-6, temperatures=TEMPS)
    g = cfg.geometry()
    dec = bl.ThermalDeconvolver(g, healing_length(synth.wp4_film(load_config())), cfg.tip_radius)
    X = np.broadcast_to(np.round(g.x - g.x.mean(), 12), g.mask.shape)
    f = expit((np.array(TEMPS)[:, None, None] - np.where(np.abs(X) < cfg.bridge_length / 2, 8.15, 8.35)) / 0.02)
    p = np.zeros(g.mask.shape)
    p[g.mask] = dec.p
    w = p * f * (1 - f)
    groups, pin, cols = ab.bridge_groups(g.mask, X, distance_transform_edt(g.mask), cfg.bridge_length / 2, 4)
    seg = np.abs(X - 0.2e-6) < 0.1e-6
    clean = dec.blur(w)
    return {"dec": dec, "g": g, "groups": groups, "pin": pin, "cols": cols, "seg": seg, "clean": clean,
            "absorbing": np.where(seg, 0.5, 1.0) * clean, "dead": dec.blur(np.where(seg[None], 0.0, w)),
            "at": np.abs(cols - 0.2e-6) < 0.1e-6, "ref": np.abs(cols - 0.2e-6) > 0.2e-6}


def test_groups_follow_the_convention(toy):
    """窄桥里每个截面一组，展宽段里离边缘 4 个像素以外的像素各一组，其余不估。"""
    g, groups, pin, cols = toy["g"], toy["groups"], toy["pin"], toy["cols"]
    n_bridge = int(pin.sum())
    assert n_bridge == len(cols) == 52 and np.all(np.diff(cols) > 0)             # 窄桥 1.30 μm / 25 nm = 52 个截面
    for k in (0, 20, 51):
        jj, ii = np.nonzero(groups == k)
        assert len(set(ii)) == 1 and len(jj) == g.mask[:, ii[0]].sum()            # 一组就是一列薄膜像素
    taper = groups >= n_bridge
    assert taper.sum() == len(pin) - n_bridge and np.all(distance_transform_edt(g.mask)[taper] > 4)
    assert np.all(groups[~g.mask] == -1)


def test_without_groups_it_is_the_plain_deconvolution(toy):
    dec, S = toy["dec"], toy["clean"]
    r = ab.estimate(dec, S, 115e-9, np.full(toy["g"].mask.shape, -1), np.zeros(0, bool))
    assert np.array_equal(r["w"], dec.deconvolve(S, 115e-9)) and np.all(r["a"] == 1) and r["rounds"] == 0


def test_absorption_dip_is_found_and_other_changes_are_not(toy):
    """没有噪声时："吸收少"的那一段系数明显小于 1（5 轮以内还原不到 0.5，偏向 1）；没有缺陷时处处是 1；
    "不灵敏"的那一段由灵敏度解释，系数仍接近 1。"""
    dec, n = toy["dec"], len(toy["cols"])
    r = ab.estimate(dec, toy["absorbing"], 115e-9, toy["groups"], toy["pin"])
    c = r["coeff"][:n]
    assert 0.45 < c[toy["at"]].mean() < 0.65 and 0.9 < c[toy["ref"]].min() and c[toy["ref"]].max() < 1.15
    assert np.isclose(np.median(c), 1.0, rtol=0, atol=1e-12)                      # 窄桥的中位数钉为 1
    mask = toy["g"].mask
    assert np.abs(r["a"] * r["model"] - toy["absorbing"])[:, mask].max() < 0.05 * toy["clean"].max()
    c = ab.estimate(dec, toy["clean"], 115e-9, toy["groups"], toy["pin"])["coeff"][:n]
    assert np.abs(c - 1).max() < 0.02
    c = ab.estimate(dec, toy["dead"], 115e-9, toy["groups"], toy["pin"])["coeff"][:n]
    assert c[toy["at"]].min() > 0.95


def test_dip_score_with_noise(toy):
    """信噪比 30、逐行偏移 0.5σ："吸收少"的那一段比别处低 3 个稳健标准差以上；没有缺陷时多数不到 3。"""
    dec, peak = toy["dec"], toy["clean"].max()
    sigma = peak / 30.0
    rng = np.random.default_rng(3)
    z = {"absorbing": [], "clean": []}
    for _ in range(4):
        noise = sigma * rng.standard_normal(toy["clean"].shape) + 0.5 * sigma * rng.standard_normal((*toy["clean"].shape[:2], 1))
        for name in z:
            r = ab.estimate(dec, toy[name] + noise, 115e-9, toy["groups"], toy["pin"], row_fraction=0.5, sigma=sigma)
            z[name].append(ab.dip_score(r["coeff"][:len(toy["cols"])], toy["at"], toy["ref"]))
    assert min(z["absorbing"]) > 5 and np.median(z["clean"]) < 3
    # 噪声大时展宽段的像素不估：系数的统计误差超过 0.1
    r = ab.estimate(dec, toy["clean"] + 3 * noise, 115e-9, toy["groups"], toy["pin"], row_fraction=0.5, sigma=3 * sigma)
    assert not r["estimated"][len(toy["cols"]):].any() and np.all(r["coeff"][len(toy["cols"]):] == 1)


def test_dip_score_edge_cases():
    c = np.array([1.0, 1.02, 0.98, 1.01, 0.99, 1.0, 0.5])
    at, ref = np.arange(7) == 6, np.arange(7) < 6
    assert ab.dip_score(c, at, ref) > 10
    assert np.isnan(ab.dip_score(c, at, np.arange(7) < 3))                        # 参照太少
    assert np.isnan(ab.dip_score(np.ones(7), at, ref))                            # 没有起伏
