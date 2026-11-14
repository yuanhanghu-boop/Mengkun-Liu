import pytest

from boson.geometry import bridge_geometry
from boson.params import load_config, make_film


@pytest.fixture
def film():
    return make_film(load_config())


@pytest.fixture
def small_bridge(film):
    """缩小的器件（电极区 0.8 × 1.2 μm），返回按网格间距 h 构造几何的函数。"""
    def build(h=25e-9):
        return bridge_geometry(h, 0.8e-6, 1.2e-6, 0.4e-6, 0.2e-6, film.tc_bulk, film.tc_bridge)
    return build
