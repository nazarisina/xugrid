import numpy as np
import pytest
import xarray as xr

import xugrid

from . import has_matplotlib, requires_matplotlib

if has_matplotlib:
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("method", ["call", "pcolormesh", "scatter"])
@requires_matplotlib
def test_plot_face_dimension_preserved(n, dtype, method):
    xs = np.tile([0.0, 1.0, 1.0, 0.0], n) + np.repeat(2 * np.arange(n), 4)
    ys = np.tile([0.0, 0.0, 1.0, 1.0], n)
    grid = xugrid.Ugrid2d(xs, ys, -1, np.arange(n * 4).reshape(n, 4))
    values = np.arange(n, dtype=dtype) + 10
    uda = xugrid.UgridDataArray(xr.DataArray(values, dims=[grid.face_dimension]), grid)
    fig, ax = plt.subplots()
    try:
        accessor = uda.ugrid.plot
        artist = (
            accessor(ax=ax, add_colorbar=False)
            if method == "call"
            else getattr(accessor, method)(ax=ax, add_colorbar=False)
        )
        assert isinstance(
            artist, PathCollection if method == "scatter" else PolyCollection
        )
        np.testing.assert_array_equal(artist.get_array(), values)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("method", ["call", "line", "scatter"])
@requires_matplotlib
def test_plot_edge_dimension_preserved(n, dtype, method):
    xs = np.arange(n + 1, dtype=float)
    grid = xugrid.Ugrid1d(
        xs, xs.copy(), -1, np.column_stack((np.arange(n), np.arange(1, n + 1)))
    )
    values = np.arange(n, dtype=dtype) + 10
    uda = xugrid.UgridDataArray(xr.DataArray(values, dims=[grid.edge_dimension]), grid)
    fig, ax = plt.subplots()
    try:
        accessor = uda.ugrid.plot
        artist = (
            accessor(ax=ax, add_colorbar=False)
            if method == "call"
            else getattr(accessor, method)(ax=ax, add_colorbar=False)
        )
        assert isinstance(
            artist, PathCollection if method == "scatter" else LineCollection
        )
        np.testing.assert_array_equal(artist.get_array(), values)
    finally:
        plt.close(fig)
