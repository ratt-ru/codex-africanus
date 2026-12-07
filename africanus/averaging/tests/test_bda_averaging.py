# -*- coding: utf-8 -*-

from collections import defaultdict

import numpy as np
from numpy.testing import assert_array_almost_equal, assert_array_equal
import pytest

from africanus.averaging.bda_mapping import RowMapOutput
from africanus.averaging.bda_avg import bda as bda_avg, row_average, row_chan_average
from africanus.averaging.dask import bda as dask_bda
from africanus.averaging.time_and_channel_avg import time_and_channel
from africanus.averaging.time_and_channel_mapping import row_mapper, channel_mapper


@pytest.fixture(
    params=[
        # 5 rows, 4 channels => 3 rows
        #
        # row 1 contains 2 channels
        # row 2 contains 3 channels
        # row 3 contains 1 channel
        [[0, 0, 1, 1], [0, 0, 1, 1], [2, 3, 3, 4], [2, 3, 3, 4], [5, 5, 5, 5]]
    ]
)
def bda_test_map(request):
    return np.asarray(request.param)


@pytest.fixture(
    params=[
        # No flags
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        # Row 0 and 1 flagged
        [[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        # Row 2 flagged
        [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
        # Row 0, 2, 4 flagged
        [[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]],
        # All flagged
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
        # Partially flagged
        [[0, 1, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]],
    ]
)
def flags(request):
    return np.asarray(request.param)


@pytest.fixture
def inv_bda_test_map(bda_test_map):
    """Generates a :code:`{out_row: [in_row, in_chan]}` mapping"""
    inv = defaultdict(list)
    for idx in np.ndindex(*bda_test_map.shape):
        inv[bda_test_map[idx]].append(idx)

    return {ro: tuple(list(i) for i in zip(*v)) for ro, v in inv.items()}


def _effective_row_map(flag_row, inv_row_map):
    """Build an effective row map"""
    emap = []

    for _, (rows, counts) in sorted(inv_row_map.items()):
        if flag_row[rows].all():
            # Pass through all rows if the entire bin is flagged
            emap.append((rows, counts))
        else:
            # Pass through only unflagged rows if some of the bin is flagged
            it = ((r, c) for r, c in zip(rows, counts) if flag_row[r] == 0)
            emap.append(tuple(map(list, zip(*it))))

    return emap


def _effective_rowchan_map(flags, inv_bda_test_map):
    emap = []

    for _, (rows, chans) in sorted(inv_bda_test_map.items()):
        if flags[rows, chans].all():
            emap.append((rows, chans))
        else:
            it = ((r, c) for r, c in zip(rows, chans) if flags[r, c] == 0)
            emap.append(tuple(map(list, zip(*it))))

    return emap


def _calc_sigma(weight, sigma, rows):
    weight = weight[rows]
    sigma = sigma[rows]
    numerator = (sigma**2 * weight**2).sum(axis=0)
    denominator = weight.sum(axis=0) ** 2
    denominator[denominator == 0.0] = 1.0

    return np.sqrt(numerator / denominator)


def test_bda_avg_in_parts(bda_test_map, inv_bda_test_map, flags):
    rs = np.random.RandomState(42)

    # Derive flag_row from flags
    flag_row = flags.all(axis=1)

    out_chan = np.array(
        [np.unique(rows).size for rows in np.unique(bda_test_map, axis=0)]
    )

    # Number of output rows is sum of row channels
    out_row = out_chan.sum()
    assert out_row == bda_test_map.max() + 1

    in_row, in_chan = bda_test_map.shape
    in_corr = 4
    offsets = np.array([0, 2, 5, out_row])
    assert_array_equal(offsets[:-1], np.unique(bda_test_map[:, 0]))

    time = np.linspace(1.0, float(in_row), in_row, dtype=np.float64)  # noqa
    interval = np.full(in_row, 1.0, dtype=np.float64)  # noqa
    uvw = np.arange(in_row * 3).reshape(in_row, 3).astype(np.float64)
    weight = rs.normal(size=(in_row, in_corr))
    sigma = rs.normal(size=(in_row, in_corr))
    chan_width = np.repeat(0.856e9 / out_chan, out_chan)

    # Aggregate time and interval, in_row => out_row
    # first channel in the map. We're only averaging over
    # row so we don't want to aggregate per channel
    idx = bda_test_map[np.arange(in_row), 0]
    out_time = np.zeros(out_row, dtype=time.dtype)
    out_counts = np.zeros(out_row, dtype=np.uint32)
    out_interval = np.zeros(out_row, dtype=interval.dtype)
    np.add.at(out_time, idx, time)
    np.add.at(out_counts, idx, 1)
    np.add.at(out_interval, idx, interval)

    # Now copy values to other channel positions
    # and normalise time values
    copy_idx = np.repeat(offsets[:-1], np.diff(offsets))
    out_time[:] = out_time[copy_idx]
    out_counts[:] = out_counts[copy_idx]
    out_interval[:] = out_interval[copy_idx]
    out_time /= out_counts

    inv_row_map = {
        ro: np.unique(rows, return_counts=True)
        for ro, (rows, _) in inv_bda_test_map.items()
    }
    out_time2 = [
        time[rows].sum() / len(counts)
        for _, (rows, counts) in sorted(inv_row_map.items())
    ]
    assert_array_equal(out_time, out_time2)

    out_interval2 = [
        interval[rows].sum() for _, (rows, _) in sorted(inv_row_map.items())
    ]
    assert_array_equal(out_interval, out_interval2)

    out_flag_row = [
        flag_row[rows].all() for _, (rows, _) in sorted(inv_row_map.items())
    ]

    meta = RowMapOutput(
        bda_test_map, offsets, chan_width, out_time, out_interval, None, out_flag_row
    )

    ant1 = np.full(in_row, 0, dtype=np.int32)
    ant2 = np.full(in_row, 1, dtype=np.int32)

    row_avg = row_average(
        meta,
        ant1,
        ant2,
        time_centroid=time,
        exposure=interval,
        uvw=uvw,
        weight=weight,
        sigma=sigma,
        flag_row=flag_row,
    )

    assert_array_equal(row_avg.antenna1, 0)
    assert_array_equal(row_avg.antenna2, 1)

    # Effective averages
    effective_map = _effective_row_map(flag_row, inv_row_map)
    out_time_centroid = [time[r].sum() / len(c) for r, c in effective_map]
    out_interval = [interval[r].sum() for r, _ in effective_map]
    out_uvw = [uvw[r].sum(axis=0) / len(c) for r, c in effective_map]
    out_weight = [weight[r].sum(axis=0) for r, _ in effective_map]
    out_sigma = [_calc_sigma(weight, sigma, r) for r, _ in effective_map]

    assert_array_equal(row_avg.time_centroid, out_time_centroid)
    assert_array_equal(row_avg.exposure, out_interval)
    assert_array_equal(row_avg.uvw, out_uvw)
    assert_array_equal(row_avg.weight, out_weight)
    assert_array_almost_equal(row_avg.sigma, out_sigma)

    vshape = (in_row, in_chan, in_corr)
    vis = rs.normal(size=vshape) + rs.normal(size=vshape) * 1j
    weight_spectrum = rs.normal(size=vshape)
    sigma_spectrum = rs.normal(size=vshape)
    flag = np.broadcast_to(flags[:, :, None], vshape)

    effective_map = _effective_rowchan_map(flags, inv_bda_test_map)
    out_ws = np.stack([weight_spectrum[r, c, :].sum(axis=0) for r, c in effective_map])
    out_ss = np.stack(
        [
            (sigma_spectrum[r, c, :] ** 2 * weight_spectrum[r, c, :] ** 2).sum(axis=0)
            for r, c in effective_map
        ]
    )
    out_vis = np.stack(
        [
            (vis[r, c, :] * weight_spectrum[r, c, :]).sum(axis=0)
            for r, c in effective_map
        ]
    )
    out_flag = np.stack([flag[r, c, :].all(axis=0) for r, c in effective_map])

    weight_div = out_ws.copy()
    weight_div[weight_div == 0.0] = 1.0
    out_vis /= weight_div
    out_ss = np.sqrt(out_ss / (weight_div**2))

    # Broadcast flag data up to correlation dimension
    row_chan_avg = row_chan_average(
        meta,
        flag_row=flag_row,
        visibilities=vis,
        weight_spectrum=weight_spectrum,
        sigma_spectrum=sigma_spectrum,
        flag=flag,
    )

    assert_array_almost_equal(row_chan_avg.visibilities, out_vis)
    assert_array_almost_equal(row_chan_avg.flag, out_flag)
    assert_array_almost_equal(row_chan_avg.weight_spectrum, out_ws)
    assert_array_almost_equal(row_chan_avg.sigma_spectrum, out_ss)

    # counts holds the number of input samples averaged into each output
    # sample, like weight_spectrum: all of them in completely flagged ones
    out_counts = np.stack(
        [np.ones_like(flag[r, c, :]).sum(axis=0) for r, c in effective_map]
    )
    assert row_chan_avg.counts.dtype == np.uint32
    assert_array_equal(row_chan_avg.counts, out_counts)

    # or the sum of the input counts of these samples, in their dtype
    input_counts = rs.randint(1, 10, size=vshape)
    row_chan_avg = row_chan_average(
        meta, flag_row=flag_row, flag=flag, counts=input_counts
    )
    out_counts = np.stack([input_counts[r, c, :].sum(axis=0) for r, c in effective_map])
    assert row_chan_avg.counts.dtype == input_counts.dtype
    assert_array_equal(row_chan_avg.counts, out_counts)

    # chan_width above holds a width for each output row of meta,
    # bda takes a width for each input channel
    result = bda_avg(
        time=time,
        interval=interval,
        antenna1=ant1,
        antenna2=ant2,
        visibilities=vis,
        uvw=uvw,
        chan_width=np.full(in_chan, 0.856e9 / in_chan),
        chan_freq=np.linspace(0.856e9, 2 * 0.856e9, in_chan),
    )

    # Without flags, counts holds the number of input samples
    # at their flattened output position
    out_counts = np.zeros_like(result.counts)
    np.add.at(out_counts, (result.map[:, :, None], np.arange(in_corr)), 1)
    assert_array_equal(result.counts, out_counts)


@pytest.mark.parametrize("vis_format", ["ragged", "flat"])
def test_dask_bda_avg(vis_format):
    da = pytest.importorskip("dask.array")

    dim_chunks = {"chan": (4,), "time": (5, 4, 5), "ant": (7,), "corr": (4,)}

    ant1, ant2 = np.triu_indices(sum(dim_chunks["ant"]), 1)
    ant1 = ant1.astype(np.int32)
    ant2 = ant2.astype(np.int32)
    nbl = ant1.shape[0]
    ntime = sum(dim_chunks["time"])
    time = np.linspace(1.0, 2.0, ntime)
    time = np.repeat(time, nbl)
    ant1 = np.tile(ant1, ntime)
    ant2 = np.tile(ant2, ntime)
    interval = np.full(time.shape, 1.0)

    row_chunks = tuple(t * nbl for t in dim_chunks["time"])
    nrow = sum(row_chunks)
    assert nrow == time.shape[0]

    nchan = sum(dim_chunks["chan"])
    ncorr = sum(dim_chunks["corr"])

    flag_row = np.zeros(time.shape[0], dtype=np.uint8)
    vshape = (nrow, nchan, ncorr)

    rs = np.random.RandomState(42)
    uvw = rs.normal(size=(nrow, 3))
    vis = rs.normal(size=vshape) + rs.normal(size=vshape) * 1j
    flag = rs.randint(0, 2, size=vshape)
    flag_row = flag.all(axis=(1, 2))
    assert flag_row.shape == (nrow,)

    chan_freq = np.linspace(0.856e9, 2 * 0.856e9, nchan)
    chan_width = np.full(nchan, 0.856e9 / nchan)
    chan_chunks = dim_chunks["chan"]

    decorrelation = 0.999

    vis_chunks = (row_chunks, chan_chunks, dim_chunks["corr"])

    da_time = da.from_array(time, chunks=row_chunks)
    da_interval = da.from_array(interval, chunks=row_chunks)
    da_flag_row = da.from_array(flag_row, chunks=row_chunks)
    da_ant1 = da.from_array(ant1, chunks=row_chunks)
    da_ant2 = da.from_array(ant2, chunks=row_chunks)
    da_uvw = da.from_array(uvw, chunks=(row_chunks, 3))
    da_time_centroid = da_time
    da_exposure = da_interval
    da_chan_freq = da.from_array(chan_freq, chunks=chan_chunks)
    da_chan_width = da.from_array(chan_width, chunks=chan_chunks)
    da_vis = da.from_array(vis, chunks=vis_chunks)
    da_flag = da.from_array(flag, chunks=vis_chunks)

    avg = dask_bda(
        da_time,
        da_interval,
        da_ant1,
        da_ant2,
        time_centroid=da_time_centroid,
        exposure=da_exposure,
        flag_row=da_flag_row,
        uvw=da_uvw,
        chan_freq=da_chan_freq,
        chan_width=da_chan_width,
        visibilities=da_vis,
        flag=da_flag,
        decorrelation=decorrelation,
        format=vis_format,
    )

    avg = {
        f: getattr(avg, f)
        for f in (
            "time",
            "interval",
            "time_centroid",
            "exposure",
            "visibilities",
            "flag",
            "counts",
        )
    }

    # Constant input counts scale the counts
    input_counts = np.full(vshape, 3, dtype=np.int64)
    avg3 = dask_bda(
        da_time,
        da_interval,
        da_ant1,
        da_ant2,
        time_centroid=da_time_centroid,
        exposure=da_exposure,
        flag_row=da_flag_row,
        uvw=da_uvw,
        chan_freq=da_chan_freq,
        chan_width=da_chan_width,
        visibilities=da_vis,
        flag=da_flag,
        decorrelation=decorrelation,
        format=vis_format,
        counts=da.from_array(input_counts, chunks=vis_chunks),
    )

    avg2 = dask_bda(
        da_time,
        da_interval,
        da_ant1,
        da_ant2,
        time_centroid=da_time_centroid,
        exposure=da_exposure,
        flag_row=da_flag_row,
        uvw=da_uvw,
        chan_freq=da_chan_freq,
        chan_width=da_chan_width,
        visibilities=(da_vis, da_vis),
        flag=da_flag,
        decorrelation=decorrelation,
        format=vis_format,
    )

    avg2 = {
        f: getattr(avg2, f)
        for f in ("time", "interval", "time_centroid", "exposure", "visibilities")
    }

    # Flat outputs declare the dtype of their blocks
    if vis_format == "flat":
        assert avg["visibilities"].dtype == vis.dtype
        assert avg["flag"].dtype == flag.dtype
        assert avg["counts"].dtype == np.uint32
        assert avg3.counts.dtype == input_counts.dtype

    import dask

    result = dask.persist(avg, scheduler="single-threaded")[0]
    result2 = dask.persist(avg2, scheduler="single-threaded")[0]

    assert_array_almost_equal(result["interval"], result["exposure"])
    assert_array_almost_equal(result["time"], result["time_centroid"])

    # Flatten all three visibility graphs
    dsk1 = dict(result["visibilities"].__dask_graph__())
    dsk2 = dict(result2["visibilities"][0].__dask_graph__())
    dsk3 = dict(result2["visibilities"][1].__dask_graph__())
    dsk2_name = result2["visibilities"][0].name
    dsk3_name = result2["visibilities"][1].name

    # For each task, compare the row dictionaries
    for k, v in dsk1.items():
        v2 = dsk2[(dsk2_name,) + k[1:]]
        v3 = dsk3[(dsk3_name,) + k[1:]]

        if vis_format == "ragged":
            assert isinstance(v, dict)
            assert isinstance(v2, dict)
            assert isinstance(v3, dict)

            # Each row in first, second and third graph match
            for rk, rv in v.items():
                assert_array_almost_equal(rv, v2[rk])
                assert_array_almost_equal(rv, v3[rk])
        elif vis_format == "flat":
            assert v.dtype == result["visibilities"].dtype
            assert_array_almost_equal(v, v2)
            assert_array_almost_equal(v, v3)
        else:
            raise ValueError(f"Invalid vis_format: {vis_format}")

    result3 = dask.persist(avg3.counts, scheduler="single-threaded")[0]
    dsk4 = dict(result["counts"].__dask_graph__())
    dsk5 = dict(result3.__dask_graph__())
    dsk6 = dict(result["flag"].__dask_graph__())
    unflagged = 0

    # For each task, compare counts with and without input counts
    for k, v in dsk4.items():
        v5 = dsk5[(result3.name,) + k[1:]]
        v6 = dsk6[(result["flag"].name,) + k[1:]]

        if vis_format == "ragged":
            triples = [(v[rk], v5[rk], v6[rk]) for rk in v]
        elif vis_format == "flat":
            triples = [(v, v5, v6)]
        else:
            raise ValueError(f"Invalid vis_format: {vis_format}")

        for counts, scaled_counts, out_flag in triples:
            assert counts.dtype == np.uint32
            assert scaled_counts.dtype == input_counts.dtype
            assert_array_equal(scaled_counts, 3 * counts)
            # Completely flagged output samples count all their inputs
            unflagged += counts[out_flag == 0].sum()

    assert unflagged == (flag == 0).sum()


@pytest.mark.parametrize("spectrum", ["weight_spectrum", "sigma_spectrum"])
def test_dask_bda_ragged_spectrum_only(spectrum):
    """The ragged format infers nchan from weight_spectrum or sigma_spectrum
    when it is the only (row, chan, corr) input (#365)"""
    da = pytest.importorskip("dask.array")
    import dask

    ant1, ant2 = np.triu_indices(4, 1)
    ant1 = ant1.astype(np.int32)
    ant2 = ant2.astype(np.int32)
    nbl = ant1.shape[0]
    ntime = 6
    nchan = 8
    ncorr = 2
    time = np.repeat(np.linspace(1.0, 2.0, ntime), nbl)
    ant1 = np.tile(ant1, ntime)
    ant2 = np.tile(ant2, ntime)
    interval = np.full(time.shape, 1.0)
    nrow = time.shape[0]
    row_chunks = (nrow // 2, nrow - nrow // 2)

    rs = np.random.RandomState(42)
    uvw = rs.normal(size=(nrow, 3))
    data = rs.uniform(size=(nrow, nchan, ncorr))
    chan_freq = np.linspace(0.856e9, 2 * 0.856e9, nchan)
    chan_width = np.full(nchan, 0.856e9 / nchan)

    def avg(fmt):
        return dask_bda(
            da.from_array(time, chunks=row_chunks),
            da.from_array(interval, chunks=row_chunks),
            da.from_array(ant1, chunks=row_chunks),
            da.from_array(ant2, chunks=row_chunks),
            uvw=da.from_array(uvw, chunks=(row_chunks, 3)),
            chan_freq=da.from_array(chan_freq, chunks=nchan),
            chan_width=da.from_array(chan_width, chunks=nchan),
            decorrelation=0.999,
            format=fmt,
            **{spectrum: da.from_array(data, chunks=(row_chunks, nchan, ncorr))},
        )

    flat = avg("flat")
    ragged = avg("ragged")

    assert ragged.visibilities is None and ragged.flag is None

    for f in (spectrum, "counts"):
        assert getattr(ragged, f).chunks[1:] == ((nchan,), (ncorr,))

    flat, ragged = dask.persist(flat, ragged, scheduler="single-threaded")

    # Each ragged row is a slice of the flat (row, corr) layout
    for f in (spectrum, "counts"):
        flat_a, ragged_a = getattr(flat, f), getattr(ragged, f)
        flat_dsk = dict(flat_a.__dask_graph__())
        ragged_dsk = dict(ragged_a.__dask_graph__())

        for k, v in flat_dsk.items():
            if k[0] != flat_a.name:
                continue

            rows = ragged_dsk[(ragged_a.name, k[1], 0, k[2])]
            assert isinstance(rows, dict)
            ragged_v = np.concatenate(
                [rows["r%d" % (r + 1)] for r in range(len(rows))], axis=1
            )[0]
            assert_array_almost_equal(ragged_v, v)


@pytest.mark.parametrize(
    "chunked", ["visibilities", "flag", "weight_spectrum", "sigma_spectrum", "counts"]
)
def test_dask_bda_chunked_channels(chunked):
    """(row, chan, corr) inputs chunked in channel are refused, like chan_width"""
    da = pytest.importorskip("dask.array")

    ant1, ant2 = np.triu_indices(4, 1)
    ant1 = ant1.astype(np.int32)
    ant2 = ant2.astype(np.int32)
    nbl = ant1.shape[0]
    ntime = 2
    nchan = 8
    ncorr = 2
    time = np.repeat(np.linspace(1.0, 2.0, ntime), nbl)
    nrow = time.shape[0]
    shape = (nrow, nchan, ncorr)
    chan_freq = np.linspace(0.856e9, 2 * 0.856e9, nchan)

    inputs = {f: np.ones(shape) for f in ("weight_spectrum", "sigma_spectrum")}
    inputs["visibilities"] = np.ones(shape, dtype=np.complex64)
    inputs["flag"] = np.zeros(shape, dtype=np.uint8)
    inputs["counts"] = np.ones(shape, dtype=np.uint32)
    inputs = {
        f: da.from_array(a, chunks=(nrow, nchan // 2 if f == chunked else nchan, ncorr))
        for f, a in inputs.items()
    }

    with pytest.raises(ValueError, match="Chunking in channel"):
        dask_bda(
            da.from_array(time),
            da.from_array(np.full(nrow, 1.0)),
            da.from_array(np.tile(ant1, ntime)),
            da.from_array(np.tile(ant2, ntime)),
            uvw=da.from_array(np.ones((nrow, 3))),
            chan_freq=da.from_array(chan_freq),
            chan_width=da.from_array(np.full(nchan, 0.856e9 / nchan)),
            **inputs,
        )


@pytest.mark.parametrize("dim", ["row", "chan"])
@pytest.mark.parametrize(
    "name", ["visibilities", "flag", "weight_spectrum", "sigma_spectrum", "counts"]
)
def test_bda_shape_mismatch(name, dim):
    """(row, chan, corr) inputs must have as many rows as time
    and as many channels as chan_width"""
    ant1, ant2 = np.triu_indices(4, 1)
    ant1 = ant1.astype(np.int32)
    ant2 = ant2.astype(np.int32)
    nbl = ant1.shape[0]
    ntime = 2
    nchan = 8
    ncorr = 2
    time = np.repeat(np.linspace(1.0, 2.0, ntime), nbl)
    nrow = time.shape[0]

    dtypes = {
        "visibilities": np.complex128,
        "flag": np.uint8,
        "weight_spectrum": np.float64,
        "sigma_spectrum": np.float64,
        "counts": np.uint32,
    }
    shape = (nrow - 1, nchan, ncorr) if dim == "row" else (nrow, nchan // 2, ncorr)
    array = np.ones(shape, dtype=dtypes[name])
    match = "Row dimension" if dim == "row" else "Channel dimension"

    with pytest.raises(ValueError, match=match):
        bda_avg(
            time,
            np.full(nrow, 1.0),
            np.tile(ant1, ntime),
            np.tile(ant2, ntime),
            uvw=np.ones((nrow, 3)),
            chan_freq=np.linspace(0.856e9, 2 * 0.856e9, nchan),
            chan_width=np.full(nchan, 0.856e9 / nchan),
            **{name: array},
        )


@pytest.mark.parametrize("dtype", [np.complex64])
def test_bda_output_arrays(dtype):
    from africanus.averaging.bda_avg import vis_output_arrays
    from numba import njit

    @njit
    def fn(a, o):
        return vis_output_arrays(a, o)

    vis = np.random.random((10, 4, 2)).astype(dtype)
    vis2 = vis.astype(np.complex128)

    res = fn((vis, vis2), (5, 5))
    avg_vis = res[0]
    avg_weights = res[1]

    assert avg_vis[0].dtype == vis.dtype
    assert avg_vis[0].shape == (5, 5)
    assert avg_vis[1].dtype == vis2.dtype
    assert avg_vis[1].shape == (5, 5)
    assert np.all(avg_vis[0] == 0)
    assert np.all(avg_vis[1] == 0)
    assert avg_weights[0].dtype == vis.real.dtype
    assert avg_weights[0].shape == (5, 5)
    assert avg_weights[1].dtype == vis2.real.dtype
    assert avg_weights[1].shape == (5, 5)
    assert np.all(avg_weights[0] == 0)
    assert np.all(avg_weights[1] == 0)

    res = fn((vis), (5, 5))
    avg_vis = res[0]
    avg_weights = res[1]

    assert avg_vis.dtype == vis.dtype
    assert avg_vis.shape == (5, 5)
    assert avg_weights.dtype == vis.real.dtype
    assert avg_weights.shape == (5, 5)
    assert np.all(avg_vis == 0)
    assert np.all(avg_weights == 0)


def test_time_and_channel_bda_counts_chaining():
    """
    Feed the counts of time_and_channel into bda.
    Argument types match test_averager in test_time_and_channel_averaging.py
    and the bda call in test_bda_avg_in_parts, apart from counts,
    to reuse their compiled functions.
    """
    rs = np.random.RandomState(42)
    nant, ntime, nchan, ncorr = 7, 10, 24, 2
    time_bin_secs = 2
    chan_bin_size = 3

    # Baseline lengths span 10m to 10km so that bda averages
    # both time and a varying number of channels
    ant1, ant2 = np.triu_indices(nant, 1)
    nbl = ant1.shape[0]
    nrow = nbl * ntime
    time = np.repeat(np.arange(ntime, dtype=np.float64), nbl)
    interval = np.full(nrow, 1.0)
    ant1 = np.tile(ant1, ntime).astype(np.int32)
    ant2 = np.tile(ant2, ntime).astype(np.int32)
    bl_uvw = rs.normal(size=(nbl, 3)) * np.logspace(1, 4, nbl)[:, None]
    drift = np.arange(ntime, dtype=np.float64)[:, None, None] * 0.1
    uvw = (bl_uvw[None, :, :] + drift).reshape(nrow, 3)
    weight = rs.random_sample((nrow, ncorr))
    sigma = rs.random_sample((nrow, ncorr))
    chan_width = np.full(nchan, 0.856e9 / 4096)
    chan_freq = 0.856e9 + np.arange(nchan) * chan_width
    vshape = (nrow, nchan, ncorr)
    vis = rs.normal(size=vshape) + rs.normal(size=vshape) * 1j
    weight_spectrum = rs.random_sample(vshape)
    sigma_spectrum = rs.random_sample(vshape)

    # Per-sample flags, with a completely flagged baseline
    flag = rs.randint(0, 2, vshape)
    flag[(ant1 == 0) & (ant2 == 1)] = 1
    flag_row = flag.all(axis=(1, 2)).astype(np.uint8)

    tc_avg = time_and_channel(
        time,
        interval,
        ant1,
        ant2,
        flag_row=flag_row,
        time_centroid=time,
        exposure=interval,
        uvw=uvw,
        weight=weight,
        sigma=sigma,
        chan_freq=chan_freq,
        chan_width=chan_width,
        visibilities=vis,
        flag=flag,
        weight_spectrum=weight_spectrum,
        sigma_spectrum=sigma_spectrum,
        time_bin_secs=time_bin_secs,
        chan_bin_size=chan_bin_size,
    )

    avg = bda_avg(
        time=tc_avg.time,
        interval=tc_avg.interval,
        antenna1=tc_avg.antenna1,
        antenna2=tc_avg.antenna2,
        visibilities=tc_avg.visibilities,
        uvw=tc_avg.uvw,
        chan_width=tc_avg.chan_width,
        chan_freq=tc_avg.chan_freq,
        flag_row=tc_avg.flag_row,
        flag=tc_avg.flag,
        counts=tc_avg.counts,
    )

    # bda averages the averaged samples further
    assert avg.counts.shape[0] < tc_avg.counts.shape[0] * tc_avg.counts.shape[1]
    assert avg.counts.max() > tc_avg.counts.max()

    # Compose the raw => time_and_channel => bda mappings and directly count
    # the raw samples averaged into each bda bin: the unflagged ones,
    # or all of them if the bin is completely flagged
    tc_row_map = row_mapper(time, interval, ant1, ant2, flag_row, time_bin_secs).map
    tc_chan_map, _ = channel_mapper(nchan, chan_bin_size)
    raw_to_bda = avg.map[tc_row_map[:, None], tc_chan_map[None, :]]
    index = (raw_to_bda[:, :, None], np.arange(ncorr))
    unflagged_counts = np.zeros(avg.counts.shape, dtype=np.uint32)
    np.add.at(unflagged_counts, index, flag == 0)
    all_counts = np.zeros(avg.counts.shape, dtype=np.uint32)
    np.add.at(all_counts, index, 1)
    out_counts = np.where(unflagged_counts > 0, unflagged_counts, all_counts)

    assert avg.counts.dtype == np.uint32
    assert_array_equal(avg.counts, out_counts)
    assert_array_equal(avg.flag != 0, unflagged_counts == 0)
    assert avg.counts[avg.flag == 0].sum() == (flag == 0).sum()
