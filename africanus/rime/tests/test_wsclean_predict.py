# -*- coding: utf-8 -*-

import numba
import numpy as np
from numpy.testing import assert_almost_equal, assert_array_equal
import pytest

from africanus.constants import c as lightspeed, two_pi_over_c
from africanus.rime import phase_delay
from africanus.model.shape.gaussian_shape import gaussian
from africanus.model.wsclean.spec_model import spectra
from africanus.rime.wsclean_predict import (
    wsclean_predict,
    wsclean_predict_main as wsclean_predict_entry,
)
from rarg_numba_patterns import HostDescription

chunk_parametrization = pytest.mark.parametrize(
    "chunks",
    [
        {
            "source": (2, 3, 4, 2, 2, 2, 2, 2, 2),
            "time": (2, 1, 1),
            "rows": (4, 4, 2),
            "antenna": (4,),
            "channels": (3, 2),
        }
    ],
)

# Every kernel can be cached, so numba never warns that it cannot
pytestmark = pytest.mark.filterwarnings("error::numba.NumbaWarning")

requires_two_threads = pytest.mark.skipif(
    numba.config.NUMBA_NUM_THREADS < 2, reason="Requires two numba threads"
)

nthreads_parametrization = pytest.mark.parametrize(
    "nthreads", [1, pytest.param(2, marks=requires_two_threads)]
)


@pytest.fixture
def restore_num_threads():
    """Restores the numba thread count of the test thread"""
    nthreads = numba.get_num_threads()

    try:
        yield
    finally:
        numba.set_num_threads(nthreads)


def predict_args(row=10, src=21, chan=5):
    rs = np.random.RandomState(42)
    source_sel = rs.randint(0, 2, src).astype(np.bool_)
    source_type = np.where(source_sel, "POINT", "GAUSSIAN")

    gauss_shape = rs.normal(size=(src, 3))
    uvw = rs.normal(size=(row, 3))
    lm = rs.normal(size=(src, 2)) * 1e-5
    flux = rs.normal(size=src)
    coeffs = rs.normal(size=(src, 2))
    log_poly = rs.randint(0, 2, src, dtype=np.bool_)
    flux[log_poly] = np.abs(flux[log_poly])
    coeffs[log_poly] = np.abs(coeffs[log_poly])
    freq = np.linspace(0.856e9, 2 * 0.856e9, chan)
    ref_freq = np.full(src, freq[freq.shape[0] // 2])

    return (
        uvw,
        lm,
        source_type,
        flux,
        coeffs,
        log_poly,
        ref_freq,
        gauss_shape,
        freq,
    )


@nthreads_parametrization
@chunk_parametrization
def test_wsclean_predict(chunks, nthreads):
    row = sum(chunks["rows"])
    src = sum(chunks["source"])
    chan = sum(chunks["channels"])

    rs = np.random.RandomState(42)
    source_sel = rs.randint(0, 2, src).astype(np.bool_)
    source_type = np.where(source_sel, "POINT", "GAUSSIAN")

    gauss_shape = rs.normal(size=(src, 3))
    uvw = rs.normal(size=(row, 3))
    lm = rs.normal(size=(src, 2)) * 1e-5
    flux = rs.normal(size=src)
    coeffs = rs.normal(size=(src, 2))
    log_poly = rs.randint(0, 2, src, dtype=np.bool_)
    flux[log_poly] = np.abs(flux[log_poly])
    coeffs[log_poly] = np.abs(coeffs[log_poly])
    freq = np.linspace(0.856e9, 2 * 0.856e9, chan)
    ref_freq = np.full(src, freq[freq.shape[0] // 2])

    # WSClean visibilities
    vis = wsclean_predict(
        uvw,
        lm,
        source_type,
        flux,
        coeffs,
        log_poly,
        ref_freq,
        gauss_shape,
        freq,
        nthreads,
    )

    # Compute it another way. Note the CASA coordinate convention
    # used by wsclean
    phase = phase_delay(lm, uvw, freq, convention="casa")
    spectrum = spectra(flux, coeffs, log_poly, ref_freq, freq)
    shape = gaussian(uvw, freq, gauss_shape)
    # point sources don't' contribute to the shape
    shape[source_sel] = 1.0
    np_vis = np.einsum("srf,srf,sf->rf", shape, phase, spectrum)[:, :, None]

    assert_almost_equal(np_vis, vis)

    # The serial and parallel kernels sum sources in the same order
    serial_vis = wsclean_predict(
        uvw, lm, source_type, flux, coeffs, log_poly, ref_freq, gauss_shape, freq
    )
    assert_array_equal(serial_vis, vis)


def reference_predict(
    uvw, lm, source_type, flux, coeffs, log_poly, ref_freq, gauss_shape, frequency
):
    """
    The kernel before vectorisation, transcribed to NumPy and run in float64.
    Returns the visibilities of shape ``(row, chan)``, the sum over
    sources of the magnitude of each source's contribution, which bounds
    the rounding error of the visibilities, and the smallest argument
    of a Gaussian's shape exponential.
    """
    uvw, lm, flux, coeffs, ref_freq, gauss_shape, frequency = (
        a.astype(np.float64)
        for a in (uvw, lm, flux, coeffs, ref_freq, gauss_shape, frequency)
    )
    spectrum = spectra(flux, coeffs, log_poly, ref_freq, frequency)

    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0))
    gauss_scale = np.sqrt(2.0) * np.pi / (fwhm * lightspeed)
    scaled_freq = frequency * gauss_scale

    u, v, w = (uvw[:, i, None] for i in range(3))
    vis = np.zeros((uvw.shape[0], frequency.shape[0]), np.complex128)
    magnitude = np.zeros(vis.shape, np.float64)
    min_shape_arg = 0.0

    for s in range(lm.shape[0]):
        l, m = lm[s]  # noqa: E741
        n = np.sqrt(1.0 - l * l - m * m) - 1.0
        real_phase = two_pi_over_c * (u * l + v * m + w * n)
        p = real_phase * frequency[None, :]
        amplitude = spectrum[s][None, :] * np.ones_like(p)

        if source_type[s] == "GAUSSIAN":
            emaj, emin, angle = gauss_shape[s]
            el = emaj * np.sin(angle)
            em = emaj * np.cos(angle)
            er = emin / (1.0 if emaj == 0.0 else emaj)
            fu1 = (u * em - v * el) * er * scaled_freq[None, :]
            fv1 = (u * el + v * em) * scaled_freq[None, :]
            shape_arg = -(fu1 * fu1 + fv1 * fv1)
            min_shape_arg = min(min_shape_arg, shape_arg.min())
            amplitude = amplitude * np.exp(shape_arg)

        vis += amplitude * (np.cos(p) + 1j * np.sin(p))
        magnitude += np.abs(amplitude)

    return vis, magnitude, min_shape_arg


def km_baseline_args(dtype, source_type, row=37, src=9, chan=141):
    """
    Kilometre baselines and wide-field sources, so phases reach about
    10⁴ radians, and Gaussians large enough that their shape term underflows.
    ``source_type`` is ``"POINT"``, ``"GAUSSIAN"`` or ``"MIXED"``.
    141 channels are two full blocks and a remainder, even with 64-byte vectors.
    """
    rs = np.random.RandomState(7)
    uvw = rs.uniform(-8e3, 8e3, size=(row, 3))
    lm = rs.uniform(-0.05, 0.05, size=(src, 2))
    flux = rs.uniform(0.1, 2.0, size=src)
    coeffs = rs.normal(scale=0.5, size=(src, 2))
    log_poly = rs.randint(0, 2, src, dtype=np.bool_)
    coeffs[log_poly] = np.abs(coeffs[log_poly])
    freq = np.linspace(0.856e9, 2 * 0.856e9, chan)
    ref_freq = np.full(src, freq[chan // 2])

    # Alternate small Gaussians, which are resolved on some baselines,
    # with large ones whose exp argument is far below -745 on long baselines
    emaj = np.where(np.arange(src) % 2 == 0, 1e-5, 1e-2) * rs.uniform(0.5, 1.5, src)
    gauss_shape = np.stack(
        [emaj, emaj * rs.uniform(0.2, 1.0, src), rs.uniform(0, np.pi, src)], axis=1
    )
    if source_type == "MIXED":
        source_type = np.where(np.arange(src) % 3 == 0, "POINT", "GAUSSIAN")
    else:
        source_type = np.full(src, source_type)

    return (
        uvw.astype(dtype),
        lm.astype(dtype),
        source_type,
        flux.astype(dtype),
        coeffs.astype(dtype),
        log_poly,
        ref_freq.astype(dtype),
        gauss_shape.astype(dtype),
        freq.astype(dtype),
    )


# Tolerance on the visibility error, relative to the sum over sources
# of the magnitude of each source's contribution
REFERENCE_RTOL = {np.float32: 1e-5, np.float64: 1e-10}


@nthreads_parametrization
@pytest.mark.parametrize("source_type", ["POINT", "GAUSSIAN", "MIXED"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wsclean_predict_matches_float64_reference(
    dtype, source_type, nthreads, restore_num_threads
):
    args = km_baseline_args(dtype, source_type)
    ref_vis, magnitude, min_shape_arg = reference_predict(*args)
    vis = wsclean_predict(*args, nthreads=nthreads)

    assert vis.dtype == np.result_type(dtype, np.complex64)
    assert vis.shape == ref_vis.shape + (1,)

    error = np.abs(vis[:, :, 0] - ref_vis)
    assert np.all(error <= REFERENCE_RTOL[dtype] * magnitude)

    # Serial and parallel agree exactly, in full blocks and the remainder
    assert_array_equal(wsclean_predict(*args), vis)

    if source_type != "POINT":
        # Some shape terms are far below the smallest subnormal
        assert min_shape_arg < -1e4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wsclean_predict_large_gaussian_underflows_to_zero(dtype):
    """A Gaussian's shape exponent far below -745 gives exactly 0"""
    uvw, lm, _, flux, coeffs, log_poly, ref_freq, gauss_shape, freq = km_baseline_args(
        dtype, "GAUSSIAN", src=1
    )
    gauss_shape[0] = (1e-2, 5e-3, 0.3)
    # A metre-scale baseline, which resolves the Gaussian without underflow
    uvw[0] = (1.0, -2.0, 0.5)
    source_type = np.array(["GAUSSIAN"])
    args = (uvw, lm, source_type, flux, coeffs, log_poly, ref_freq, gauss_shape, freq)

    ref_vis, _, _ = reference_predict(*args)
    vis = wsclean_predict(*args)[:, :, 0]

    underflows = ref_vis == 0.0
    assert np.any(underflows) and not np.all(underflows)
    assert_array_equal(vis[underflows], 0.0)


def entry_configurations():
    """The configurations the numba entry has been compiled for"""
    return [
        (sig[-1].literal_value, cres)
        for sig, cres in wsclean_predict_entry.overloads.items()
    ]


@nthreads_parametrization
def test_wsclean_predict_is_cacheable(nthreads, restore_num_threads):
    """Both the serial and the parallel kernels can be cached"""
    wsclean_predict(*predict_args(), nthreads=nthreads)

    parallel = nthreads > 1
    compiled = [cres for c, cres in entry_configurations() if c.parallel == parallel]

    assert len(compiled) > 0
    assert not any(cres.library.has_dynamic_globals for cres in compiled)


def test_wsclean_predict_explicit_host():
    host = HostDescription(simd_bytes=16, l1d=16384, l2=131072)
    vis = wsclean_predict(*predict_args(), host=host)

    assert any(c.host == host for c, _ in entry_configurations())
    assert_array_equal(wsclean_predict(*predict_args()), vis)


@requires_two_threads
def test_wsclean_predict_restores_num_threads(restore_num_threads):
    args = predict_args()

    # Differs from the number of threads requested from the kernel
    numba.set_num_threads(1)
    vis = wsclean_predict(*args, nthreads=2)
    assert numba.get_num_threads() == 1

    assert_array_equal(wsclean_predict(*args), vis)


@pytest.mark.parametrize("nthreads", [0, -1, numba.config.NUMBA_NUM_THREADS + 1])
def test_wsclean_predict_invalid_nthreads(nthreads, restore_num_threads):
    expected_nthreads = numba.get_num_threads()

    with pytest.raises(ValueError, match="at least 1|more than NUMBA_NUM_THREADS"):
        wsclean_predict(*predict_args(), nthreads=nthreads)

    assert numba.get_num_threads() == expected_nthreads


@nthreads_parametrization
def test_wsclean_predict_invalid_source_type(nthreads, restore_num_threads):
    uvw, lm, source_type, *other_args = predict_args()
    source_type[source_type.shape[0] // 2] = "DISK"
    expected_nthreads = numba.get_num_threads()

    with pytest.raises(ValueError, match="source_type"):
        wsclean_predict(uvw, lm, source_type, *other_args, nthreads=nthreads)

    assert numba.get_num_threads() == expected_nthreads


@nthreads_parametrization
@chunk_parametrization
def test_dask_wsclean_predict(chunks, nthreads, restore_num_threads):
    da = pytest.importorskip("dask.array")

    from africanus.rime.dask_predict import wsclean_predict as dask_wsclean_predict

    row = sum(chunks["rows"])
    src = sum(chunks["source"])
    chan = sum(chunks["channels"])

    rs = np.random.RandomState(42)
    source_sel = rs.randint(0, 2, src).astype(np.bool_)
    source_type = np.where(source_sel, "POINT", "GAUSSIAN")

    gauss_shape = rs.normal(size=(src, 3))

    uvw = rs.normal(size=(row, 3))
    lm = rs.normal(size=(src, 2)) * 1e-5
    flux = rs.normal(size=src)
    coeffs = rs.normal(size=(src, 2))
    log_poly = rs.randint(0, 2, src, dtype=np.bool_)
    flux[log_poly] = np.abs(flux[log_poly])
    coeffs[log_poly] = np.abs(coeffs[log_poly])
    freq = np.linspace(0.856e9, 2 * 0.856e9, chan)
    ref_freq = np.full(src, freq[freq.shape[0] // 2])

    da_uvw = da.from_array(uvw, chunks=(chunks["rows"], 3))
    da_lm = da.from_array(lm, chunks=(chunks["source"], 2))
    da_source_type = da.from_array(source_type, chunks=chunks["source"])
    da_gauss_shape = da.from_array(gauss_shape, chunks=(chunks["source"], 3))
    da_flux = da.from_array(flux, chunks=chunks["source"])
    da_coeffs = da.from_array(coeffs, chunks=(chunks["source"], 2))
    da_log_poly = da.from_array(log_poly, chunks=chunks["source"])
    da_ref_freq = da.from_array(ref_freq, chunks=chunks["source"])
    da_freq = da.from_array(freq)

    vis = wsclean_predict(
        uvw, lm, source_type, flux, coeffs, log_poly, ref_freq, gauss_shape, freq
    )
    da_vis = dask_wsclean_predict(
        da_uvw,
        da_lm,
        da_source_type,
        da_flux,
        da_coeffs,
        da_log_poly,
        da_ref_freq,
        da_gauss_shape,
        da_freq,
        nthreads=nthreads,
    )

    # The default threaded scheduler calls the kernel from multiple threads.
    # This is always safe for the serial kernel, but the parallel kernel
    # would need a thread-safe numba threading layer.
    scheduler = "threads" if nthreads == 1 else "sync"
    expected_nthreads = numba.get_num_threads()
    assert_almost_equal(vis, da_vis.compute(scheduler=scheduler))
    assert numba.get_num_threads() == expected_nthreads


def test_dask_wsclean_predict_explicit_host():
    da = pytest.importorskip("dask.array")

    from africanus.rime.dask_predict import wsclean_predict as dask_wsclean_predict

    host = HostDescription(simd_bytes=16, l1d=8192, l2=65536)
    args = predict_args()
    da_args = [da.from_array(a, chunks=4) for a in args]
    da_vis = dask_wsclean_predict(*da_args, host=host)

    assert_almost_equal(wsclean_predict(*args), da_vis.compute(scheduler="sync"))
    assert any(c.host == host for c, _ in entry_configurations())
