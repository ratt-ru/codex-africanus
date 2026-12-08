# -*- coding: utf-8 -*-

from dataclasses import dataclass

import numpy as np
from numba import prange
from rarg_numba_patterns import (
    Datum,
    KernelConfiguration,
    configuration,
    detect_host,
    exp,
    sincos,
    stack_zeros,
    threads,
)

from africanus.constants import c as lightspeed
from africanus.util.docs import DocstringTemplate
from africanus.util.numba import JIT_OPTIONS, overload, njit
from africanus.model.wsclean.spec_model import spectra


@dataclass(frozen=True)
class WscleanPredictConfiguration(KernelConfiguration):
    """Compile-time configuration of the wsclean predict kernel"""


# Vectors per block of channels
BLOCK_VECTORS = 8

TWO_PI = 2.0 * np.pi
INV_LIGHTSPEED = 1.0 / lightspeed


@njit(**JIT_OPTIONS)
def _source_terms(nsrc, lm, source_type, gauss_shape):
    """
    Computes the per-source terms that depend on neither row nor channel,
    in float64, and checks the source types.
    """
    l = np.empty(nsrc, np.float64)  # noqa: E741
    m = np.empty(nsrc, np.float64)
    n = np.empty(nsrc, np.float64)
    is_gauss = np.empty(nsrc, np.bool_)

    # Gaussian l-projection, m-projection and ratio.
    el = np.zeros(nsrc, np.float64)
    em = np.zeros(nsrc, np.float64)
    er = np.zeros(nsrc, np.float64)

    for s in range(nsrc):
        l[s] = lm[s, 0]
        m[s] = lm[s, 1]
        n[s] = np.sqrt(1.0 - l[s] * l[s] - m[s] * m[s]) - 1.0

        if source_type[s] == "POINT":
            is_gauss[s] = False
        elif source_type[s] == "GAUSSIAN":
            is_gauss[s] = True
            emaj = np.float64(gauss_shape[s, 0])
            emin = np.float64(gauss_shape[s, 1])
            angle = np.float64(gauss_shape[s, 2])

            # Convert to l-projection, m-projection, ratio
            el[s] = emaj * np.sin(angle)
            em[s] = emaj * np.cos(angle)
            er[s] = emin / (1.0 if emaj == 0.0 else emaj)
        else:
            raise ValueError("source_type must be POINT or GAUSSIAN")

    return l, m, n, is_gauss, el, em, er


@njit(**JIT_OPTIONS)
def _scaled_frequency_squared(frequency):
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0))
    fwhminv = 1.0 / fwhm
    gauss_scale = fwhminv * np.sqrt(2.0) * np.pi / lightspeed

    scaled_freq = frequency * gauss_scale
    return scaled_freq * scaled_freq


@njit(inline="always", **JIT_OPTIONS)
def _predict_block(
    r, nblock, f0, u, v, w, l, m, n, is_gauss, el, em, er, frequency, scaled_freq_sq, spectrum,
    re, im, vis
):  # fmt: skip
    """
    Predicts channels ``[f0, f0 + nblock)`` of ``vis[r]`` from all sources.
    Sums the sources in ``re[:nblock]`` and ``im[:nblock]``, which must be zero.
    Inlined, so that ``nblock`` is a compile-time constant for full blocks.
    """
    for s in range(l.shape[0]):
        # Phase in turns per Hz
        turns = (u * l[s] + v * m[s] + w * n[s]) * INV_LIGHTSPEED

        # One branch-free channel loop per source type. The phase is
        # reduced to [-pi, pi] in turns, before sincos.
        if is_gauss[s]:
            # Gaussian shape exponent per squared scaled frequency
            u1 = (u * em[s] - v * el[s]) * er[s]
            v1 = u * el[s] + v * em[s]
            shape_scale = u1 * u1 + v1 * v1

            for c in range(nblock):
                f = f0 + c
                t = turns * frequency[f]
                sin, cos = sincos(TWO_PI * (t - np.rint(t)))
                amplitude = spectrum[s, f] * exp(-shape_scale * scaled_freq_sq[f])
                re[c] += cos * amplitude
                im[c] += sin * amplitude
        else:
            for c in range(nblock):
                f = f0 + c
                t = turns * frequency[f]
                sin, cos = sincos(TWO_PI * (t - np.rint(t)))
                amplitude = spectrum[s, f]
                re[c] += cos * amplitude
                im[c] += sin * amplitude

    # Interleave real and imaginary parts once for all sources
    for c in range(nblock):
        vis[r, f0 + c, 0] = re[c] + im[c] * 1j


def _predict_row(
    r,
    uvw,
    l,
    m,
    n,
    is_gauss,
    el,
    em,
    er,
    frequency,
    scaled_freq_sq,
    spectrum,
    vis,
    config,
):
    raise NotImplementedError


@overload(_predict_row, jit_options=JIT_OPTIONS, prefer_literal=True)
def nb_predict_row(
    r,
    uvw,
    l,
    m,
    n,
    is_gauss,
    el,
    em,
    er,
    frequency,
    scaled_freq_sq,
    spectrum,
    vis,
    config,
):
    host = configuration(config, WscleanPredictConfiguration).host

    # Lanes of float64, deliberately: the phase, shape and sums are float64
    # whatever the output dtype
    ALIGN = host.simd_bytes
    LANES = max(1, host.simd_bytes // np.dtype(np.float64).itemsize)
    BLOCK = BLOCK_VECTORS * LANES

    def impl(
        r,
        uvw,
        l,
        m,
        n,
        is_gauss,
        el,
        em,
        er,
        frequency,
        scaled_freq_sq,
        spectrum,
        vis,
        config,
    ):
        """Predicts ``vis[r]`` from all sources, a block of channels at a time"""
        nchan = frequency.shape[0]

        u = np.float64(uvw[r, 0])
        v = np.float64(uvw[r, 1])
        w = np.float64(uvw[r, 2])

        # Full blocks have the constant trip count BLOCK, which lets LLVM
        # optimise their loops further than a runtime one. The shorter
        # remainder has its own call.
        nchan_full = nchan - nchan % BLOCK
        for f0 in range(0, nchan_full, BLOCK):
            re = stack_zeros(BLOCK, np.float64, ALIGN)
            im = stack_zeros(BLOCK, np.float64, ALIGN)
            _predict_block(
                r, BLOCK, f0, u, v, w, l, m, n, is_gauss, el, em, er,
                frequency, scaled_freq_sq, spectrum, re, im, vis
            )  # fmt: skip
        if nchan_full < nchan:
            re = stack_zeros(BLOCK, np.float64, ALIGN)
            im = stack_zeros(BLOCK, np.float64, ALIGN)
            _predict_block(
                r, nchan - nchan_full, nchan_full, u, v, w, l, m, n, is_gauss, el, em, er,
                frequency, scaled_freq_sq, spectrum, re, im, vis
            )  # fmt: skip

    return impl


def wsclean_predict(
    uvw,
    lm,
    source_type,
    flux,
    coeffs,
    log_poly,
    ref_freq,
    gauss_shape,
    frequency,
    nthreads=1,
    host=None,
):
    dtype = np.result_type(
        np.complex64, *(a.dtype for a in (uvw, lm, flux, coeffs, ref_freq, frequency))
    )
    spectrum = spectra(flux, coeffs, log_poly, ref_freq, frequency)

    return predict_from_spectrum(
        uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, nthreads, host
    )


def predict_from_spectrum(
    uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, nthreads, host
):
    """
    Predicts visibilities from source spectra on ``nthreads`` threads.
    Detects the host if ``host`` is None, so call this where the kernel runs.
    """
    with threads(nthreads):
        config = WscleanPredictConfiguration(
            parallel=nthreads not in (None, 1), host=host or detect_host()
        )
        return wsclean_predict_main(
            uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, Datum(config)
        )


@njit(**JIT_OPTIONS)
def wsclean_predict_main(
    uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, config
):
    return wsclean_predict_impl(
        uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, config
    )


def wsclean_predict_impl(
    uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, config
):
    raise NotImplementedError


def _predict_rows_parallel(
    uvw, l, m, n, is_gauss, el, em, er, frequency, scaled_freq_sq, spectrum, vis, config
):
    raise NotImplementedError


@overload(wsclean_predict_impl, jit_options=JIT_OPTIONS, prefer_literal=True)
def nb_wsclean_predict_impl(
    uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, config
):
    parallel = configuration(config, WscleanPredictConfiguration).parallel

    def impl(uvw, lm, source_type, gauss_shape, frequency, spectrum, dtype, config):
        nrow = uvw.shape[0]
        nchan = frequency.shape[0]
        ncorr = 1

        nsrc = spectrum.shape[0]

        l, m, n, is_gauss, el, em, er = _source_terms(
            nsrc, lm, source_type, gauss_shape
        )
        frequency64 = frequency.astype(np.float64)
        scaled_freq_sq = _scaled_frequency_squared(frequency64)
        spectrum64 = spectrum.astype(np.float64)

        vis = np.empty((nrow, nchan, ncorr), dtype=dtype)
        args = (l, m, n, is_gauss, el, em, er, frequency64, scaled_freq_sq, spectrum64)

        if parallel:
            _predict_rows_parallel(uvw, *args, vis, config)
        else:
            for r in range(nrow):
                _predict_row(r, uvw, *args, vis, config)

        return vis

    return impl


# Not inlined, so that it is compiled in parallel mode
# even though it is called from a serial function
@overload(_predict_rows_parallel, jit_options={**JIT_OPTIONS, "parallel": True})
def nb_predict_rows_parallel(
    uvw, l, m, n, is_gauss, el, em, er, frequency, scaled_freq_sq, spectrum, vis, config
):
    def impl(
        uvw,
        l,
        m,
        n,
        is_gauss,
        el,
        em,
        er,
        frequency,
        scaled_freq_sq,
        spectrum,
        vis,
        config,
    ):
        # Each row only writes to vis[r], so rows can be predicted independently
        for r in prange(uvw.shape[0]):
            _predict_row(
                r, uvw, l, m, n, is_gauss, el, em, er, frequency, scaled_freq_sq, spectrum, vis,
                config
            )  # fmt: skip

    return impl


WSCLEAN_PREDICT_DOCS = DocstringTemplate(
    """
    Predict visibilities from a `WSClean sky model
    <https://sourceforge.net/p/wsclean/wiki/ComponentList/>`_.

    Parameters
    ----------
    uvw : $(array_type)
        UVW coordinates of shape :code:`(row, 3)`
    lm : $(array_type)
        Source LM coordinates of shape :code:`(source, 2)`, in radians.
        Derived from the ``Ra`` and ``Dec`` fields.
    source_type : $(array_type)
        Strings defining the source type of shape :code:`(source,)`.
        Should be either ``"POINT"`` or ``"GAUSSIAN"``.
        Contains the ``Type`` field.
    flux : $(array_type)
        Source flux of shape :code:`(source,)`.
        Contains the ``I`` field.
    coeffs : $(array_type)
        Source Polynomial coefficients of shape :code:`(source, coeffs)`.
        Contains the ``SpectralIndex`` field.
    log_poly : $(array_type)
        Source polynomial type of shape :code:`(source,)`.
        If True, logarithmic polynomials are used.
        If False, standard polynomials are used.
        Contains the ``LogarithmicSI`` field.
    ref_freq : $(array_type)
        Source Reference frequency of shape :code:`(source,)`.
        Contains the ``ReferenceFrequency`` field.
    gauss_shape : $(array_type)
        Gaussian shape parameters of shape :code:`(source, 3)`
        used when the corresponding ``source_type`` is ``"GAUSSIAN"``.
        The 3 components should contain the ``MajorAxis``, ``MinorAxis``
        and ``Orientation`` fields in radians, respectively.
    frequency : $(array_type)
        Frequency of shape :code:`(chan,)`.
    nthreads : int, optional
        Number of numba threads over which the prediction of rows
        is parallelised. Defaults to 1, which runs a serial kernel.
        Must be between 1 and :code:`numba.config.NUMBA_NUM_THREADS`.
    host : :class:`rarg_numba_patterns.HostDescription`, optional
        Description of the CPU the kernel is compiled for.
        Defaults to the CPU that runs the prediction,
        as described by :func:`rarg_numba_patterns.detect_host`.

    Returns
    -------
    visibilities : $(array_type)
        Complex visibilities of shape :code:`(row, chan, 1)`

    Notes
    -----
    * The phase, Gaussian shape and sum over sources are computed in
      float64 whatever the input precision, so that phases stay accurate
      on long baselines, and rounded to the output precision at the end.
    * If ``nthreads`` is greater than 1, the numba thread count of the
      calling thread is set to ``nthreads`` for the duration of the
      prediction and restored to its previous value afterwards.
    * Calling this function with ``nthreads`` greater than 1 from multiple
      threads at the same time, for example from a multi-threaded dask
      scheduler or worker, uses ``nthreads`` threads for each calling thread.
      It also requires a thread-safe
      `numba threading layer
      <https://numba.readthedocs.io/en/stable/user/threading-layer.html>`_
      such as ``tbb`` or ``omp``, as the ``workqueue`` layer terminates the
      process on concurrent access.
"""
)

wsclean_predict.__doc__ = WSCLEAN_PREDICT_DOCS.substitute(
    array_type=":class:`numpy.ndarray`"
)
