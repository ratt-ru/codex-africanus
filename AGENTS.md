# codex-africanus: Radio Astronomy Building Blocks

[ratt-ru/codex-africanus](https://github.com/ratt-ru/codex-africanus) is a
library of radio astronomy algorithms: RIME prediction, averaging, gridding,
calibration, coordinate transforms, deconvolution and more. Each subpackage of
[`africanus/`](africanus) implements its algorithms as numba kernels over
numpy arrays. Many also provide a dask wrapper (`dask.py`), and some provide
CUDA (cupy) or JAX variants.

Optional backends sit behind `requires_optional` in
[`africanus/util/requirements.py`](africanus/util/requirements.py). Tests that
need a missing optional package are skipped, not failed, so run the suite with
`--extra complete` to exercise them.

## Tooling

This package is managed by `uv`. The default `dev` group holds the test and
development tools, and the `doc` group holds the Sphinx dependencies.

- Install: `uv sync`, or `uv sync --extra complete` for the optional backends
- Test: `uv run pytest -vvv africanus`. Set `NUMBA_NRT_STATS=1`, as CI does,
  to check that numba kernels free every allocation they make.
- Pre-commit hooks (ruff) gate commits; run them before proposing a change as
  done: `uv run pre-commit run -a`
- Docs: Sphinx, source in [`docs/`](docs), hosted on ReadTheDocs. Build with
  `uv run --group doc make -C docs html`. Document new API in one of the
  `docs/*-api.rst` files.
- Versioning: tbump (never hand-edit version strings): `uv run tbump <new-version>`

Add an entry to [`HISTORY.rst`](HISTORY.rst), under the unreleased `X.Y.Z`
heading, for every PR.
