- [ ] Tests added / passed

  ```bash
  $ uv run pytest -v -s africanus
  ```

  If the pre-commit tests fail, install and
  run the pre-commit hooks:

  ```bash
  $ uv run pre-commit install
  $ uv run pre-commit run -a
  ```

- [ ] Fully documented, including `HISTORY.rst` for all changes
      and one of the `docs/*-api.rst` files for new API

  To build the docs locally:

  ```bash
  $ uv run --group doc make -C docs html
  ```
