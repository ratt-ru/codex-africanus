.. highlight:: shell

============
Contributing
============

Contributions are welcome, and they are greatly appreciated! Every little bit
helps, and credit will always be given.

You can contribute in many ways:

Types of Contributions
----------------------

Report Bugs
~~~~~~~~~~~

Report bugs at https://github.com/ska-sa/codex-africanus/issues.

If you are reporting a bug, please include:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

Fix Bugs
~~~~~~~~

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help
wanted" is open to whoever wants to implement it.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Anything tagged with "enhancement"
and "help wanted" is open to whoever wants to implement it.

Write Documentation
~~~~~~~~~~~~~~~~~~~

Codex Africanus could always use more documentation, whether as part of the
official Codex Africanus docs, in docstrings, or even on the web in blog posts,
articles, and such.

Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue at https://github.com/ska-sa/codex-africanus/issues.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
* Remember that this is a volunteer-driven project, and that contributions
  are welcome :)

Get Started!
------------

Ready to contribute? Here's how to set up `codex-africanus` for local development.

1. Fork the `codex-africanus` repo on GitHub.
2. Clone your fork locally::

    $ git clone git@github.com:your_name_here/codex-africanus.git

3. Install `uv <https://docs.astral.sh/uv/>`_, then install your local copy
   and its development tools into a virtual environment::

    $ cd codex-africanus
    $ uv sync

   Add ``--extra complete`` to also install the optional backends.

4. Install the pre-commit hooks::

    $ uv run pre-commit install

5. Create a branch for local development::

    $ git checkout -b name-of-your-bugfix-or-feature

   Now you can make your changes locally.

6. When you're done making changes, check that your changes
   pass the test cases, fixup your PEP8 compliance,
   and check for any code style issues:

    $ uv run pytest -vvv africanus
    $ uv run pre-commit run -a

7. Commit your changes and push your branch to GitHub::

    $ git add .
    $ git commit -m "Your detailed description of your changes."
    $ git push origin name-of-your-bugfix-or-feature

8. Submit a pull request through the GitHub website.

Pull Request Guidelines
-----------------------

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, the docs should be updated. Put
   your new functionality into a function with a docstring, and add the
   feature to the list in HISTORY.rst.
3. The pull request should work for Python 3.10 and above.

Tips
----

To run the tests::

$ uv run pytest -vvv africanus/

To build the docs::

$ uv run --group doc make -C docs html


Deploying
---------

A reminder for the maintainers on how to deploy.

1. Update HISTORY.rst with the intended release number Z.Y.X and commit to git.

2. Bump the version number with tbump. This creates a new git commit
   and a tag Z.Y.X for the release, and pushes both::

       $ uv run tbump Z.Y.X

3. GitHub Actions deploys the tagged release to PyPI
   if the automated tests pass.
