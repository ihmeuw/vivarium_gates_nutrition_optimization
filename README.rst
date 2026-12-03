===============================
vivarium_gates_nutrition_optimization
===============================

Research repository for the vivarium_gates_nutrition_optimization project.

.. contents::
   :depth: 1

Installation
------------

The project environment is a ``.venv`` directory in your checkout, built by
`uv <https://docs.astral.sh/uv/>`_ from the committed ``uv.lock``.
Every checkout and worktree gets its own ``.venv``, with exactly the versions in
the lock. Install uv once::

  :~$ curl -LsSf https://astral.sh/uv/0.13.6/install.sh | sh

Clone the repository, build the environment, and activate it::

  :~$ git clone https://github.com/ihmeuw/vivarium_gates_nutrition_optimization.git
  :~$ cd vivarium_gates_nutrition_optimization
  :~$ make build-env
  :~$ source .venv/bin/activate

``make build-env`` builds or updates ``.venv`` from ``uv.lock``
(``uv sync --locked``). Run it again whenever you switch branches or pull.
When nothing has changed it takes about a second. Pass ``force=yes`` to
reinstall every package. Pass ``extras=<extra,...>`` to install only those extras
from ``pyproject.toml``, for example ``extras=test,lint``. A plain
``make build-env`` goes back to the full environment. To deactivate the
environment, run ``deactivate``.

``make build-env`` installs packages from the IHME artifactory, so it needs the
VPN or the cluster.

This repo does not use conda. ``make build-env`` stops if a named conda
environment is active, and warns if conda's ``base`` environment is active.
Run ``conda deactivate`` before you activate ``.venv``. To stop ``base`` from
starting with every shell, run ``conda config --set auto_activate_base false``.

We do not support ``uv run`` for this repository, and it may behave in ways
you do not expect. For example, a plain ``uv run`` updates ``uv.lock`` when it
does not match ``pyproject.toml``, where ``make build-env`` stops.

``make`` targets (``make lint``, ``make test-all``, ...) run in ``.venv``
whether or not it is active.

To change dependencies, edit ``pyproject.toml``, run ``make lock-versions``,
and commit ``uv.lock``. ``make upgrade-versions`` moves every locked version
to the newest that fits ``pyproject.toml``. ``make upgrade-versions package=<name>``
moves just one. If ``make build-env`` says the lockfile needs to be updated,
run ``make lock-versions`` and commit ``uv.lock``.

**Testing an unreleased framework change.** On a branch, point the package at a
git commit in the ``[tool.uv.sources]`` table of ``pyproject.toml``, then run
``make lock-versions`` and ``make build-env``::

  [tool.uv.sources]
  vivarium-public-health = { git = "https://github.com/ihmeuw/vivarium-suite.git", rev = "<commit>", subdirectory = "libs/public-health" }

Such a source must never reach main, and a check fails any pull request into main
that has a git or path source. Before merging, release the framework change,
require that release in ``[project] dependencies``, delete the source, and run
``make lock-versions`` again.

**Moving an existing checkout to uv.** Older checkouts have a ``.venv``
directory that holds venv overlays on the shared environment
(``.venv/vivarium_gates_nutrition_optimization*``). uv cannot use it, and
``make build-env`` stops and prints the command to remove it::

  :~$ rm -rf .venv
  :~$ make build-env

If you used the old ``-l`` option of ``environment.sh``, it left Git LFS hooks
in ``.git/hooks``. This repo tracks no files in Git LFS, so remove them. To
list them, run ``grep -l git-lfs "$(git rev-parse --git-path hooks)"/*``.
The old conda environment is no longer used. Remove it with::

  :~$ conda env remove -n vivarium_gates_nutrition_optimization

Supported Python versions: 3.11

uv installs the Python version in ``.python-version``, so you do not need
Python installed yourself.

The ``(vivarium-gates-nutrition-optimization)`` that precedes your shell prompt
will probably show up by default, though it may not. It's just a visual reminder
that you are installing and running things in an isolated programming environment
so it doesn't conflict with other source code and libraries on your system.


Usage
-----

You'll find six directories inside the main
``src/vivarium_gates_nutrition_optimization`` package directory:

- ``artifacts``

  This directory contains all input data used to run the simulations.
  You can open these files and examine the input data using the vivarium
  artifact tools.  A tutorial can be found at https://vivarium.readthedocs.io/en/latest/tutorials/artifact.html#reading-data

- ``components``

  This directory is for Python modules containing custom components for
  the vivarium_gates_nutrition_optimization project. You should work with the
  engineering staff to help scope out what you need and get them built.

- ``data``

  If you have **small scale** external data for use in your sim, it can live here.
  This is almost certainly not the right place for data, so make sure there's not
  a better place to put it first.

- ``model_specifications``

  This directory should hold all model specifications and branch files
  associated with the project.

- ``tools``

  This directory hold Python files used to run scripts used to prepare input
  data or process outputs.

Running Simulations
-------------------

You can run your simulation from the command line. 
With ``.venv`` active, you can run with, e.g.::

   (vivarium-gates-nutrition-optimization) :~$ simulate run -vvv /<REPO_INSTALLATION_DIRECTORY>/vivarium_gates_nutrition_optimization/src/vivarium_gates_nutrition_optimization/model_specifications/model_spec.yaml -o /FILE/PATH/TO/SAVE/RESULTS -i src/vivarium_gates_nutrition_optimization/artifacts/<COUNTRY_TO_RUN_IN>.hdf

The simulation will run in one location at a time, enter the country you wish to 
run the simulation for in your call. Currently Ethiopia, Nigeria, and Paksitan are supported. 
The country name should be in lower case, for example 'ethiopia' or 'nigeria'.  

The ``-vvv`` flag will log verbosely, so you will get log messages every time
step. For more ways to run simulations, see the tutorials at
https://vivarium.readthedocs.io/en/latest/tutorials/running_a_simulation/index.html
and https://vivarium.readthedocs.io/en/latest/tutorials/exploration.html
