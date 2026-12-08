# Installation

Usage of AFMSlicer and the Napari plugin require installation and usage of a [Python Virtual
Environment](https://realpython.com/python-virtual-environments-a-primer). This page details how to setup a
[Python](https://python.org) virtual environment using [uv](https://docs.astral.sh/uv) and how to install AFMSlicer and
the Napari plugin within this virtual environment using either stable releases to [PyPI][pypi] or installing development
versions from GitHub.

## Virtual Environment

We recommend using [uv](https://docs.astral.sh/uv) to install and manage your virtual environments but you do not have
to. Other options such [virtualenvwrapper](https://virtualenvwrapper.readthedocs.io/en/latest) and
[MiniForge][miniforge] also allow you to create and manage virtual environments but
are not covered here.

### Install `uv`

[uv](https://docs.astral.sh/uv) has excellent [instructions](https://docs.astral.sh/uv/getting-started/installation) on
how to install the software on different operating systems.

### Create a project folder

You need somewhere to undertake the work of processing images with AFMSlicer. There are two strategies that could be
employed here...

- Create a single directory for installing AFMSlicer virtual environment and have nested directories for each
  project/set of images.
- Create a virtual environment in each directory of images you wish to process.

The following instructions assume the former approach and that the directory is called `AFMSlicer` and is located under
the users home directory `work/`

### Create a Virtual Environment

To create a virtual environment you should create a directory for undertaking your work, change directory into it and
then us `uv venv --python 3.11`.

**NB** Because of a performance regression in one of [TopoStats][topostats] dependencies, the package
[Topoly][topolyissue], TopoStats only supports Python 3.10 and 3.11. The TopoStats developers are aware and are hoping
this will be resolved in the near future. In the mean time you have to explicitly create

=== "Linux"

    ```shell
    cd ~/work/
    mkdir AFMSlicer
    cd AFMSlicer
    uv venv --python 3.11
    ```

=== "Windows"

    ``` shell
    cd Work
    mkdir AFMSlicer
    cd AFMSlicer
    uv venv --python 3.11
    ```

### Activate Virtual Environment

You can now activate the environment and check that your are using the `python` binary from that environment.

<!-- markdownlint-disable MD046 -->
=== "Linux/OSX"

    ```shell
    source .venv/bin/activate
    which python
    python --version
    ```
    You should see output similar to the following although the first line will depend on your operating system and the path
    where you created the `afm_slicing` programme.

    ```shell
    /home/user/work/AFMSlicer
    Python 3.11.13
    ```

    !!! tip "`direnv`"

        GNU/Linux and OSX users may want to consider using [dirnev](https://direnv.net) to automate activation of virtual
        environments on navigation to the `AFMSlicer` directory. Add the following to `.envrc` to activate the environment
        from within the `AFMSlicer` directory and grant `direnv` the ability to be activated in this directory.

        ```shell
        echo "#!/bin/bash\nsource .venv/bin/activate" > .envrc
        direnv allow
        ```
=== "Windows"

    ``` shell
    .venv\Scripts\activate
    where python
    python --version
    ```

    You should see output similar to the following although the first line will depend on your operating system and the
    path where you created the `afm_slicing` programme.

    ```shell
    c:\work\AFMSlicer
    Python 3.11.13
    ```

    !!! warning "PowerShell"

        If you are using PowerShell you should use the `Get-Command python` or `where.exe python` instead of `where
        python`

<!-- markdownlint-disable MD046 -->

## Installing AFMSlicer/Napari plugin

You now have the choice of whether to install a stable released version from the [Python Package Index](#pypi) or
install a [development](#development) version from GitHub.

### PyPI

You can install both AFMSlicer and the Napari plugin from the [Python Package Index (PyPI)][pypi] within the virtual
environment using the following command.

<!-- markdownlint-disable MD046 -->
=== "Linux/OSX"

    ``` shell
    cd ~/work/AFMSlicer
    source .venv/bin/activate        # Activate the virtual environment
    uv pip install napari-afmslicer  # napari-afmslicer will pull in afmslicer
    uv pip install afmslicer         # just install afmslicer
    ```

=== "Windows"

    ```
    cd c:\work\AFMSlicer
    .venv\Scripts\activate           # Activate the virtual environment
    uv pip install napari-afmslicer  # napari-afmslicer will pull in afmslicer
    uv pip install afmslicer         # just install afmslicer
    ```
<!-- markdownlint-disable MD046 -->

You can now proceed with [using](usage/index.md) AFMSlicer.

### Development

AFMSlicer is in continual development and as such can be installed from the GitHub repository along with the
development versions of its dependency [TopoStats][topostats]. The steps involved in installing the development version
are slightly more involved but are described below and require that you install and use [uv][uvdocs] to set things up
(see above for a brief overview).

<!-- markdownlint-disable MD046 -->
!!! warning "Git"

    If you are using Windows it is possible that you won't have Git installed and will have to install it yourself. A
    installed can be downloaded from [here](https://git-scm.com/install/windows) and selecting the default options
    highlighted during the install phase will be sufficient. **NB** After installation has completed you may have to
    restart PowerShell for the `git` command to be available.

    This is not usually a problem under GNU/Linux or OSX which typically have Git bundled already. If however `git` is
    not available install it using your systems package manager.
<!-- markdownlint-enable MD046 -->

#### Cloning Repositories

The following repositories need cloning.

- [AFMSlicer repository](https://github.com/AFM-SPM/AFMSlicer).
- [napari-afmslicer repository](https://github.com/AFM-SPM/napari-afmslicer)

You can use the following commands to clone these.

<!-- markdownlint-disable MD046 -->
```shell
mkdir -p ~/work/AFMSlicer
cd ~/work/AFMSlicer
git clone https://github.com/AFM-SPM/AFMSlicer.git
git clone https://github.com/AFM-SPM/napari-afmslicer.git

```
<!-- markdownlint-enable MD046 -->

<!-- markdownlint-disable MD046 -->
<!-- !!! note "TopoStats" -->

<!--     Unfortunately the TopoStats repository is large and will take a while to clone. -->
<!-- markdownlint-enable MD046 -->

### Create a virtual environment and install packages

If you haven't already create a virtual environment using `uv` and activate it (see above). Whether you are using just
`AFMSlicer` at the [Command Line Interface](usage/cli.md) or the [Napari Graphical User
Interface](usage/napari.md) you should create the virtual environment in the directory from which you ran the
above `git clone` commands, which in the above example is `~/work/AFMSlicer`.

**NB** TopoStats is constrained to using Python >=3.10 and < 3.12 hence why Python 3.11 is explicitly installed.

Install AFMSlicer and napari-afmslicer from the cloned repositories using the following commands.

<!-- markdownlint-disable MD046 -->
```shell
cd ~/work/AFMSlicer
uv venv --python 3.11
uv pip install -e AFMSlicer/. --group dev
uv pip install -e napari-afmslicer/. --group dev
```
<!-- markdownlint-enable MD046 -->

!!! Tip

    Cloning and installing will take a few minutes because of the downloads that need to be made, please be patient.

You can now proceed to the [usage](usage/index.md) section to learn how to use AFMSlicer.

[miniforge]: https://github.com/conda-forge/miniforge
[pypi]: https://pypi.org
[uvdocs]: https://docs.astral.sh/uv
[topostats]: https://AFM-SPM.github.io/TopoStats
[topolyissue]: https://github.com/ilbsm/topoly_tutorial/issues/4
