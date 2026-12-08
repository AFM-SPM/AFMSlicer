"""
AFMSlicer: Package for slicing AFM images of bacterial cell walls.

Copyright (c) 2026 Laia Pasquina-Lemonche. All rights reserved.
"""

from __future__ import annotations

import os
from importlib.metadata import version

import snoop
from packaging.version import Version

# Disable TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

__version__ = version("afmslicer")
__release__ = ".".join(__version__.split(".")[:-2])

AFMSLICER_VERSION = Version(__version__)
if AFMSLICER_VERSION.is_prerelease and AFMSLICER_VERSION.is_devrelease:
    AFMSLICER_BASE_VERSION = str(AFMSLICER_VERSION.base_version)
    AFMSLICER_COMMIT = str(AFMSLICER_VERSION).split("dev")[1]
else:
    AFMSLICER_BASE_VERSION = str(AFMSLICER_VERSION)
    AFMSLICER_COMMIT = ""
CONFIG_DOCUMENTATION_REFERENCE = """# For more information on configuration and how to use it:
# https://afm-spm.github.io/AFMslicer/main/configuration.html\n"""
CONFIG_DOCUMENTATION_REFERENCE += f"# AFMSlicer version : {AFMSLICER_BASE_VERSION}\n"
CONFIG_DOCUMENTATION_REFERENCE += f"# Commit: {AFMSLICER_COMMIT}\n"

# Disable snoop
snoop.install(enabled=False)
