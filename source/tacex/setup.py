"""Installation script for the 'tacex' python package."""

import os
import toml

from setuptools import setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# Read the extension.toml file
EXTENSION_TOML_DATA = toml.load(
    os.path.join(EXTENSION_PATH, "config", "extension.toml")
)

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # NOTE: Add dependencies
    "debugpy",  # for debugging scripts that are run from the terminal, e.g. RL training scripts
    # "torch==2.5.1",
    # "torchvision==0.20.1",
    "psutil",
    "nvidia-ml-py",
    "pre-commit",
    "scikit-learn",  # for fem-based simulator
    "torchvision",  # tactile_pose dataset
    "opencv-python-headless-noffmpeg",  # same build as the one Isaac Sim depends on (two cv2 packages overwrite each other)
]

# PYTORCH_INDEX_URL = ["https://download.pytorch.org/whl/cu121"]

# Installation operation
setup(
    name="tacex",
    packages=["tacex"],
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    # dependency_links=PYTORCH_INDEX_URL,
    license="MIT",
    include_package_data=True,
    python_requires=">=3.11",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.11",
        "Isaac Sim :: 5.1.0",
    ],
    zip_safe=False,
)
