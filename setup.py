"""Package configuration for bcpipeline."""

from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent
LONG_DESCRIPTION = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="bcpipeline",
    version="0.1.0",
    author="Mazyad Alrashidi",
    author_email="mzydhaif11@gmail.com",
    description="A scikit-learn pipeline for tabular binary classification",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url="https://github.com/mzydhaif11-ctrl/binary-classification-pipeline-",
    project_urls={
        "Source": "https://github.com/mzydhaif11-ctrl/binary-classification-pipeline-",
        "Bug Tracker": "https://github.com/mzydhaif11-ctrl/binary-classification-pipeline-/issues",
    },
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "scikit-learn>=1.0",
        "joblib>=1.0",
    ],
    extras_require={
        "test": ["pytest>=7.0"],
    },
    license="MIT",
    keywords=["machine-learning", "classification", "scikit-learn", "pipeline"],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
)
