#!/usr/bin/env python3
"""Setup configuration for retrieval-benchmark package.

This file helps with package installation in environments that prefer setup.py
(like older pip versions or certain deployment platforms).
"""

from setuptools import setup, find_packages

setup(
    name="retrieval-benchmark",
    version="0.1.0",
    description="Research-grade framework for benchmarking retrieval systems",
    author="Retrieval Benchmark Contributors",
    license="Apache-2.0",
    package_dir={"": "src"},
    packages=find_packages("src"),
    python_requires=">=3.10",
)
