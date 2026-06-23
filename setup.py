"""Setup script for bruker_mri package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="bruker_mri",
    version="0.1.0",
    author="Research Group",
    description="Bruker MRI data loading and reconstruction utilities",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(include=["bruker_mri", "bruker_mri.*"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.19.0",
        "brukerapi",
        "nibabel",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
