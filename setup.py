#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Setup file for DI-MaskDINO
"""

import os
import subprocess
from setuptools import setup, find_packages
from setuptools.command.develop import develop
from setuptools.command.install import install


def get_version():
    """Get version from __init__.py or return default"""
    init_py = os.path.join(os.path.dirname(__file__), 'dimaskdino', '__init__.py')
    if os.path.exists(init_py):
        with open(init_py, 'r') as f:
            for line in f:
                if line.startswith('__version__'):
                    return line.split('=')[1].strip().strip('"').strip("'")
    return "1.0.0"


def get_requirements():
    """Read requirements from requirements.txt"""
    requirements = []
    req_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    if os.path.exists(req_file):
        with open(req_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    requirements.append(line)
    
    # Add essential requirements if not in file
    essential = [
        'torch>=1.9.0',
        'torchvision>=0.10.0',
        'detectron2',
        'opencv-python',
        'scipy',
        'shapely',
        'timm',
        'submitit',
        'scikit-image',
        'cython',
        'h5py',
    ]
    
    for req in essential:
        req_name = req.split('>=')[0].split('==')[0]
        if not any(r.startswith(req_name) for r in requirements):
            requirements.append(req)
    
    return requirements


def build_cuda_extensions():
    """Build CUDA extensions for MultiScaleDeformableAttention"""
    # Skip automatic building due to Windows path length limitations
    # Users can build manually after installation
    print("=" * 80)
    print("NOTE: Skipping automatic CUDA extension build during wheel creation.")
    print("To build CUDA extensions manually after installation, run:")
    print("")
    ops_dir = os.path.join(
        os.path.dirname(__file__),
        'dimaskdino',
        'modeling',
        'pixel_decoder',
        'ops'
    )
    print(f"  cd {ops_dir}")
    print("  python setup.py build_ext --inplace")
    print("")
    print("=" * 80)
    return


class PostDevelopCommand(develop):
    """Post-installation for development mode"""
    def run(self):
        develop.run(self)
        build_cuda_extensions()


class PostInstallCommand(install):
    """Post-installation for installation mode"""
    def run(self):
        install.run(self)
        build_cuda_extensions()


# Read long description from README
long_description = ""
readme_file = os.path.join(os.path.dirname(__file__), 'README.md')
if os.path.exists(readme_file):
    with open(readme_file, 'r', encoding='utf-8') as f:
        long_description = f.read()


setup(
    name='dimaskdino',
    version=get_version(),
    author='Zhixiong Nan, Xianghong Li, Tao Xiang, Jifeng Dai',
    author_email='',
    description='DI-MaskDINO: A Joint Object Detection and Instance Segmentation Model',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/CQU-ADHRI-Lab/DI-MaskDINO',
    packages=find_packages(exclude=['configs', 'datasets', 'demo', 'figures', 'tools', 'tests']),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Image Recognition',
    ],
    keywords='computer-vision instance-segmentation object-detection deep-learning',
    python_requires='>=3.7',
    install_requires=get_requirements(),
    extras_require={
        'dev': [
            'pytest>=6.0',
            'pytest-cov>=2.0',
            'flake8>=3.8',
            'black>=20.8b1',
        ],
    },
    cmdclass={
        'develop': PostDevelopCommand,
        'install': PostInstallCommand,
    },
    include_package_data=True,
    zip_safe=False,
    license='Apache License 2.0',
)
