import os
from setuptools import setup, Extension
import pybind11

BLOSSOM_DIR = 'blossom5_sources'
MIN_COST_DIR = os.path.join(BLOSSOM_DIR, 'MinCost')

blossom5_sources = [
    os.path.join(BLOSSOM_DIR, 'PMinit.cpp'),
    os.path.join(BLOSSOM_DIR, 'PMmain.cpp'),
    os.path.join(BLOSSOM_DIR, 'PMinterface.cpp'),
    os.path.join(BLOSSOM_DIR, 'PMduals.cpp'),
    os.path.join(BLOSSOM_DIR, 'PMexpand.cpp'),
    os.path.join(BLOSSOM_DIR, 'PMshrink.cpp'),
    os.path.join(BLOSSOM_DIR, 'PMrepair.cpp'),
    os.path.join(BLOSSOM_DIR, 'misc.cpp'),
    os.path.join(MIN_COST_DIR, 'MinCost.cpp'),
    'wrapper.cpp'
]

if os.name == 'nt':  # Windows (MSVC)
    extra_args = ['/std:c++14']
    macros = [('_CRT_SECURE_NO_WARNINGS', '1')]
else:  # Linux / macOS
    extra_args = ['-O3', '-std=c++11']
    macros = []

ext_modules = [
    Extension(
        # On cible le sous-dossier dans src et on le nomme _core
        'pyblossom_v2._core',
        sources=blossom5_sources,
        include_dirs=[
            pybind11.get_include(),
            BLOSSOM_DIR,   
            MIN_COST_DIR   
        ],
        language='c++',
        extra_compile_args=extra_args,
        define_macros=macros,
    ),
]

setup(
    ext_modules=ext_modules,
)
