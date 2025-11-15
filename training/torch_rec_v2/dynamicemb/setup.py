import os
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11

def get_sources(source_dir, extensions = ('.cpp', '.cc', '.cxx', '.c')):
    sources = []
    for root, _, files in os.walk(source_dir):
        for file in files:
            if file.endswith(extensions):
                sources.append(os.path.join(root, file))
                print("Sources found:", file)
    return sorted(sources)

ext_modules = [
    Pybind11Extension(
        "dynamicemb_extensions",  # 与cpp中的模块名一致
        sources=get_sources(os.getcwd()),   # 递归遍历获取当前目录下的所有源文件
        include_dirs=[
            pybind11.get_include(),
            "csrc"
        ],
        language='c++'
    )
]

setup(
    name="dynamicemb_extensions",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False
)