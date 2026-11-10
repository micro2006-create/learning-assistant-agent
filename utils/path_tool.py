"""为整个工程提供统一的绝对路径。"""

import os


def get_project_root() -> str:
    """获取工程根目录（utils 目录的上一级）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_abs_path(relative_path: str) -> str:
    """把相对工程根目录的路径转成绝对路径。"""
    return os.path.join(get_project_root(), relative_path)
