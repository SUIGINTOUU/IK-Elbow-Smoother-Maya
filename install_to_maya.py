# -*- coding: utf-8 -*-
"""Drag-and-drop auto-upgrade installer for IK Elbow Smoother (Maya 2022-2027).

Installation:
    Simply drag and drop this file into the Autodesk Maya viewport!
    - Automatically removes stale / shadowed older copies across Maya script dirs
      via sibling `uninstall_from_maya.py` (never touches unrelated tools).
    - Copies fresh `ik_elbow_smoother/` into Maya's active `userScriptDir`.
    - Creates a Shelf button on the active Maya Shelf and saves all shelves.
    - Opens the IK Elbow Smoother UI immediately.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from typing import Optional

PACKAGE_NAME = "ik_elbow_smoother"
SHELF_LABEL = "ElbowSmooth"
SHELF_OVERLAY = "IK平肘"
SHELF_ANNOTATION = "IK Elbow Smoother - IK 手肘防伸缩平滑工具"
SHELF_COMMAND = (
    "import ik_elbow_smoother\n"
    "ik_elbow_smoother.show_ui()\n"
)


def _ignore_junk(_dir: str, names):
    ignored = set()
    for name in names:
        if name == "__pycache__" or name.endswith((".pyc", ".pyo", ".lnk")):
            ignored.add(name)
    return ignored


def _load_sibling_uninstaller(installer_dir: str):
    uninst_path = os.path.join(installer_dir, "uninstall_from_maya.py")
    if not os.path.isfile(uninst_path):
        return None
    spec = importlib.util.spec_from_file_location("_ik_elbow_smoother_uninstaller", uninst_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _create_shelf_button() -> Optional[str]:
    import maya.cmds as cmds
    import maya.mel as mel

    if cmds.about(batch=True):
        return None
    try:
        top_shelf = mel.eval("$tmpVar = $gShelfTopLevel")
        if not top_shelf or not cmds.tabLayout(top_shelf, exists=True):
            return None
        current_shelf = cmds.tabLayout(top_shelf, q=True, selectTab=True)
        if not current_shelf:
            return None
        cmds.shelfButton(
            parent=current_shelf,
            label=SHELF_LABEL,
            imageOverlayLabel=SHELF_OVERLAY,
            annotation=SHELF_ANNOTATION,
            image1="kinReroot.png",
            sourceType="python",
            command=SHELF_COMMAND,
        )
        try:
            mel.eval("saveAllShelves $gShelfTopLevel;")
        except Exception:
            pass
        return current_shelf
    except Exception:
        return None


def install(open_ui: bool = True, show_dialog: bool = True) -> dict:
    """Auto-uninstall stale copies, install fresh package, add Shelf button, and open UI."""
    import maya.cmds as cmds

    installer_dir = os.path.dirname(os.path.abspath(__file__))
    src_pkg = os.path.join(installer_dir, PACKAGE_NAME)
    if not os.path.isdir(src_pkg):
        raise RuntimeError(f"未找到插件源码目录: {src_pkg}")

    # Step 1: Run silent auto-upgrade cleanup via sibling uninstaller (prevents shadowed imports)
    uninstaller = _load_sibling_uninstaller(installer_dir)
    cleanup_info = {}
    if uninstaller is not None:
        cleanup_info = uninstaller.uninstall(
            exclude_paths=[src_pkg],
            confirm=False,
            show_dialog=False,
        )

    # Step 2: Install fresh package into Maya's current userScriptDir
    target_root = os.path.normpath(cmds.internalVar(userScriptDir=True))
    os.makedirs(target_root, exist_ok=True)
    dst_pkg = os.path.join(target_root, PACKAGE_NAME)

    if os.path.normcase(os.path.realpath(src_pkg)) != os.path.normcase(os.path.realpath(dst_pkg)):
        if os.path.exists(dst_pkg):
            shutil.rmtree(dst_pkg)
        shutil.copytree(src_pkg, dst_pkg, ignore=_ignore_junk)

    if target_root not in sys.path:
        sys.path.insert(0, target_root)

    # Step 3: Create Shelf button & persist shelves
    shelf_name = _create_shelf_button()

    # Step 4: Verify live import & optionally show UI
    import ik_elbow_smoother
    version = getattr(ik_elbow_smoother, "__version__", "1.4.1")
    if open_ui and not cmds.about(batch=True):
        ik_elbow_smoother.show_ui()

    msg = (
        f"IK Elbow Smoother v{version} 安装成功！\n"
        f"- 安装位置: {dst_pkg}\n"
        f"- 工具架按钮: {shelf_name or '批处理模式跳过'}（图标文字: {SHELF_OVERLAY}）\n"
        f"- 启动代码: import ik_elbow_smoother; ik_elbow_smoother.show_ui()"
    )
    print(msg)
    if show_dialog and not cmds.about(batch=True):
        cmds.confirmDialog(title="IK Elbow Smoother 安装成功", message=msg, button=["确定"])

    return {
        "installed_path": dst_pkg,
        "shelf": shelf_name,
        "version": version,
        "cleanup": cleanup_info,
    }


def onMayaDroppedPythonFile(*_args) -> None:
    """Maya viewport drag-and-drop entry point."""
    install(open_ui=True, show_dialog=True)


if __name__ == "__main__":
    install(open_ui=True, show_dialog=True)
