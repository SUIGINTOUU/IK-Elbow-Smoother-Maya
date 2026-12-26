# -*- coding: utf-8 -*-
"""7-stage zero-residue uninstaller for IK Elbow Smoother (Maya 2022-2027).

Supported launch modes:
1. Drag and drop this file directly into the Maya viewport (`onMayaDroppedPythonFile`).
2. Run inside Maya Script Editor (Python):
       import uninstall_from_maya
       uninstall_from_maya.uninstall()
3. Run standalone in terminal:
       python uninstall_from_maya.py
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Iterable, List, Optional, Sequence, Set

PACKAGE_NAMES = ("ik_elbow_smoother",)
SHELF_MATCH_TOKENS = (
    "ik_elbow_smoother",
    "IK Elbow Smoother",
    "IKElbowSmoother",
)


def _in_maya() -> bool:
    try:
        import maya.cmds as cmds  # noqa: F401
        return True
    except Exception:
        return False


def _stage1_close_ui() -> int:
    """Stage 1: Close any open plugin Qt windows safely."""
    closed = 0
    ui_mod = sys.modules.get("ik_elbow_smoother.ui")
    if ui_mod is not None:
        win = getattr(ui_mod, "_WINDOW_INSTANCE", None)
        if win is not None:
            try:
                setattr(win, "_is_replacing", True)
            except Exception:
                pass
        try:
            ui_mod.close_existing_ui()
            closed += 1
        except Exception:
            pass

    # Fallback scan via Qt topLevelWidgets if module wasn't imported yet
    try:
        try:
            from PySide6 import QtWidgets
        except ImportError:
            from PySide2 import QtWidgets
        app = QtWidgets.QApplication.instance()
        if app is not None and hasattr(app, "topLevelWidgets"):
            for widget in list(app.topLevelWidgets()):
                if widget.objectName() == "IKElbowSmootherMainWindow":
                    try:
                        setattr(widget, "_is_replacing", True)
                        widget.close()
                        widget.deleteLater()
                        closed += 1
                    except Exception:
                        pass
    except Exception:
        pass
    return closed


def _stage2_stop_runtimes() -> None:
    """Stage 2: Stop persistent runtimes / clean __main__ helper attributes if any."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        for attr in ("_ik_elbow_smoother_runtime", "_ik_elbow_smoother_win"):
            if hasattr(main_mod, attr):
                try:
                    delattr(main_mod, attr)
                except Exception:
                    pass


def _stage3_clean_scene_helpers() -> None:
    """Stage 3: Clean active temporary helper nodes inside _NoUndo (preserves user AnimLayers)."""
    # IK Elbow Smoother writes zero custom helper/display nodes and zero plugin requires.
    # User-created Additive AnimLayers hold animator work and are intentionally preserved.
    return


def _stage4_unload_plugins() -> None:
    """Stage 4: Disable autoload / unload custom C++/Python plugins if any."""
    # Pure Python package; no Maya .mll/.py plugin registered via loadPlugin.
    return


def _stage5_remove_shelf_buttons() -> int:
    """Stage 5: Remove matching shelf buttons across ALL Maya shelves and save shelves."""
    if not _in_maya():
        return 0
    import maya.cmds as cmds
    import maya.mel as mel

    if cmds.about(batch=True):
        return 0

    removed = 0
    try:
        top_shelf = mel.eval("$tmpVar = $gShelfTopLevel")
    except Exception:
        return 0
    if not top_shelf or not cmds.tabLayout(top_shelf, exists=True):
        return 0

    shelves = cmds.tabLayout(top_shelf, q=True, childArray=True) or []
    for shelf in shelves:
        buttons = cmds.shelfLayout(shelf, q=True, childArray=True) or []
        for btn in buttons:
            if not cmds.shelfButton(btn, exists=True):
                continue
            cmd_str = cmds.shelfButton(btn, q=True, command=True) or ""
            ann_str = cmds.shelfButton(btn, q=True, annotation=True) or ""
            lbl_str = cmds.shelfButton(btn, q=True, label=True) or ""
            combined = f"{cmd_str}\n{ann_str}\n{lbl_str}"
            if any(tok in combined for tok in SHELF_MATCH_TOKENS):
                cmds.deleteUI(btn, control=True)
                removed += 1

    if removed > 0:
        try:
            mel.eval("saveAllShelves $gShelfTopLevel;")
        except Exception:
            pass
    return removed


def _discover_maya_script_roots() -> List[str]:
    """Collect candidate Maya script roots across current userScriptDir, versioned, and shared dirs."""
    roots: List[str] = []
    seen: Set[str] = set()

    def _add(path: Optional[str]) -> None:
        if not path:
            return
        norm = os.path.normpath(os.path.abspath(path))
        key = os.path.normcase(os.path.realpath(norm))
        if key not in seen:
            seen.add(key)
            roots.append(norm)

    maya_app_dir = os.environ.get("MAYA_APP_DIR")
    if _in_maya():
        import maya.cmds as cmds
        try:
            user_script_dir = cmds.internalVar(userScriptDir=True)
            _add(user_script_dir)
        except Exception:
            pass
        try:
            user_app_dir = cmds.internalVar(userAppDir=True)
            if user_app_dir:
                maya_app_dir = user_app_dir
        except Exception:
            pass

    if not maya_app_dir:
        home = os.path.expanduser("~")
        for cand in (
            os.path.join(home, "Documents", "maya"),
            os.path.join(home, "maya"),
            os.path.join(home, "Library", "Preferences", "Autodesk", "maya"),
        ):
            if os.path.isdir(cand):
                maya_app_dir = cand
                break

    if maya_app_dir and os.path.isdir(maya_app_dir):
        _add(os.path.join(maya_app_dir, "scripts"))
        try:
            for entry in os.listdir(maya_app_dir):
                ver_dir = os.path.join(maya_app_dir, entry)
                if not os.path.isdir(ver_dir):
                    continue
                if entry[:4].isdigit():
                    _add(os.path.join(ver_dir, "scripts"))
                    _add(os.path.join(ver_dir, "prefs", "scripts"))
                    for loc in ("zh_CN", "en_US", "ja_JP"):
                        _add(os.path.join(ver_dir, loc, "scripts"))
        except Exception:
            pass

    return roots


def _stage6_delete_package_dirs(exclude_paths: Optional[Iterable[str]] = None) -> List[str]:
    """Stage 6: Delete ONLY our named package dirs across Maya script roots (self-delete safe)."""
    excluded_real: Set[str] = set()
    for p in (exclude_paths or []):
        if p:
            excluded_real.add(os.path.normcase(os.path.realpath(p)))
    # Also guard sibling package next to this uninstaller script
    here = os.path.dirname(os.path.abspath(__file__))
    for pkg in PACKAGE_NAMES:
        sibling = os.path.join(here, pkg)
        if os.path.exists(sibling):
            excluded_real.add(os.path.normcase(os.path.realpath(sibling)))

    removed_paths: List[str] = []
    for root in _discover_maya_script_roots():
        if not os.path.isdir(root):
            continue
        for pkg in PACKAGE_NAMES:
            target = os.path.join(root, pkg)
            if not os.path.exists(target):
                continue
            target_real = os.path.normcase(os.path.realpath(target))
            if target_real in excluded_real:
                continue
            if os.path.isdir(target):
                shutil.rmtree(target)
                removed_paths.append(target)
            elif os.path.isfile(target):
                os.remove(target)
                removed_paths.append(target)
    return removed_paths


def _stage7_purge_sys_modules() -> int:
    """Stage 7: Evict all plugin module prefixes from sys.modules."""
    purged = 0
    for name in list(sys.modules.keys()):
        if any(name == pkg or name.startswith(pkg + ".") for pkg in PACKAGE_NAMES):
            sys.modules.pop(name, None)
            purged += 1
    return purged


def uninstall(
    exclude_paths: Optional[Sequence[str]] = None,
    confirm: bool = True,
    show_dialog: bool = True,
) -> dict:
    """Run all 7 zero-residue uninstall stages without touching unrelated tools or Undo stack."""
    in_maya = _in_maya()
    is_batch = True
    if in_maya:
        import maya.cmds as cmds
        is_batch = bool(cmds.about(batch=True))

    if confirm and in_maya and not is_batch:
        import maya.cmds as cmds
        ans = cmds.confirmDialog(
            title="卸载 IK Elbow Smoother",
            message=(
                "确定卸载 IK Elbow Smoother 插件并清理工具架按钮与各版本 Maya 脚本目录中的残留副本？\n"
                "（不会删除第三方插件，也不会删除你场景中已生成的动画层）"
            ),
            button=["确定卸载", "取消"],
            defaultButton="确定卸载",
            cancelButton="取消",
            dismissString="取消",
        )
        if ans != "确定卸载":
            return {"cancelled": True}

    was_undo = False
    if in_maya:
        import maya.cmds as cmds
        was_undo = bool(cmds.undoInfo(q=True, stateWithoutFlush=True))
        if was_undo:
            cmds.undoInfo(stateWithoutFlush=False)

    try:
        closed_ui = _stage1_close_ui()
        _stage2_stop_runtimes()
        _stage3_clean_scene_helpers()
        _stage4_unload_plugins()
        removed_shelves = _stage5_remove_shelf_buttons()
        removed_dirs = _stage6_delete_package_dirs(exclude_paths=exclude_paths)
        purged_mods = _stage7_purge_sys_modules()
    finally:
        if in_maya and was_undo:
            import maya.cmds as cmds
            cmds.undoInfo(stateWithoutFlush=True)

    result = {
        "cancelled": False,
        "closed_ui": closed_ui,
        "removed_shelves": removed_shelves,
        "removed_dirs": removed_dirs,
        "purged_modules": purged_mods,
    }
    msg = (
        f"IK Elbow Smoother 卸载完成：\n"
        f"- 关闭窗口: {closed_ui}\n"
        f"- 移除工具架按钮: {removed_shelves}\n"
        f"- 清理安装目录: {len(removed_dirs)} 处\n"
        f"- 清理模块缓存: {purged_mods}"
    )
    print(msg)
    if show_dialog and in_maya and not is_batch:
        import maya.cmds as cmds
        cmds.confirmDialog(title="IK Elbow Smoother 卸载完成", message=msg, button=["确定"])
    return result


def onMayaDroppedPythonFile(*_args) -> None:
    """Maya viewport drag-and-drop entry point."""
    uninstall(confirm=True, show_dialog=True)


if __name__ == "__main__":
    uninstall(confirm=False, show_dialog=False)
