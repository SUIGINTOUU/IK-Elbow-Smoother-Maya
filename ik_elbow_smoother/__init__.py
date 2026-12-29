# -*- coding: utf-8 -*-
"""IK Elbow Smoother - Maya pure-Python IK arm anti-pop & elbow smoothing tool.

Usage in Maya Script Editor (Python):
    import ik_elbow_smoother
    ik_elbow_smoother.show_ui()

Hot-reload during development:
    import ik_elbow_smoother
    ik_elbow_smoother.reload_plugin(reopen_ui=True)
"""

from __future__ import annotations

import importlib
import sys

__version__ = "1.4.1"
__all__ = ["show_ui", "reload_plugin", "__version__"]


def show_ui():
    """Open (or focus) the singleton IK Elbow Smoother window in Maya."""
    from . import ui
    return ui.show_ui()


def reload_plugin(reopen_ui=True):
    """Safely reload all submodules in dependency order for rapid debugging.

    Args:
        reopen_ui (bool): Re-open the UI window after reloading.

    Returns:
        QtWidgets.QDialog or None: New window instance if reopen_ui is True.
    """
    ui_mod_name = f"{__name__}.ui"
    if ui_mod_name in sys.modules:
        try:
            sys.modules[ui_mod_name].close_existing_ui()
        except Exception:
            pass

    for sub in ("math_utils", "maya_ops", "waveform_widget", "ui", "test_scene"):
        full_name = f"{__name__}.{sub}"
        if full_name in sys.modules:
            importlib.reload(sys.modules[full_name])

    if reopen_ui:
        return show_ui()
    return None
