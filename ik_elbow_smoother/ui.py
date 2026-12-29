# -*- coding: utf-8 -*-
"""Native Maya-styled PySide6 / PySide2 panel for IK Elbow Smoother.

- Inherits Maya's native Qt palette and widget theme directly (zero custom
  colors or oversized banners) so it feels like a built-in Maya tool window.
- Supports 5 solving modes:
  1. stretch_only          : Adjust Stretch Up / Stretch Low (or single attr) only (default).
  2. clavicle_and_stretch  : Clavicle rotation + residual Stretch micro-compensation.
  3. clavicle_only         : Rotate clavicle/shoulder only (IK translate untouched).
  4. clavicle_and_ik       : Clavicle rotation + residual IK wrist translation.
  5. ik_only               : IK wrist translation only (clavicle untouched).
- Supports v1.4.0 workflows: multi-segment safe editing, loop seamless wrap,
  protected frames, bilateral edge-preserve filter, pole-vector flip warnings,
  leg IK auto-detection, upper/lower stretch split ratio, sparse bake & merge,
  mini elbow/knee angle waveform with click-to-jump, L/R auto layer naming,
  and Maya optionVar preference persistence.
- Prefers PySide6 + shiboken6 (Maya 2025/2026/2027+), falls back automatically
  to PySide2 + shiboken2 (Maya 2022/2023/2024).
- Singleton window management with 100% Chinese ToolTip coverage.
"""

from __future__ import annotations

import math
import traceback
from typing import List, Optional, Sequence, Tuple

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    import shiboken6 as shiboken
    QT_BINDING = "PySide6"
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    import shiboken2 as shiboken
    QT_BINDING = "PySide2"

import maya.cmds as cmds
import maya.OpenMayaUI as omui

from . import math_utils, maya_ops
from .waveform_widget import ElbowWaveformWidget

WINDOW_OBJECT_NAME = "IKElbowSmootherMainWindow"
WINDOW_TITLE = "IK Elbow Smoother"
_OPTION_PREFIX = "ikElbowSmoother_"
_AUTO_LAYER_NAMES = (
    maya_ops.DEFAULT_LAYER_NAME,
    "IK_Elbow_Smoother_L",
    "IK_Elbow_Smoother_R",
)

MODE_STRETCH_ONLY = "stretch_only"
MODE_CLAVICLE_AND_STRETCH = "clavicle_and_stretch"
MODE_CLAVICLE_ONLY = "clavicle_only"
MODE_CLAVICLE_AND_IK = "clavicle_and_ik"
MODE_IK_ONLY = "ik_only"

_WINDOW_INSTANCE: Optional["IKElbowSmootherDialog"] = None


# ---------------------------------------------------------------------------
# Qt cross-version helpers
# ---------------------------------------------------------------------------

def _qt_window_flag():
    win_type = getattr(QtCore.Qt, "WindowType", QtCore.Qt)
    return win_type.Window


def _qt_horizontal():
    orient = getattr(QtCore.Qt, "Orientation", QtCore.Qt)
    return orient.Horizontal


def _qt_align_right_vcenter():
    align = getattr(QtCore.Qt, "AlignmentFlag", QtCore.Qt)
    return align.AlignRight | align.AlignVCenter


def _qt_msg_buttons():
    std = getattr(QtWidgets.QMessageBox, "StandardButton", QtWidgets.QMessageBox)
    return std.Yes, std.No


def _qt_no_frame():
    return getattr(QtWidgets.QFrame, "Shape", QtWidgets.QFrame).NoFrame


def _qt_scrollbar_off():
    return getattr(QtCore.Qt, "ScrollBarPolicy", QtCore.Qt).ScrollBarAlwaysOff


def _format_fallback_note(items: Sequence[Tuple[str, bool, str]]) -> str:
    """Format clear per-channel fallback messages when existing_keys_only auto-switches."""
    parts: List[str] = []
    for label, used_fb, reason in items:
        if not used_fb:
            continue
        if reason == "too_sparse":
            parts.append(f"{label}原关键帧过稀（未覆盖有效段），已自动改用智能稀疏")
        else:
            parts.append(f"{label}原关键帧不足 2 个，已自动改用智能稀疏")
    return "；".join(parts)


def _set_form_row_visible(form: QtWidgets.QFormLayout, field: QtWidgets.QWidget, visible: bool) -> None:
    """Show/hide a QFormLayout row across both PySide2 (Qt5) and PySide6 (Qt6)."""
    label = form.labelForField(field)
    if label is not None:
        label.setVisible(visible)
    field.setVisible(visible)


def get_maya_main_window() -> Optional[QtWidgets.QWidget]:
    """Return Maya's main QWidget window pointer via shiboken6/shiboken2."""
    ptr = omui.MQtUtil.mainWindow()
    if ptr is None:
        return None
    return shiboken.wrapInstance(int(ptr), QtWidgets.QWidget)


def close_existing_ui() -> None:
    """Safely close and delete any existing IK Elbow Smoother window."""
    global _WINDOW_INSTANCE
    app = QtWidgets.QApplication.instance()
    if app is not None and hasattr(app, "topLevelWidgets"):
        for widget in app.topLevelWidgets():
            if widget.objectName() == WINDOW_OBJECT_NAME:
                try:
                    setattr(widget, "_is_replacing", True)
                    widget.close()
                    widget.deleteLater()
                except Exception:
                    pass
    if _WINDOW_INSTANCE is not None:
        try:
            if shiboken.isValid(_WINDOW_INSTANCE):
                setattr(_WINDOW_INSTANCE, "_is_replacing", True)
                _WINDOW_INSTANCE.close()
                _WINDOW_INSTANCE.deleteLater()
        except Exception:
            pass
    _WINDOW_INSTANCE = None


# ---------------------------------------------------------------------------
# Reusable paired Slider + DoubleSpinBox control (native Maya chrome)
# ---------------------------------------------------------------------------

class FloatSliderRow(QtWidgets.QWidget):
    """Synchronized horizontal QSlider + QDoubleSpinBox row."""

    valueChanged = QtCore.Signal(float)
    sliderPressed = QtCore.Signal()
    sliderReleased = QtCore.Signal()

    def __init__(
        self,
        minimum: float,
        maximum: float,
        value: float,
        decimals: int = 1,
        step: float = 1.0,
        suffix: str = "",
        tooltip: str = "",
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self._scale = int(round(10 ** decimals))

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.slider = QtWidgets.QSlider(_qt_horizontal(), self)
        self.slider.setMinimumWidth(140)
        self.slider.setRange(int(round(minimum * self._scale)), int(round(maximum * self._scale)))
        self.slider.setValue(int(round(value * self._scale)))

        self.spin = QtWidgets.QDoubleSpinBox(self)
        self.spin.setDecimals(decimals)
        self.spin.setRange(minimum, maximum)
        self.spin.setSingleStep(step)
        self.spin.setValue(value)
        if suffix:
            self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(78)

        if tooltip:
            self.setToolTip(tooltip)
            self.slider.setToolTip(tooltip)
            self.spin.setToolTip(tooltip)

        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin, 0)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderPressed.connect(self.sliderPressed.emit)
        self.slider.sliderReleased.connect(self.sliderReleased.emit)
        self.spin.valueChanged.connect(self._on_spin_changed)

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, val: float) -> None:
        clamped = math_utils.clamp(float(val), self.spin.minimum(), self.spin.maximum())
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.spin.setValue(clamped)
        self.slider.setValue(int(round(clamped * self._scale)))
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)

    def _on_slider_changed(self, int_val: int) -> None:
        fval = int_val / float(self._scale)
        self.spin.blockSignals(True)
        self.spin.setValue(fval)
        self.spin.blockSignals(False)
        self.valueChanged.emit(fval)

    def _on_spin_changed(self, fval: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(fval * self._scale)))
        self.slider.blockSignals(False)
        self.valueChanged.emit(float(fval))


# ---------------------------------------------------------------------------
# Main tool dialog (native Maya look & feel)
# ---------------------------------------------------------------------------

class IKElbowSmootherDialog(QtWidgets.QDialog):
    """Native Maya-styled panel for IK Elbow Smoother."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setObjectName(WINDOW_OBJECT_NAME)
        self.setWindowTitle(WINDOW_TITLE)
        self.setWindowFlags(self.windowFlags() | _qt_window_flag())
        self.setMinimumWidth(440)
        self.setMinimumHeight(560)
        self.resize(485, 860)
        self._drag_start_weight: Optional[float] = None
        self._last_clavicle_ctrl: Optional[str] = None
        self._problem_frames: List[int] = []
        self._loading_prefs: bool = False

        self._build_ui()
        self._connect_signals()
        self._load_prefs()
        self._on_solve_mode_changed()
        self._on_loop_mode_toggled(self.chk_loop_mode.isChecked())
        self._on_key_mode_changed()
        self._sync_playback_range()
        self._refresh_layer_status()

    # ------------------------------------------------------------------
    # UI Construction (inherits Maya native palette & control chrome)
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        # Frameless scroll area keeps bottom action buttons pinned and never clipped
        scroll_area = QtWidgets.QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(_qt_no_frame())
        scroll_area.setHorizontalScrollBarPolicy(_qt_scrollbar_off())
        scroll_content = QtWidgets.QWidget(scroll_area)
        content_layout = QtWidgets.QVBoxLayout(scroll_content)
        content_layout.setContentsMargins(0, 0, 2, 0)
        content_layout.setSpacing(6)
        scroll_area.setWidget(scroll_content)
        root_layout.addWidget(scroll_area, 1)

        # 1. Mode & Rig targets
        rig_group = QtWidgets.QGroupBox("目标与模式", self)
        rig_layout = QtWidgets.QVBoxLayout(rig_group)
        rig_layout.setContentsMargins(8, 8, 8, 8)
        rig_layout.setSpacing(5)

        rig_form = QtWidgets.QFormLayout()
        rig_form.setLabelAlignment(_qt_align_right_vcenter())
        rig_form.setContentsMargins(0, 0, 0, 0)
        rig_form.setSpacing(5)

        self.cb_solve_mode = QtWidgets.QComboBox(self)
        self.cb_solve_mode.addItem("拉伸属性 (Stretch Up / Low)", MODE_STRETCH_ONLY)
        self.cb_solve_mode.addItem("肩膀旋转 + 拉伸", MODE_CLAVICLE_AND_STRETCH)
        self.cb_solve_mode.addItem("肩膀旋转 (仅锁骨)", MODE_CLAVICLE_ONLY)
        self.cb_solve_mode.addItem("肩膀旋转 + IK 位移", MODE_CLAVICLE_AND_IK)
        self.cb_solve_mode.addItem("IK 位移", MODE_IK_ONLY)
        self.cb_solve_mode.setToolTip(
            "选择修正方式（切换重算会自动清零同一动画层上其他模式的旧曲线）：\n"
            "- 拉伸属性：只调上/下臂 Stretch 属性，不动 IK 变换和骨骼；\n"
            "- 肩膀旋转 + 拉伸：优先旋转锁骨，剩余差值再由 Stretch 微拉兜底，IK 位移 0 改动；\n"
            "- 肩膀旋转：只旋转锁骨控制器，IK 位移保持不变；\n"
            "- 肩膀旋转 + IK 位移：优先转锁骨，剩余差值交给 IK 手腕位移；\n"
            "- IK 位移：只微调 IK 手腕位移，不动锁骨和拉伸属性。"
        )
        rig_form.addRow("工作模式:", self.cb_solve_mode)

        ik_row = QtWidgets.QWidget(self)
        ik_hbox = QtWidgets.QHBoxLayout(ik_row)
        ik_hbox.setContentsMargins(0, 0, 0, 0)
        ik_hbox.setSpacing(4)
        self.le_ik_ctrl = QtWidgets.QLineEdit(ik_row)
        self.le_ik_ctrl.setToolTip("IK 手腕控制器节点名。")
        self.btn_pick_ik_ctrl = QtWidgets.QPushButton("拾取", ik_row)
        self.btn_pick_ik_ctrl.setFixedWidth(48)
        self.btn_pick_ik_ctrl.setToolTip("拾取当前选中的 IK 手腕控制器，并刷新其拉伸属性列表。")
        self.btn_auto_pick = QtWidgets.QPushButton("自动识别", ik_row)
        self.btn_auto_pick.setFixedWidth(68)
        self.btn_auto_pick.setToolTip(
            "在视口选中 IK 手腕控制器（或 ikHandle / 肩关节），自动识别三节骨骼、锁骨控制器与拉伸属性。"
        )
        ik_hbox.addWidget(self.le_ik_ctrl, 1)
        ik_hbox.addWidget(self.btn_pick_ik_ctrl, 0)
        ik_hbox.addWidget(self.btn_auto_pick, 0)
        rig_form.addRow("IK 控制器:", ik_row)

        # Stretch attribute row (visible only in stretch_only mode)
        self.stretch_row = QtWidgets.QWidget(self)
        st_hbox = QtWidgets.QHBoxLayout(self.stretch_row)
        st_hbox.setContentsMargins(0, 0, 0, 0)
        st_hbox.setSpacing(4)
        self.cb_stretch_up = QtWidgets.QComboBox(self.stretch_row)
        self.cb_stretch_up.setEditable(True)
        up_tip = "上臂/大腿拉伸自定义属性名（如 stretch_up / thigh_stretch）。"
        self.cb_stretch_up.setToolTip(up_tip)
        if self.cb_stretch_up.lineEdit() is not None:
            self.cb_stretch_up.lineEdit().setToolTip(up_tip)
        self.cb_stretch_low = QtWidgets.QComboBox(self.stretch_row)
        self.cb_stretch_low.setEditable(True)
        low_tip = "下臂/小腿拉伸自定义属性名（如 stretch_low / shin_stretch）。留空表示仅使用上段单通道统一拉伸。"
        self.cb_stretch_low.setToolTip(low_tip)
        if self.cb_stretch_low.lineEdit() is not None:
            self.cb_stretch_low.lineEdit().setToolTip(low_tip)
        lbl_low = QtWidgets.QLabel("下臂:", self.stretch_row)
        lbl_low.setToolTip("下臂拉伸自定义属性名。")
        st_hbox.addWidget(self.cb_stretch_up, 1)
        st_hbox.addWidget(lbl_low, 0)
        st_hbox.addWidget(self.cb_stretch_low, 1)
        rig_form.addRow("上臂拉伸:", self.stretch_row)

        # Clavicle row (visible in clavicle_only / clavicle_and_ik modes)
        self.clav_row = QtWidgets.QWidget(self)
        cl_hbox = QtWidgets.QHBoxLayout(self.clav_row)
        cl_hbox.setContentsMargins(0, 0, 0, 0)
        cl_hbox.setSpacing(4)
        self.le_clavicle = QtWidgets.QLineEdit(self.clav_row)
        self.le_clavicle.setToolTip("锁骨/肩膀控制器节点名（仅写入旋转增量）。")
        self.btn_pick_clavicle = QtWidgets.QPushButton("拾取", self.clav_row)
        self.btn_pick_clavicle.setFixedWidth(48)
        self.btn_pick_clavicle.setToolTip("拾取当前选中的锁骨/肩膀控制器。")
        self.btn_clear_clavicle = QtWidgets.QPushButton("清空", self.clav_row)
        self.btn_clear_clavicle.setFixedWidth(48)
        self.btn_clear_clavicle.setToolTip("清空锁骨控制器。")
        cl_hbox.addWidget(self.le_clavicle, 1)
        cl_hbox.addWidget(self.btn_pick_clavicle, 0)
        cl_hbox.addWidget(self.btn_clear_clavicle, 0)
        rig_form.addRow("锁骨控制器:", self.clav_row)

        self._rig_form = rig_form
        rig_layout.addLayout(rig_form)

        # Collapsible joints drawer
        self.btn_toggle_joints = QtWidgets.QPushButton("▸ 骨骼节点 (肩 / 肘 / 腕)", self)
        self.btn_toggle_joints.setCheckable(True)
        self.btn_toggle_joints.setChecked(False)
        self.btn_toggle_joints.setFlat(True)
        self.btn_toggle_joints.setStyleSheet("text-align: left; padding: 1px 0;")
        self.btn_toggle_joints.setToolTip("展开查看或手动指定肩、肘、腕三节测距骨骼（只读测距，不会修改骨骼）。")
        rig_layout.addWidget(self.btn_toggle_joints)

        self.joints_panel = QtWidgets.QWidget(self)
        joints_grid = QtWidgets.QGridLayout(self.joints_panel)
        joints_grid.setContentsMargins(0, 2, 0, 0)
        joints_grid.setSpacing(4)
        self.le_shoulder, self.btn_pick_shoulder = self._add_node_row(
            joints_grid, 0, "肩关节:", "只读测量上臂长度与肩部位置。"
        )
        self.le_elbow, self.btn_pick_elbow = self._add_node_row(
            joints_grid, 1, "肘关节:", "只读测量手肘弯曲角度。"
        )
        self.le_wrist, self.btn_pick_wrist = self._add_node_row(
            joints_grid, 2, "腕关节:", "只读测量前臂长度与偏移。"
        )
        self.joints_panel.setVisible(False)
        rig_layout.addWidget(self.joints_panel)

        content_layout.addWidget(rig_group)

        # 2. Range, boundary lock, keying mode & layer
        range_group = QtWidgets.QGroupBox("帧范围与关键帧", self)
        range_grid = QtWidgets.QGridLayout(range_group)
        range_grid.setContentsMargins(8, 8, 8, 8)
        range_grid.setSpacing(5)

        self.sp_start = QtWidgets.QSpinBox(self)
        self.sp_start.setRange(-100000, 100000)
        self.sp_start.setToolTip("处理起始帧。")

        self.sp_end = QtWidgets.QSpinBox(self)
        self.sp_end.setRange(-100000, 100000)
        self.sp_end.setToolTip("处理结束帧。")

        self.btn_sync_range = QtWidgets.QPushButton("时间轴", self)
        self.btn_sync_range.setFixedWidth(56)
        self.btn_sync_range.setToolTip("读取 Maya 当前播放范围起止帧。")

        range_grid.addWidget(QtWidgets.QLabel("帧范围:", self), 0, 0)
        range_grid.addWidget(self.sp_start, 0, 1)
        range_grid.addWidget(QtWidgets.QLabel("-", self), 0, 2)
        range_grid.addWidget(self.sp_end, 0, 3)
        range_grid.addWidget(self.btn_sync_range, 0, 4)

        self.chk_lock_bounds = QtWidgets.QCheckBox("锁定首尾帧", self)
        self.chk_lock_bounds.setChecked(True)
        self.chk_lock_bounds.setToolTip(
            "默认勾选：强制起始帧与结束帧修正量为 0（即使淡入/淡出设为 0 也锁死首尾），防止首尾幅度变化和循环接缝跳变。"
        )

        fade_row = QtWidgets.QWidget(self)
        fade_hbox = QtWidgets.QHBoxLayout(fade_row)
        fade_hbox.setContentsMargins(0, 0, 0, 0)
        fade_hbox.setSpacing(4)
        self.sp_fade_in = QtWidgets.QSpinBox(fade_row)
        self.sp_fade_in.setRange(0, 500)
        self.sp_fade_in.setValue(3)
        self.sp_fade_in.setToolTip("开头渐入过渡帧数（默认 3 帧，平滑过渡至首帧不动）。")
        self.sp_fade_out = QtWidgets.QSpinBox(fade_row)
        self.sp_fade_out.setRange(0, 500)
        self.sp_fade_out.setValue(3)
        self.sp_fade_out.setToolTip("结尾渐出过渡帧数（默认 3 帧，平滑收回到尾帧不动）。")
        lbl_fi = QtWidgets.QLabel("淡入:", fade_row)
        lbl_fi.setToolTip("开头渐入过渡帧数。")
        lbl_fo = QtWidgets.QLabel("淡出:", fade_row)
        lbl_fo.setToolTip("结尾渐出过渡帧数。")
        fade_hbox.addWidget(lbl_fi, 0)
        fade_hbox.addWidget(self.sp_fade_in, 1)
        fade_hbox.addWidget(lbl_fo, 0)
        fade_hbox.addWidget(self.sp_fade_out, 1)

        range_grid.addWidget(self.chk_lock_bounds, 1, 0, 1, 2)
        range_grid.addWidget(fade_row, 1, 2, 1, 3)

        self.chk_loop_mode = QtWidgets.QCheckBox("循环无缝", self)
        self.chk_loop_mode.setChecked(False)
        self.chk_loop_mode.setToolTip(
            "适用于首尾帧同姿的循环动画（如跑跳/拖拽循环）：采用周期卷绕滤波并解除首尾强制归零，确保首尾肘角与角速度无缝衔接。"
        )
        lbl_prot = QtWidgets.QLabel("保护帧:", self)
        lbl_prot.setToolTip("填写需强锁不动的帧号（如急停/打击帧），支持逗号与区间格式：12, 24-28。")
        self.le_protected_frames = QtWidgets.QLineEdit(self)
        self.le_protected_frames.setPlaceholderText("例: 12, 24-28")
        self.le_protected_frames.setToolTip(
            "保护帧号（如 12, 24-28）：这些帧修正量强锁为 0，前后自动做 ±2 帧平滑过渡，避免抹平打击顿挫。"
        )
        range_grid.addWidget(self.chk_loop_mode, 2, 0, 1, 2)
        range_grid.addWidget(lbl_prot, 2, 2)
        range_grid.addWidget(self.le_protected_frames, 2, 3, 1, 2)

        self.cb_key_mode = QtWidgets.QComboBox(self)
        self.cb_key_mode.addItem("智能稀疏", "sparse_adaptive")
        self.cb_key_mode.addItem("仅原关键帧", "existing_keys_only")
        self.cb_key_mode.addItem("逐帧", "every_frame")
        self.cb_key_mode.setToolTip(
            "Additive 动画层关键帧方式：\n"
            "- 智能稀疏：自动删减冗余帧并拟合平滑切线；\n"
            "- 仅原关键帧：只在原关键帧位置写入（若开启锁定首尾帧且边界无原帧，会补 0 值锚点）；\n"
            "- 逐帧：每帧写入。"
        )

        self.chk_prefer_existing = QtWidgets.QCheckBox("对齐原帧", self)
        self.chk_prefer_existing.setChecked(True)
        self.chk_prefer_existing.setToolTip("智能稀疏模式下优先对齐控制器原有关键帧。")

        range_grid.addWidget(QtWidgets.QLabel("关键帧:", self), 3, 0)
        range_grid.addWidget(self.cb_key_mode, 3, 1, 1, 3)
        range_grid.addWidget(self.chk_prefer_existing, 3, 4)

        self.cb_sparse_precision = QtWidgets.QComboBox(self)
        self.cb_sparse_precision.addItem("紧致", 0.05)
        self.cb_sparse_precision.addItem("标准", 0.12)
        self.cb_sparse_precision.addItem("极简", 0.25)
        self.cb_sparse_precision.setCurrentIndex(1)
        self.cb_sparse_precision.setToolTip("智能稀疏模式拟合容差：越极简关键帧越少，越紧致越贴合解算曲线。")

        range_grid.addWidget(QtWidgets.QLabel("精简度:", self), 4, 0)
        range_grid.addWidget(self.cb_sparse_precision, 4, 1, 1, 4)

        self.le_layer_name = QtWidgets.QLineEdit(maya_ops.DEFAULT_LAYER_NAME, self)
        self.le_layer_name.setToolTip("目标 Additive AnimLayer 名称；重复应用会自动覆盖该层。")
        self.lbl_layer_status = QtWidgets.QLabel("未创建", self)
        self.lbl_layer_status.setToolTip("目标动画层当前状态。")

        range_grid.addWidget(QtWidgets.QLabel("动画层:", self), 5, 0)
        range_grid.addWidget(self.le_layer_name, 5, 1, 1, 3)
        range_grid.addWidget(self.lbl_layer_status, 5, 4)

        content_layout.addWidget(range_group)

        # 3. Parameters (mode-sensitive clean sliders)
        param_group = QtWidgets.QGroupBox("参数", self)
        param_vbox = QtWidgets.QVBoxLayout(param_group)
        param_vbox.setContentsMargins(8, 8, 8, 8)
        param_vbox.setSpacing(6)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(4)
        self.btn_preset_light = QtWidgets.QPushButton("轻柔", self)
        self.btn_preset_light.setToolTip("轻柔缓冲：缓冲 40%、平滑 35%、微拉上限 2.5%、肩膀最大角 8°。")
        self.btn_preset_std = QtWidgets.QPushButton("标准", self)
        self.btn_preset_std.setToolTip("标准均衡：缓冲 55%、平滑 50%、微拉上限 3.5%、肩膀最大角 12°。")
        self.btn_preset_strong = QtWidgets.QPushButton("强力", self)
        self.btn_preset_strong.setToolTip("强力缓震：缓冲 75%、平滑 70%、微拉上限 5.0%、肩膀最大角 16°。")
        for btn in (self.btn_preset_light, self.btn_preset_std, self.btn_preset_strong):
            preset_row.addWidget(btn)
        param_vbox.addLayout(preset_row)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(_qt_align_right_vcenter())
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(5)

        self.sl_cushion = FloatSliderRow(
            0.0, 100.0, 55.0, decimals=0, step=5.0, suffix="%",
            tooltip="缓冲柔和度：数值越大，手臂靠近绷直时越早开始减速缓震，过渡越柔和（起效范围自动联动）。",
            parent=self,
        )
        self.sl_smooth = FloatSliderRow(
            0.0, 100.0, 50.0, decimals=0, step=5.0, suffix="%",
            tooltip="防抽搐平滑：按曲率优化抚平手肘/膝盖进出绷直和反复伸缩的弹跳抖动；0% 仅做缓冲。",
            parent=self,
        )
        self.sl_max_stretch = FloatSliderRow(
            0.5, 15.0, 3.5, decimals=1, step=0.5, suffix="%",
            tooltip="拉伸属性模式下允许的最大微拉百分比。",
            parent=self,
        )
        self.sl_stretch_up_ratio = FloatSliderRow(
            0.0, 100.0, 50.0, decimals=0, step=5.0, suffix="%",
            tooltip="上段微拉占比：上臂/大腿分担的比例（默认 50% 即 50:50，下段自动为 100% 减去该值；单通道模式自动隐藏）。",
            parent=self,
        )
        self.sl_edge_preserve = FloatSliderRow(
            0.0, 40.0, 0.0, decimals=0, step=1.0, suffix="°",
            tooltip="保边滤波阈值（0° 关闭）：开启后遇大幅急停/打击动作自动减缓平滑，避免抹平爆点顿挫。",
            parent=self,
        )
        self.sl_clav_share = FloatSliderRow(
            0.0, 100.0, 65.0, decimals=0, step=5.0, suffix="%",
            tooltip="肩膀旋转 + IK 位移协同模式下，由锁骨优先吸收的修正比例。",
            parent=self,
        )
        self.sl_clav_max = FloatSliderRow(
            0.0, 30.0, 12.0, decimals=1, step=0.5, suffix="°",
            tooltip="锁骨旋转单帧最大软限幅补偿角度。",
            parent=self,
        )
        self.sl_weight = FloatSliderRow(
            0.0, 100.0, 100.0, decimals=0, step=5.0, suffix="%",
            tooltip="结果动画层总权重；层存在时拖动可实时预览强弱。",
            parent=self,
        )

        form.addRow("缓冲柔和度:", self.sl_cushion)
        form.addRow("防抽搐平滑:", self.sl_smooth)
        form.addRow("最大微拉上限:", self.sl_max_stretch)
        form.addRow("上段微拉占比:", self.sl_stretch_up_ratio)
        form.addRow("保边阈值:", self.sl_edge_preserve)
        form.addRow("肩膀分担:", self.sl_clav_share)
        form.addRow("肩膀最大角:", self.sl_clav_max)
        form.addRow("层权重:", self.sl_weight)

        self._param_form = form
        param_vbox.addLayout(form)
        content_layout.addWidget(param_group)

        # 4. Diagnostic report + mini waveform viewer
        report_group = QtWidgets.QGroupBox("诊断结果", self)
        report_layout = QtWidgets.QVBoxLayout(report_group)
        report_layout.setContentsMargins(8, 8, 8, 8)
        report_layout.setSpacing(4)

        self.waveform = ElbowWaveformWidget(self)
        report_layout.addWidget(self.waveform)

        nav_row = QtWidgets.QHBoxLayout()
        nav_row.setSpacing(4)
        self.btn_prev_pop = QtWidgets.QPushButton("◀ 上一弹跳帧", self)
        self.btn_prev_pop.setEnabled(False)
        self.btn_prev_pop.setToolTip("跳转到当前帧之前的上一个弹跳/绷直/翻转问题帧（不记录撤销）。")
        self.lbl_pop_info = QtWidgets.QLabel("问题帧: -", self)
        self.lbl_pop_info.setAlignment(_qt_align_right_vcenter())
        self.lbl_pop_info.setToolTip("识别到的接近绷直、弹跳峰值或疑似极向量翻转帧数量。")
        self.btn_next_pop = QtWidgets.QPushButton("下一弹跳帧 ▶", self)
        self.btn_next_pop.setEnabled(False)
        self.btn_next_pop.setToolTip("跳转到当前帧之后的下一个弹跳/绷直/翻转问题帧（不记录撤销）。")
        nav_row.addWidget(self.btn_prev_pop, 0)
        nav_row.addWidget(self.lbl_pop_info, 1)
        nav_row.addWidget(self.btn_next_pop, 0)
        report_layout.addLayout(nav_row)

        self.txt_report = QtWidgets.QPlainTextEdit(self)
        self.txt_report.setReadOnly(True)
        sys_font_enum = getattr(QtGui.QFontDatabase, "SystemFont", QtGui.QFontDatabase)
        fixed_font = QtGui.QFontDatabase.systemFont(sys_font_enum.FixedFont)
        fixed_font.setPointSize(9)
        self.txt_report.setFont(fixed_font)
        self.txt_report.setMinimumHeight(104)
        self.txt_report.setMaximumHeight(146)
        self.txt_report.setToolTip("显示识别结果、接近绷直帧段、弹跳变化、首尾帧状态及关键帧数量。")
        self.txt_report.setPlainText(
            "选中 IK 手腕/脚部控制器后点击「自动识别」，再执行「分析」或「应用」。"
        )
        report_layout.addWidget(self.txt_report)
        content_layout.addWidget(report_group)

        # 5. Native Maya button bars
        primary_row = QtWidgets.QHBoxLayout()
        primary_row.setSpacing(6)
        self.btn_analyze = QtWidgets.QPushButton("分析", self)
        self.btn_analyze.setMinimumHeight(28)
        self.btn_analyze.setToolTip("只读分析当前帧段与预估效果，不修改场景，不记录撤销。")

        self.btn_apply = QtWidgets.QPushButton("应用", self)
        self.btn_apply.setMinimumHeight(28)
        self.btn_apply.setToolTip("按当前工作模式写入目标 Additive 动画层（单步 Ctrl+Z 可撤回）。")
        primary_row.addWidget(self.btn_analyze, 1)
        primary_row.addWidget(self.btn_apply, 2)
        root_layout.addLayout(primary_row)

        layer_row = QtWidgets.QHBoxLayout()
        layer_row.setSpacing(6)
        self.btn_toggle_mute = QtWidgets.QPushButton("静音对比", self)
        self.btn_toggle_mute.setToolTip("切换平滑动画层静音状态以对比原始动画。")

        self.btn_bake = QtWidgets.QPushButton("烘焙合并", self)
        self.btn_bake.setToolTip("将结果动画层合并至 BaseAnimation 并删除该层（支持单步 Ctrl+Z）。")

        self.btn_delete_layer = QtWidgets.QPushButton("删除层", self)
        self.btn_delete_layer.setToolTip("删除目标平滑动画层。")

        self.chk_sparse_bake = QtWidgets.QCheckBox("精简烘焙", self)
        self.chk_sparse_bake.setChecked(True)
        self.chk_sparse_bake.setToolTip(
            "勾选（推荐）：合并时开启 sparseAnimCurveBake 并执行稀疏 Hermite 精简，保留原 Base 与层关键帧；\n"
            "取消勾选：逐帧烘焙区间内属性，可能覆盖原 BaseAnimation 稀疏曲线。"
        )

        layer_row.addWidget(self.btn_toggle_mute)
        layer_row.addWidget(self.chk_sparse_bake)
        layer_row.addWidget(self.btn_bake)
        layer_row.addWidget(self.btn_delete_layer)
        root_layout.addLayout(layer_row)

        self.btn_test_scene = QtWidgets.QPushButton("生成测试场景", self)
        self.btn_test_scene.setToolTip("清空当前场景并创建带锁骨与 stretch_up / stretch_low 的拖拽演示动画。")
        root_layout.addWidget(self.btn_test_scene)

    def _add_node_row(
        self,
        grid: QtWidgets.QGridLayout,
        row: int,
        label_text: str,
        tooltip: str,
    ):
        lbl = QtWidgets.QLabel(label_text, self)
        lbl.setAlignment(_qt_align_right_vcenter())
        lbl.setToolTip(tooltip)

        edit = QtWidgets.QLineEdit(self)
        edit.setToolTip(tooltip)

        pick_btn = QtWidgets.QPushButton("拾取", self)
        pick_btn.setFixedWidth(48)
        pick_btn.setToolTip(f"填入当前 Maya 选中的节点。{tooltip}")

        grid.addWidget(lbl, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(pick_btn, row, 2)
        return edit, pick_btn

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.cb_solve_mode.currentIndexChanged.connect(self._on_solve_mode_changed)
        self.btn_auto_pick.clicked.connect(self._on_auto_pick)
        self.btn_pick_ik_ctrl.clicked.connect(self._on_pick_ik_ctrl)
        self.btn_pick_clavicle.clicked.connect(lambda: self._pick_single(self.le_clavicle))
        self.btn_clear_clavicle.clicked.connect(self._on_clear_clavicle)
        self.btn_pick_shoulder.clicked.connect(lambda: self._pick_single(self.le_shoulder))
        self.btn_pick_elbow.clicked.connect(lambda: self._pick_single(self.le_elbow))
        self.btn_pick_wrist.clicked.connect(lambda: self._pick_single(self.le_wrist))
        self.btn_toggle_joints.toggled.connect(self._on_toggle_joints)

        self.btn_sync_range.clicked.connect(self._sync_playback_range)
        self.chk_loop_mode.toggled.connect(self._on_loop_mode_toggled)
        self.cb_stretch_low.currentTextChanged.connect(lambda _t: self._update_stretch_split_visibility())
        self.le_layer_name.textChanged.connect(self._refresh_layer_status)
        self.cb_key_mode.currentIndexChanged.connect(self._on_key_mode_changed)

        self.btn_preset_light.clicked.connect(lambda: self._apply_preset(40.0, 35.0, 2.5, 8.0))
        self.btn_preset_std.clicked.connect(lambda: self._apply_preset(55.0, 50.0, 3.5, 12.0))
        self.btn_preset_strong.clicked.connect(lambda: self._apply_preset(75.0, 70.0, 5.0, 16.0))

        self.sl_weight.valueChanged.connect(self._on_weight_changed)
        self.sl_weight.sliderPressed.connect(self._on_weight_drag_start)
        self.sl_weight.sliderReleased.connect(self._on_weight_drag_end)

        self.btn_analyze.clicked.connect(self._on_analyze)
        self.btn_apply.clicked.connect(self._on_apply)
        self.btn_toggle_mute.clicked.connect(self._on_toggle_mute)
        self.btn_bake.clicked.connect(self._on_bake_merge)
        self.btn_delete_layer.clicked.connect(self._on_delete_layer)
        self.btn_test_scene.clicked.connect(self._on_create_test_scene)

        self.waveform.frame_clicked.connect(self._jump_to_frame)
        self.btn_prev_pop.clicked.connect(lambda: self._step_problem_frame(-1))
        self.btn_next_pop.clicked.connect(lambda: self._step_problem_frame(1))

        # Persist user preferences cleanly via Maya optionVar
        for w, sig in (
            (self.cb_solve_mode, "currentIndexChanged"),
            (self.cb_key_mode, "currentIndexChanged"),
            (self.cb_sparse_precision, "currentIndexChanged"),
            (self.chk_prefer_existing, "toggled"),
            (self.chk_lock_bounds, "toggled"),
            (self.chk_loop_mode, "toggled"),
            (self.chk_sparse_bake, "toggled"),
            (self.sp_fade_in, "valueChanged"),
            (self.sp_fade_out, "valueChanged"),
            (self.sl_edge_preserve, "valueChanged"),
            (self.sl_stretch_up_ratio, "valueChanged"),
        ):
            getattr(w, sig).connect(lambda *_args: self._save_prefs())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _current_solve_mode(self) -> str:
        return str(self.cb_solve_mode.currentData() or MODE_STRETCH_ONLY)

    def _on_solve_mode_changed(self) -> None:
        mode = self._current_solve_mode()
        uses_stretch = mode in (MODE_STRETCH_ONLY, MODE_CLAVICLE_AND_STRETCH)
        uses_clav = mode in (MODE_CLAVICLE_AND_STRETCH, MODE_CLAVICLE_ONLY, MODE_CLAVICLE_AND_IK)
        is_combo = mode in (MODE_CLAVICLE_AND_STRETCH, MODE_CLAVICLE_AND_IK)

        _set_form_row_visible(self._rig_form, self.stretch_row, uses_stretch)
        _set_form_row_visible(self._rig_form, self.clav_row, uses_clav)

        _set_form_row_visible(self._param_form, self.sl_max_stretch, uses_stretch)
        self._update_stretch_split_visibility()
        _set_form_row_visible(self._param_form, self.sl_clav_share, is_combo)
        _set_form_row_visible(self._param_form, self.sl_clav_max, uses_clav)

    def _update_stretch_split_visibility(self) -> None:
        uses_stretch = self._current_solve_mode() in (MODE_STRETCH_ONLY, MODE_CLAVICLE_AND_STRETCH)
        has_dual = bool(self.cb_stretch_low.currentText().strip())
        _set_form_row_visible(self._param_form, self.sl_stretch_up_ratio, uses_stretch and has_dual)

    def _on_loop_mode_toggled(self, checked: bool) -> None:
        self.chk_lock_bounds.setEnabled(not checked)
        self.sp_fade_in.setEnabled(not checked)
        self.sp_fade_out.setEnabled(not checked)

    def _on_clear_clavicle(self) -> None:
        cur = self.le_clavicle.text().strip()
        if cur:
            self._last_clavicle_ctrl = cur
        self.le_clavicle.clear()

    def _on_toggle_joints(self, checked: bool) -> None:
        self.joints_panel.setVisible(checked)
        arrow = "▾" if checked else "▸"
        self.btn_toggle_joints.setText(f"{arrow} 骨骼节点 (肩 / 肘 / 腕)")

    def _pick_single(self, target_edit: QtWidgets.QLineEdit) -> None:
        sel = maya_ops.get_selected_nodes()
        if not sel:
            cmds.warning("[IK Elbow Smoother] 请先在场景中选中一个节点。")
            return
        target_edit.setText(sel[0])

    def _populate_stretch_attr_combos(
        self,
        ik_ctrl: str,
        preferred_up: Optional[str] = None,
        preferred_low: Optional[str] = None,
    ) -> None:
        attrs = maya_ops.list_writable_custom_numeric_attrs(ik_ctrl)
        auto_up, auto_low = maya_ops.detect_stretch_attrs(ik_ctrl)
        up_sel = preferred_up or auto_up or ""
        low_sel = preferred_low or auto_low or ""

        for combo, chosen in ((self.cb_stretch_up, up_sel), (self.cb_stretch_low, low_sel)):
            combo.blockSignals(True)
            combo.clear()
            if combo is self.cb_stretch_low:
                combo.addItem("")  # allow leaving blank for single-channel unified stretch
            for a in attrs:
                combo.addItem(a)
            if chosen:
                idx = combo.findText(chosen)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                else:
                    combo.setEditText(chosen)
            else:
                combo.setEditText("")
            combo.blockSignals(False)

    def _on_pick_ik_ctrl(self) -> None:
        sel = maya_ops.get_selected_nodes()
        if not sel:
            cmds.warning("[IK Elbow Smoother] 请先选中 IK 手腕控制器。")
            return
        ctrl = sel[0]
        self.le_ik_ctrl.setText(ctrl)
        self._populate_stretch_attr_combos(ctrl)

    def _on_auto_pick(self) -> None:
        detected = maya_ops.auto_detect_arm_rig()
        if not detected:
            cmds.warning("[IK Elbow Smoother] 未识别到手臂 IK 链路，请先选中 IK 手腕控制器。")
            return
        if detected.get("shoulder"):
            self.le_shoulder.setText(str(detected["shoulder"]))
        if detected.get("elbow"):
            self.le_elbow.setText(str(detected["elbow"]))
        if detected.get("wrist"):
            self.le_wrist.setText(str(detected["wrist"]))
        if detected.get("clavicle_ctrl"):
            self.le_clavicle.setText(str(detected["clavicle_ctrl"]))
        else:
            self.le_clavicle.clear()
        if detected.get("ik_ctrl"):
            ctrl = str(detected["ik_ctrl"])
            self.le_ik_ctrl.setText(ctrl)
            self._populate_stretch_attr_combos(
                ctrl,
                preferred_up=str(detected.get("stretch_up_attr") or ""),
                preferred_low=str(detected.get("stretch_low_attr") or ""),
            )

        # Auto-assign independent _L / _R layer when user is still on a default/auto layer name
        cur_layer = self.le_layer_name.text().strip()
        if cur_layer in ("",) + _AUTO_LAYER_NAMES:
            suggested = suggest_side_layer_name(
                self.le_ik_ctrl.text().strip(),
                self.le_shoulder.text().strip(),
            )
            self.le_layer_name.setText(suggested)
            self._refresh_layer_status()

        up_name = self.cb_stretch_up.currentText().strip()
        low_name = self.cb_stretch_low.currentText().strip()
        self._update_stretch_split_visibility()
        limb_label = "腿部 IK" if detected.get("limb_type") == "leg" else "手臂 IK"
        attr_str = f"{up_name} / {low_name}" if low_name else (f"{up_name} (单通道)" if up_name else "-")
        lines = [
            f"自动识别完成 ({limb_label}):",
            f"  IK 控制器 : {self.le_ik_ctrl.text() or '(未识别)'}",
            f"  骨骼链路  : {self.le_shoulder.text()} -> {self.le_elbow.text()} -> {self.le_wrist.text()}",
            f"  锁骨控制器: {self.le_clavicle.text() or '(无/未发现)'}",
            f"  拉伸属性  : {attr_str}",
        ]
        for note_item in (detected.get("notes") or []):
            lines.append(f"  提示      : {note_item}")
        if self.le_ik_ctrl.text() and not detected.get("notes"):
            note = maya_ops.inspect_ctrl_constraint_note(self.le_ik_ctrl.text())
            if note:
                lines.append(f"  约束状态  : {note}")
        self.txt_report.setPlainText("\n".join(lines))

    def _on_key_mode_changed(self) -> None:
        mode = str(self.cb_key_mode.currentData())
        is_adaptive = (mode == "sparse_adaptive")
        self.cb_sparse_precision.setEnabled(is_adaptive)
        self.chk_prefer_existing.setEnabled(is_adaptive)

    def _sync_playback_range(self) -> None:
        start, end = maya_ops.get_playback_range()
        self.sp_start.setValue(start)
        self.sp_end.setValue(end)

    def _apply_preset(
        self,
        cushion: float,
        smooth: float,
        max_stretch: float,
        clav_max: float,
    ) -> None:
        self.sl_cushion.setValue(cushion)
        self.sl_smooth.setValue(smooth)
        self.sl_max_stretch.setValue(max_stretch)
        self.sl_clav_max.setValue(clav_max)

    def _on_weight_drag_start(self) -> None:
        layer_name = self._get_layer_name()
        if maya_ops.layer_exists(layer_name):
            self._drag_start_weight = maya_ops.get_layer_weight(layer_name)
        else:
            self._drag_start_weight = None

    def _on_weight_changed(self, val_pct: float) -> None:
        layer_name = self._get_layer_name()
        if not maya_ops.layer_exists(layer_name):
            return
        w = val_pct / 100.0
        if self.sl_weight.slider.isSliderDown():
            maya_ops.set_layer_weight(layer_name, w, undoable=False)
        else:
            maya_ops.set_layer_weight(layer_name, w, undoable=True)

    def _on_weight_drag_end(self) -> None:
        layer_name = self._get_layer_name()
        if self._drag_start_weight is not None and maya_ops.layer_exists(layer_name):
            final_w = self.sl_weight.value() / 100.0
            maya_ops.set_layer_weight(layer_name, self._drag_start_weight, undoable=False)
            maya_ops.set_layer_weight(layer_name, final_w, undoable=True)
        self._drag_start_weight = None

    def _get_layer_name(self) -> str:
        name = self.le_layer_name.text().strip()
        return name if name else maya_ops.DEFAULT_LAYER_NAME

    def _refresh_layer_status(self) -> None:
        layer_name = self._get_layer_name()
        exists = maya_ops.layer_exists(layer_name)
        if not exists:
            self.lbl_layer_status.setText("未创建")
            self.btn_toggle_mute.setEnabled(False)
            self.chk_sparse_bake.setEnabled(False)
            self.btn_bake.setEnabled(False)
            self.btn_delete_layer.setEnabled(False)
            self.btn_toggle_mute.setText("静音对比")
            return

        muted = maya_ops.is_layer_muted(layer_name)
        self.lbl_layer_status.setText("已静音" if muted else "生效中")
        self.btn_toggle_mute.setEnabled(True)
        self.chk_sparse_bake.setEnabled(True)
        self.btn_bake.setEnabled(True)
        self.btn_delete_layer.setEnabled(True)
        self.btn_toggle_mute.setText("启用层" if muted else "静音对比")

    def _collect_stretch_target(self, include_clavicle: bool = False) -> maya_ops.StretchRigTarget:
        clav = None
        if include_clavicle:
            clav = self.le_clavicle.text().strip() or None
            if not clav:
                raise ValueError("当前模式需要指定锁骨控制器（可点「自动识别」或手动拾取）。")
        return maya_ops.StretchRigTarget(
            shoulder=self.le_shoulder.text().strip(),
            elbow=self.le_elbow.text().strip(),
            wrist=self.le_wrist.text().strip(),
            ik_ctrl=self.le_ik_ctrl.text().strip(),
            stretch_up_attr=self.cb_stretch_up.currentText().strip(),
            stretch_low_attr=self.cb_stretch_low.currentText().strip(),
            clavicle_ctrl=clav,
        )

    def _collect_stretch_params(self, include_clavicle: bool = False) -> math_utils.StretchSmoothParams:
        tol_pct = float(self.cb_sparse_precision.currentData() or 0.12)
        clav_share = math_utils.clamp(self.sl_clav_share.value() / 100.0, 0.0, 1.0) if include_clavicle else 0.0
        clav_max = self.sl_clav_max.value() if include_clavicle else 0.0
        prot_frames = math_utils.parse_frame_list(self.le_protected_frames.text())
        return math_utils.StretchSmoothParams(
            cushion_strength=self.sl_cushion.value(),
            smooth_strength=self.sl_smooth.value(),
            max_stretch_pct=self.sl_max_stretch.value(),
            stretch_up_ratio=math_utils.clamp(self.sl_stretch_up_ratio.value() / 100.0, 0.0, 1.0),
            fade_in_frames=self.sp_fade_in.value(),
            fade_out_frames=self.sp_fade_out.value(),
            lock_boundary_frames=bool(self.chk_lock_bounds.isChecked()),
            loop_mode=bool(self.chk_loop_mode.isChecked()),
            protected_frames=prot_frames,
            edge_preserve_deg=self.sl_edge_preserve.value(),
            clavicle_share=clav_share,
            max_clavicle_angle_deg=clav_max,
            layer_weight=self.sl_weight.value() / 100.0,
            key_mode=str(self.cb_key_mode.currentData() or "sparse_adaptive"),
            sparse_tol_pct=tol_pct,
            sparse_rot_tol=tol_pct * 2.1,
            prefer_existing_keys=bool(self.chk_prefer_existing.isChecked()),
        )

    def _collect_arm_nodes(self, require_clavicle: bool = False) -> maya_ops.ArmRigNodes:
        clav = self.le_clavicle.text().strip() or None
        if require_clavicle and not clav:
            raise ValueError("当前模式需要指定锁骨控制器（可点「自动识别」或手动拾取）。")
        return maya_ops.ArmRigNodes(
            shoulder=self.le_shoulder.text().strip(),
            elbow=self.le_elbow.text().strip(),
            wrist=self.le_wrist.text().strip(),
            ik_ctrl=self.le_ik_ctrl.text().strip(),
            clavicle_ctrl=clav,
        )

    def _collect_arm_params(self, mode: str) -> math_utils.SmoothParams:
        c_norm = math_utils.clamp(self.sl_cushion.value() / 100.0, 0.0, 1.0)
        s_norm = math_utils.clamp(self.sl_smooth.value() / 100.0, 0.0, 1.0)
        tol_val = float(self.cb_sparse_precision.currentData() or 0.12)

        if mode == MODE_CLAVICLE_ONLY:
            clav_share = 1.0
            write_clav = True
            write_ik = False
        elif mode == MODE_IK_ONLY:
            clav_share = 0.0
            write_clav = False
            write_ik = True
        else:  # MODE_CLAVICLE_AND_IK
            clav_share = math_utils.clamp(self.sl_clav_share.value() / 100.0, 0.0, 1.0)
            write_clav = clav_share > 1e-6
            write_ik = True

        cap_ratio = 0.996 - 0.024 * c_norm
        knee_ratio = math_utils.clamp(0.968 - 0.108 * c_norm, 0.80, cap_ratio - 0.008)
        sigma = 5.0 * s_norm
        smooth_start = math_utils.clamp(0.84 - 0.16 * s_norm, 0.50, knee_ratio)

        prot_frames = math_utils.parse_frame_list(self.le_protected_frames.text())
        return math_utils.SmoothParams(
            knee_ratio=knee_ratio,
            cap_ratio=cap_ratio,
            gaussian_sigma=sigma,
            smooth_start_ratio=smooth_start,
            clavicle_share=clav_share,
            max_clavicle_angle_deg=self.sl_clav_max.value(),
            fade_in_frames=self.sp_fade_in.value(),
            fade_out_frames=self.sp_fade_out.value(),
            lock_boundary_frames=bool(self.chk_lock_bounds.isChecked()),
            loop_mode=bool(self.chk_loop_mode.isChecked()),
            protected_frames=prot_frames,
            edge_preserve_deg=self.sl_edge_preserve.value(),
            write_ik_translate=write_ik,
            write_clavicle=write_clav,
            layer_weight=self.sl_weight.value() / 100.0,
            key_mode=str(self.cb_key_mode.currentData() or "sparse_adaptive"),
            sparse_pos_tol=tol_val * 0.67,
            sparse_rot_tol=tol_val * 2.1,
            prefer_existing_keys=bool(self.chk_prefer_existing.isChecked()),
        )

    def _collect_stretch_attrs_to_clear(self) -> List[str]:
        attrs = []
        for a in (
            self.cb_stretch_up.currentText().strip(),
            self.cb_stretch_low.currentText().strip(),
        ):
            if a and a not in attrs:
                attrs.append(a)
        return attrs

    def _format_stretch_report(
        self,
        title: str,
        res: math_utils.StretchSolveResult,
        frames: List[int],
        up_attr: str,
        low_attr: str,
        summary: Optional[maya_ops.StretchApplySummary] = None,
    ) -> str:
        straight_frames = [frames[i] for i in res.straight_frame_indices if i < len(frames)]
        range_str = math_utils.format_frame_ranges(straight_frames)
        pop_drop = 0.0
        if res.before_max_pop_deg > 1e-4:
            pop_drop = 100.0 * (1.0 - res.after_max_pop_deg / res.before_max_pop_deg)
        bound_str = (
            "循环无缝(首尾同姿)"
            if self.chk_loop_mode.isChecked()
            else ("已锁定(0 偏移)" if self.chk_lock_bounds.isChecked() else "未锁定")
        )

        attr_label = f"{up_attr} / {low_attr}" if low_attr else f"{up_attr} (单通道)"
        mode_txt = (
            f"肩膀旋转 + 拉伸 ({attr_label})"
            if self._current_solve_mode() == MODE_CLAVICLE_AND_STRETCH
            else f"拉伸属性 ({attr_label})"
        )
        offset_parts = [f"微拉最大 +{res.max_stretch_applied_pct:.2f}%"]
        if self._current_solve_mode() == MODE_CLAVICLE_AND_STRETCH:
            offset_parts.insert(0, f"锁骨最大 {res.max_clavicle_angle_deg:.2f}°")

        lines = [
            f"{title}",
            f"  模式/属性 : {mode_txt} | 边界: {bound_str}",
            f"  接近绷直  : {res.before_straight_count} 帧 ({range_str})",
            f"  最直肘角  : {res.before_max_angle_deg:.1f}° -> {res.after_max_angle_deg:.1f}° | 弹跳变化: {pop_drop:+.1f}%",
            f"  偏移开销  : {' | '.join(offset_parts)}",
        ]
        if res.pole_flip_indices:
            flip_frames = [frames[i] for i in res.pole_flip_indices if i < len(frames)]
            lines.append(
                f"  ⚠ 极向量  : 疑似穿轴翻转 {len(flip_frames)} 处 ({math_utils.format_frame_ranges(flip_frames)})，建议检查 Pole Vector"
            )
        if summary is not None and summary.total_frames > 0:
            key_parts = [f"拉伸 {summary.written_key_count}/{summary.total_frames}"]
            if summary.keyed_clavicle_attrs:
                key_parts.insert(0, f"锁骨 {summary.clavicle_key_count}/{summary.total_frames}")
            lines.append(f"  关键帧数  : {' | '.join(key_parts)}")
            fb_note = _format_fallback_note((
                ("锁骨", summary.used_fallback_clavicle, summary.fallback_reason_clavicle),
                ("拉伸", summary.used_fallback, summary.fallback_reason),
            ))
            if fb_note:
                lines.append(f"  提示      : {fb_note}")
            if summary.pre_auto_stretch_detected:
                lines.append("  自动拉伸  : 检测到绑定含超伸 Auto-Stretch，已自动补足接管偏移量使绷直帧真正弯曲。")
        return "\n".join(lines)

    def _format_arm_report(
        self,
        title: str,
        mode_label: str,
        res: math_utils.SequenceSolveResult,
        summary: Optional[maya_ops.ApplySummary] = None,
    ) -> str:
        b = res.before_metrics
        a = res.after_metrics
        pop_drop = 0.0
        if b.max_angular_accel_deg > 1e-4:
            pop_drop = 100.0 * (1.0 - a.max_angular_accel_deg / b.max_angular_accel_deg)
        bound_str = (
            "循环无缝(首尾同姿)"
            if self.chk_loop_mode.isChecked()
            else ("已锁定(0 偏移)" if self.chk_lock_bounds.isChecked() else "未锁定")
        )

        lines = [
            f"{title}",
            f"  模式      : {mode_label} | 边界: {bound_str}",
            f"  最直肘角  : {b.max_elbow_angle_deg:.1f}° -> {a.max_elbow_angle_deg:.1f}° | 弹跳变化: {pop_drop:+.1f}%",
            f"  绷直帧数  : {b.near_straight_frame_count} -> {a.near_straight_frame_count} 帧",
            f"  偏移开销  : 锁骨最大 {res.max_clavicle_angle_deg:.2f}° | IK 位移最大 {res.max_ik_offset:.3f} cm",
        ]
        if b.pole_flip_indices:
            sf = self.sp_start.value()
            flip_frames = [sf + i for i in b.pole_flip_indices]
            lines.append(
                f"  ⚠ 极向量  : 疑似穿轴翻转 {len(flip_frames)} 处 ({math_utils.format_frame_ranges(flip_frames)})，建议检查 Pole Vector"
            )
        if summary is not None and summary.total_frames > 0:
            parts = []
            if summary.keyed_ik_attrs:
                parts.append(f"IK {summary.ik_key_count}/{summary.total_frames}")
            if summary.keyed_clavicle_attrs:
                parts.append(f"锁骨 {summary.clavicle_key_count}/{summary.total_frames}")
            if parts:
                lines.append(f"  关键帧数  : {' | '.join(parts)}")
            fb_note = _format_fallback_note((
                ("锁骨", summary.used_fallback_clavicle, summary.fallback_reason_clavicle),
                ("IK", summary.used_fallback_ik, summary.fallback_reason_ik),
            ))
            if fb_note:
                lines.append(f"  提示      : {fb_note}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _on_analyze(self) -> None:
        try:
            mode = self._current_solve_mode()
            sf = self.sp_start.value()
            ef = self.sp_end.value()
            layer_name = self._get_layer_name()

            if mode in (MODE_STRETCH_ONLY, MODE_CLAVICLE_AND_STRETCH):
                with_clav = (mode == MODE_CLAVICLE_AND_STRETCH)
                target = self._collect_stretch_target(include_clavicle=with_clav)
                params = self._collect_stretch_params(include_clavicle=with_clav)
                res, frames = maya_ops.analyze_stretch_smoothing(
                    target=target,
                    start_frame=sf,
                    end_frame=ef,
                    params=params,
                    layer_name=layer_name,
                )
                self.txt_report.setPlainText(
                    self._format_stretch_report(
                        "分析结果 (只读)",
                        res,
                        frames,
                        target.stretch_up_attr,
                        target.stretch_low_attr,
                    )
                )
                self._update_waveform_from_stretch(frames, res)
            else:
                nodes = self._collect_arm_nodes(require_clavicle=(mode == MODE_CLAVICLE_ONLY))
                params = self._collect_arm_params(mode)
                res = maya_ops.analyze_arm_animation(
                    nodes=nodes,
                    start_frame=sf,
                    end_frame=ef,
                    params=params,
                    layer_name=layer_name,
                )
                self.txt_report.setPlainText(
                    self._format_arm_report(
                        "分析结果 (只读)",
                        self.cb_solve_mode.currentText(),
                        res,
                    )
                )
                self._update_waveform_from_arm(list(range(sf, ef + 1)), res)
        except Exception as exc:
            self._handle_error("分析失败", exc)

    def _on_apply(self) -> None:
        try:
            mode = self._current_solve_mode()
            sf = self.sp_start.value()
            ef = self.sp_end.value()
            layer_name = self._get_layer_name()

            if mode in (MODE_STRETCH_ONLY, MODE_CLAVICLE_AND_STRETCH):
                with_clav = (mode == MODE_CLAVICLE_AND_STRETCH)
                target = self._collect_stretch_target(include_clavicle=with_clav)
                params = self._collect_stretch_params(include_clavicle=with_clav)
                use_clav_st = bool(with_clav and target.clavicle_ctrl)
                clear_clav = None if use_clav_st else (self.le_clavicle.text().strip() or self._last_clavicle_ctrl)
                summary = maya_ops.apply_stretch_smoothing(
                    target=target,
                    start_frame=sf,
                    end_frame=ef,
                    params=params,
                    layer_name=layer_name,
                    clear_clavicle_ctrl=clear_clav,
                )
                self._last_clavicle_ctrl = target.clavicle_ctrl if use_clav_st else None
                self.le_layer_name.setText(summary.layer_name)
                self._refresh_layer_status()
                frames = list(range(summary.frame_start, summary.frame_end + 1))
                self.txt_report.setPlainText(
                    self._format_stretch_report(
                        f"已应用: {summary.layer_name} ({summary.frame_start}-{summary.frame_end})",
                        summary.solve_result,
                        frames,
                        summary.stretch_up_attr,
                        summary.stretch_low_attr,
                        summary=summary,
                    )
                )
                self._update_waveform_from_stretch(frames, summary.solve_result)
            else:
                nodes = self._collect_arm_nodes(require_clavicle=(mode == MODE_CLAVICLE_ONLY))
                params = self._collect_arm_params(mode)
                use_clav = bool(params.write_clavicle and nodes.clavicle_ctrl)
                clear_clav = None if use_clav else (self.le_clavicle.text().strip() or self._last_clavicle_ctrl)
                summary = maya_ops.apply_elbow_smoothing(
                    nodes=nodes,
                    start_frame=sf,
                    end_frame=ef,
                    params=params,
                    layer_name=layer_name,
                    clear_stretch_attrs=self._collect_stretch_attrs_to_clear(),
                    clear_clavicle_ctrl=clear_clav,
                )
                self._last_clavicle_ctrl = nodes.clavicle_ctrl if use_clav else None
                self.le_layer_name.setText(summary.layer_name)
                self._refresh_layer_status()
                self.txt_report.setPlainText(
                    self._format_arm_report(
                        f"已应用: {summary.layer_name} ({summary.frame_start}-{summary.frame_end})",
                        self.cb_solve_mode.currentText(),
                        summary.solve_result,
                        summary=summary,
                    )
                )
                self._update_waveform_from_arm(
                    list(range(summary.frame_start, summary.frame_end + 1)),
                    summary.solve_result,
                )
        except Exception as exc:
            self._handle_error("应用失败", exc)

    def _on_toggle_mute(self) -> None:
        try:
            layer_name = self._get_layer_name()
            muted = maya_ops.toggle_layer_mute(layer_name)
            self._refresh_layer_status()
            state_str = "已静音" if muted else "已启用"
            self.txt_report.appendPlainText(f"\n[{layer_name}] {state_str}")
        except Exception as exc:
            self._handle_error("切换静音失败", exc)

    def _on_bake_merge(self) -> None:
        try:
            layer_name = self._get_layer_name()
            sparse_bake = bool(self.chk_sparse_bake.isChecked())
            mode_note = (
                "【精简烘焙已开启】合并后将执行稀疏 Hermite 精简，尽量保留原 BaseAnimation 与层的关键帧。"
                if sparse_bake
                else "【警告：精简烘焙已关闭】将逐帧烘焙区间内全部相关属性，原 BaseAnimation 的稀疏曲线会被压成逐帧红线！"
            )
            yes_btn, no_btn = _qt_msg_buttons()
            reply = QtWidgets.QMessageBox.question(
                self,
                "确认烘焙合并",
                f"将动画层 '{layer_name}' 合并到 BaseAnimation 并删除该层？\n"
                f"帧范围：{self.sp_start.value()} - {self.sp_end.value()}\n\n"
                f"{mode_note}",
                yes_btn | no_btn,
                no_btn,
            )
            if reply != yes_btn:
                return
            baked = maya_ops.bake_and_merge_layer(
                layer_name=layer_name,
                start_frame=self.sp_start.value(),
                end_frame=self.sp_end.value(),
                sparse_bake=sparse_bake,
            )
            self._refresh_layer_status()
            bake_tag = "精简" if sparse_bake else "逐帧"
            self.txt_report.appendPlainText(
                f"\n[烘焙合并-{bake_tag}] 已合并 {len(baked)} 条属性并移除 '{layer_name}'。"
            )
        except Exception as exc:
            self._handle_error("烘焙合并失败", exc)

    def _on_delete_layer(self) -> None:
        try:
            layer_name = self._get_layer_name()
            removed = maya_ops.delete_layer(layer_name)
            self._refresh_layer_status()
            if removed:
                self.txt_report.appendPlainText(f"\n[已删除] '{layer_name}'")
        except Exception as exc:
            self._handle_error("删除动画层失败", exc)

    def _on_create_test_scene(self) -> None:
        try:
            yes_btn, no_btn = _qt_msg_buttons()
            if cmds.file(q=True, modified=True):
                reply = QtWidgets.QMessageBox.question(
                    self,
                    "确认新建测试场景",
                    "当前场景有未保存的修改。生成测试场景会清空当前场景，是否继续？",
                    yes_btn | no_btn,
                    no_btn,
                )
                if reply != yes_btn:
                    return

            from . import test_scene

            info = test_scene.create_drag_test_scene(new_scene=True)
            self.le_shoulder.setText(str(info["shoulder"]))
            self.le_elbow.setText(str(info["elbow"]))
            self.le_wrist.setText(str(info["wrist"]))
            self.le_ik_ctrl.setText(str(info["ik_ctrl"]))
            self.le_clavicle.setText(str(info["clavicle_ctrl"]))
            self._populate_stretch_attr_combos(
                str(info["ik_ctrl"]),
                preferred_up=str(info["stretch_up_attr"]),
                preferred_low=str(info["stretch_low_attr"]),
            )
            self.sp_start.setValue(int(info["start_frame"]))
            self.sp_end.setValue(int(info["end_frame"]))
            self._refresh_layer_status()
            self._on_analyze()
        except Exception as exc:
            self._handle_error("生成测试场景失败", exc)

    def _update_waveform(
        self,
        frames: List[int],
        before_angles: List[float],
        after_angles: List[float],
        straight_indices: List[int],
        flip_indices: List[int],
    ) -> None:
        n = min(len(frames), len(before_angles), len(after_angles))
        straight_f = [frames[i] for i in straight_indices if 0 <= i < n]
        flip_f = [frames[i] for i in flip_indices if 0 <= i < n]
        pop_f: List[int] = []
        if n >= 3:
            accs = [
                (abs(before_angles[i + 1] - 2.0 * before_angles[i] + before_angles[i - 1]), i)
                for i in range(1, n - 1)
            ]
            max_acc = max((a for a, _ in accs), default=0.0)
            if max_acc >= 3.0:
                thresh = max(3.0, 0.55 * max_acc)
                pop_f = [frames[i] for a, i in accs if a >= thresh]
        self._problem_frames = sorted(set(straight_f) | set(flip_f) | set(pop_f))
        has_prob = bool(self._problem_frames)
        self.btn_prev_pop.setEnabled(has_prob)
        self.btn_next_pop.setEnabled(has_prob)
        if has_prob:
            flip_tag = f" / 翻转 {len(flip_f)}" if flip_f else ""
            self.lbl_pop_info.setText(f"问题帧: {len(self._problem_frames)}{flip_tag}")
        else:
            self.lbl_pop_info.setText("问题帧: 0")
        cur_f = int(round(cmds.currentTime(q=True)))
        self.waveform.set_data(frames, before_angles, after_angles, self._problem_frames, flip_f, cur_f)

    def _update_waveform_from_stretch(self, frames: List[int], res: math_utils.StretchSolveResult) -> None:
        self._update_waveform(
            frames,
            res.before_angles_deg,
            res.after_angles_deg,
            res.straight_frame_indices,
            res.pole_flip_indices,
        )

    def _update_waveform_from_arm(self, frames: List[int], res: math_utils.SequenceSolveResult) -> None:
        straight_idx = [i for i, r in enumerate(res.before_metrics.ratios) if r >= 0.985]
        self._update_waveform(
            frames,
            res.before_metrics.elbow_angles_deg,
            res.after_metrics.elbow_angles_deg,
            straight_idx,
            res.before_metrics.pole_flip_indices,
        )

    def _jump_to_frame(self, frame: int) -> None:
        with maya_ops.suspend_undo():
            cmds.currentTime(int(frame), edit=True)
        self.waveform.set_current_frame(int(frame))

    def _step_problem_frame(self, direction: int) -> None:
        if not self._problem_frames:
            return
        cur = int(round(cmds.currentTime(q=True)))
        if direction > 0:
            cands = [f for f in self._problem_frames if f > cur]
            target = cands[0] if cands else self._problem_frames[0]
        else:
            cands = [f for f in self._problem_frames if f < cur]
            target = cands[-1] if cands else self._problem_frames[-1]
        self._jump_to_frame(target)

    def _load_prefs(self) -> None:
        self._loading_prefs = True
        try:
            def _opt_str(key: str) -> Optional[str]:
                full = f"{_OPTION_PREFIX}{key}"
                return str(cmds.optionVar(q=full)) if cmds.optionVar(exists=full) else None

            def _opt_int(key: str) -> Optional[int]:
                full = f"{_OPTION_PREFIX}{key}"
                return int(cmds.optionVar(q=full)) if cmds.optionVar(exists=full) else None

            def _opt_flt(key: str) -> Optional[float]:
                full = f"{_OPTION_PREFIX}{key}"
                return float(cmds.optionVar(q=full)) if cmds.optionVar(exists=full) else None

            m = _opt_str("solve_mode")
            if m:
                idx = self.cb_solve_mode.findData(m)
                if idx >= 0:
                    self.cb_solve_mode.setCurrentIndex(idx)
            km = _opt_str("key_mode")
            if km:
                idx = self.cb_key_mode.findData(km)
                if idx >= 0:
                    self.cb_key_mode.setCurrentIndex(idx)
            sp = _opt_int("sparse_precision_idx")
            if sp is not None and 0 <= sp < self.cb_sparse_precision.count():
                self.cb_sparse_precision.setCurrentIndex(sp)
            for key, chk in (
                ("prefer_existing", self.chk_prefer_existing),
                ("lock_bounds", self.chk_lock_bounds),
                ("loop_mode", self.chk_loop_mode),
                ("sparse_bake", self.chk_sparse_bake),
            ):
                iv = _opt_int(key)
                if iv is not None:
                    chk.setChecked(bool(iv))
            fi = _opt_int("fade_in")
            if fi is not None:
                self.sp_fade_in.setValue(max(0, min(500, fi)))
            fo = _opt_int("fade_out")
            if fo is not None:
                self.sp_fade_out.setValue(max(0, min(500, fo)))
            ep = _opt_flt("edge_preserve")
            if ep is not None:
                self.sl_edge_preserve.setValue(max(0.0, min(40.0, ep)))
            sr = _opt_flt("stretch_up_ratio")
            if sr is not None:
                self.sl_stretch_up_ratio.setValue(max(0.0, min(100.0, sr)))
        except (RuntimeError, ValueError, TypeError) as exc:
            cmds.warning(f"[IK Elbow Smoother] 读取偏好 optionVar 失败，已回退默认值: {exc}")
        finally:
            self._loading_prefs = False

    def _save_prefs(self) -> None:
        if self._loading_prefs:
            return
        try:
            cmds.optionVar(sv=(f"{_OPTION_PREFIX}solve_mode", self._current_solve_mode()))
            cmds.optionVar(sv=(f"{_OPTION_PREFIX}key_mode", str(self.cb_key_mode.currentData() or "sparse_adaptive")))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}sparse_precision_idx", int(self.cb_sparse_precision.currentIndex())))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}prefer_existing", int(self.chk_prefer_existing.isChecked())))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}lock_bounds", int(self.chk_lock_bounds.isChecked())))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}loop_mode", int(self.chk_loop_mode.isChecked())))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}sparse_bake", int(self.chk_sparse_bake.isChecked())))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}fade_in", int(self.sp_fade_in.value())))
            cmds.optionVar(iv=(f"{_OPTION_PREFIX}fade_out", int(self.sp_fade_out.value())))
            cmds.optionVar(fv=(f"{_OPTION_PREFIX}edge_preserve", float(self.sl_edge_preserve.value())))
            cmds.optionVar(fv=(f"{_OPTION_PREFIX}stretch_up_ratio", float(self.sl_stretch_up_ratio.value())))
        except RuntimeError as exc:
            cmds.warning(f"[IK Elbow Smoother] 保存偏好 optionVar 失败: {exc}")

    def closeEvent(self, event) -> None:
        self._save_prefs()
        super().closeEvent(event)

    def _handle_error(self, title: str, exc: Exception) -> None:
        if not isinstance(exc, ValueError):
            traceback.print_exc()
        cmds.warning(f"[IK Elbow Smoother] {title}: {exc}")
        QtWidgets.QMessageBox.warning(self, title, str(exc))


def suggest_side_layer_name(ik_ctrl: str, shoulder: str = "") -> str:
    """Return IK_Elbow_Smoother_L / _R when a side token is recognized, else default."""
    side = maya_ops._extract_side_token(ik_ctrl or shoulder) or maya_ops._extract_side_token(shoulder)
    if side == "L":
        return "IK_Elbow_Smoother_L"
    if side == "R":
        return "IK_Elbow_Smoother_R"
    return maya_ops.DEFAULT_LAYER_NAME


# ---------------------------------------------------------------------------
# Singleton entry point
# ---------------------------------------------------------------------------

def show_ui() -> IKElbowSmootherDialog:
    """Show the singleton IK Elbow Smoother dialog (focusing if already open)."""
    global _WINDOW_INSTANCE
    if _WINDOW_INSTANCE is not None and shiboken.isValid(_WINDOW_INSTANCE):
        _WINDOW_INSTANCE.show()
        _WINDOW_INSTANCE.raise_()
        _WINDOW_INSTANCE.activateWindow()
        _WINDOW_INSTANCE._refresh_layer_status()
        return _WINDOW_INSTANCE

    close_existing_ui()
    parent = get_maya_main_window()
    dlg = IKElbowSmootherDialog(parent=parent)
    _WINDOW_INSTANCE = dlg
    dlg.show()
    return dlg
