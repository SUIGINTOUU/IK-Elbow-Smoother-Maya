# -*- coding: utf-8 -*-
"""Simplified animator-friendly PySide6 / PySide2 panel for IK Elbow Smoother.

Core workflow (game-animation safe):
- Zero edits to IK controller Translate / Rotate / Scale.
- Zero edits to skeleton joints.
- Modifies ONLY `stretch_up` & `stretch_low` (or any chosen upper/lower stretch
  attributes) inside an independent Additive AnimLayer with sparse Bezier keys.
- Prefers PySide6 + shiboken6 (Maya 2025/2026/2027+), falls back automatically
  to PySide2 + shiboken2 (Maya 2022/2023/2024).
- Singleton window management with 100% Chinese ToolTip coverage.
"""

from __future__ import annotations

import traceback
from typing import List, Optional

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

WINDOW_OBJECT_NAME = "IKElbowSmootherMainWindow"
WINDOW_TITLE = "IK Elbow Smoother - IK 手肘防弹跳平滑工具"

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
# Reusable paired Slider + DoubleSpinBox control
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
        layout.setSpacing(8)

        self.slider = QtWidgets.QSlider(_qt_horizontal(), self)
        self.slider.setMinimumWidth(160)
        self.slider.setRange(int(round(minimum * self._scale)), int(round(maximum * self._scale)))
        self.slider.setValue(int(round(value * self._scale)))

        self.spin = QtWidgets.QDoubleSpinBox(self)
        self.spin.setDecimals(decimals)
        self.spin.setRange(minimum, maximum)
        self.spin.setSingleStep(step)
        self.spin.setValue(value)
        if suffix:
            self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(90)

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
# Main tool dialog
# ---------------------------------------------------------------------------

class IKElbowSmootherDialog(QtWidgets.QDialog):
    """Streamlined Maya tool panel adjusting ONLY Stretch Up / Stretch Low."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setObjectName(WINDOW_OBJECT_NAME)
        self.setWindowTitle(f"{WINDOW_TITLE} ({QT_BINDING})")
        self.setWindowFlags(self.windowFlags() | _qt_window_flag())
        self.setMinimumWidth(510)
        self.resize(540, 740)
        self._drag_start_weight: Optional[float] = None

        self._build_ui()
        self._connect_signals()
        self._sync_playback_range()
        self._refresh_layer_status()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QLabel#promiseBanner {
                background-color: #263645;
                color: #cfe6ff;
                border: 1px solid #3c5b78;
                border-radius: 4px;
                padding: 6px 8px;
                font-weight: bold;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #555555;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QPushButton#autoPickBtn {
                background-color: #3a5a40;
                color: #ffffff;
                font-weight: bold;
                padding: 6px 10px;
                border-radius: 4px;
            }
            QPushButton#autoPickBtn:hover {
                background-color: #497251;
            }
            QPushButton#applyBtn {
                background-color: #2f6f9f;
                color: #ffffff;
                font-weight: bold;
                padding: 7px 12px;
                border-radius: 4px;
            }
            QPushButton#applyBtn:hover {
                background-color: #3a84bd;
            }
            QPushButton#applyBtn:pressed {
                background-color: #24577d;
            }
            QPlainTextEdit#reportBox {
                background-color: #252525;
                color: #dcdcdc;
                border: 1px solid #444444;
                border-radius: 3px;
                font-family: "Microsoft YaHei", Consolas, monospace;
                font-size: 11px;
            }
            """
        )

        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        banner = QtWidgets.QLabel(
            "安全承诺：不改 IK 位移/旋转/缩放 · 不动骨骼 · 仅微调 Stretch Up / Low 写入稀疏动画层",
            self,
        )
        banner.setObjectName("promiseBanner")
        banner.setWordWrap(True)
        root_layout.addWidget(banner)

        # 1. Target Controller & Stretch Attributes
        rig_group = QtWidgets.QGroupBox("1. 一键自动识别（选中 IK 手腕控制器即可）", self)
        rig_layout = QtWidgets.QVBoxLayout(rig_group)
        rig_layout.setSpacing(6)

        self.btn_auto_pick = QtWidgets.QPushButton("一键自动识别（选中 IK 手腕控制器即可全自动填入）", self)
        self.btn_auto_pick.setObjectName("autoPickBtn")
        self.btn_auto_pick.setMinimumHeight(30)
        self.btn_auto_pick.setToolTip(
            "在视口里只需选中 1 个 IK 手腕控制器（如 rt_hand_ik_ctrl），点此按钮将自动识别：\n"
            "1. 控制器上的上臂/下臂拉伸属性（stretch_up / stretch_low）；\n"
            "2. 对应的肩、肘、腕三节骨骼（仅用于只读测算角度，绝不修改骨骼）。"
        )
        rig_layout.addWidget(self.btn_auto_pick)

        ctrl_grid = QtWidgets.QGridLayout()
        ctrl_grid.setSpacing(6)

        self.le_ik_ctrl = QtWidgets.QLineEdit(self)
        self.le_ik_ctrl.setToolTip("IK 手腕控制器名称（仅修改其上/下臂拉伸自定义属性，绝不修改位移/旋转/缩放）。")
        self.btn_pick_ik_ctrl = QtWidgets.QPushButton("拾取", self)
        self.btn_pick_ik_ctrl.setFixedWidth(54)
        self.btn_pick_ik_ctrl.setToolTip("拾取当前选中的 IK 手腕控制器，并自动刷新其自定义拉伸属性列表。")

        lbl_ik = QtWidgets.QLabel("IK 控制器:", self)
        lbl_ik.setAlignment(_qt_align_right_vcenter())
        ctrl_grid.addWidget(lbl_ik, 0, 0)
        ctrl_grid.addWidget(self.le_ik_ctrl, 0, 1, 1, 3)
        ctrl_grid.addWidget(self.btn_pick_ik_ctrl, 0, 4)

        self.cb_stretch_up = QtWidgets.QComboBox(self)
        self.cb_stretch_up.setEditable(True)
        self.cb_stretch_up.setToolTip("上臂拉伸自定义属性名（例如 TrapMan01 的 stretch_up）；支持自动识别或手动下拉选择。")

        self.cb_stretch_low = QtWidgets.QComboBox(self)
        self.cb_stretch_low.setEditable(True)
        self.cb_stretch_low.setToolTip("下臂拉伸自定义属性名（例如 TrapMan01 的 stretch_low）；支持自动识别或手动下拉选择。")

        lbl_up = QtWidgets.QLabel("上臂拉伸:", self)
        lbl_up.setAlignment(_qt_align_right_vcenter())
        lbl_low = QtWidgets.QLabel("下臂拉伸:", self)
        lbl_low.setAlignment(_qt_align_right_vcenter())

        ctrl_grid.addWidget(lbl_up, 1, 0)
        ctrl_grid.addWidget(self.cb_stretch_up, 1, 1)
        ctrl_grid.addWidget(lbl_low, 1, 2)
        ctrl_grid.addWidget(self.cb_stretch_low, 1, 3, 1, 2)
        rig_layout.addLayout(ctrl_grid)

        # Collapsible read-only measurement joints drawer (keeps UI uncluttered)
        self.btn_toggle_joints = QtWidgets.QPushButton("▸ 查看/微调只读测距骨骼（肩 / 肘 / 腕，自动识别已填好）", self)
        self.btn_toggle_joints.setCheckable(True)
        self.btn_toggle_joints.setChecked(False)
        self.btn_toggle_joints.setFlat(True)
        self.btn_toggle_joints.setStyleSheet("text-align: left; color: #aaaaaa; padding: 2px 0;")
        self.btn_toggle_joints.setToolTip("展开查看自动识别出的肩、肘、腕三节测距骨骼（工具仅只读测距，绝不改动骨骼）。")
        rig_layout.addWidget(self.btn_toggle_joints)

        self.joints_panel = QtWidgets.QWidget(self)
        joints_grid = QtWidgets.QGridLayout(self.joints_panel)
        joints_grid.setContentsMargins(0, 2, 0, 0)
        joints_grid.setSpacing(4)
        self.le_shoulder, self.btn_pick_shoulder = self._add_node_row(
            joints_grid, 0, "肩关节 (只读):", "仅用于只读测量上臂长度与肩部实时位置，绝不写入任何关键帧。"
        )
        self.le_elbow, self.btn_pick_elbow = self._add_node_row(
            joints_grid, 1, "肘关节 (只读):", "仅用于只读测量手肘实时弯曲角度，绝不写入任何关键帧。"
        )
        self.le_wrist, self.btn_pick_wrist = self._add_node_row(
            joints_grid, 2, "腕关节 (只读):", "仅用于只读测量前臂长度，绝不写入任何关键帧。"
        )
        self.joints_panel.setVisible(False)
        rig_layout.addWidget(self.joints_panel)

        root_layout.addWidget(rig_group)

        # 2. Range, Sparse Keying & AnimLayer
        range_group = QtWidgets.QGroupBox("2. 帧范围与仅 K 稀疏关键帧", self)
        range_grid = QtWidgets.QGridLayout(range_group)
        range_grid.setSpacing(6)

        self.sp_start = QtWidgets.QSpinBox(self)
        self.sp_start.setRange(-100000, 100000)
        self.sp_start.setToolTip("平滑处理的起始帧。")

        self.sp_end = QtWidgets.QSpinBox(self)
        self.sp_end.setRange(-100000, 100000)
        self.sp_end.setToolTip("平滑处理的结束帧。")

        self.btn_sync_range = QtWidgets.QPushButton("读取时间轴", self)
        self.btn_sync_range.setToolTip("读取 Maya 当前播放范围（Playback Range）起止帧。")

        range_grid.addWidget(QtWidgets.QLabel("起止帧:", self), 0, 0)
        range_grid.addWidget(self.sp_start, 0, 1)
        range_grid.addWidget(QtWidgets.QLabel("至", self), 0, 2)
        range_grid.addWidget(self.sp_end, 0, 3)
        range_grid.addWidget(self.btn_sync_range, 0, 4)

        self.sp_fade_in = QtWidgets.QSpinBox(self)
        self.sp_fade_in.setRange(0, 500)
        self.sp_fade_in.setValue(0)
        self.sp_fade_in.setToolTip("开头渐入过渡帧数（只修中间一段动画时建议填 2~5 帧防跳变；整段填 0）。")

        self.sp_fade_out = QtWidgets.QSpinBox(self)
        self.sp_fade_out.setRange(0, 500)
        self.sp_fade_out.setValue(0)
        self.sp_fade_out.setToolTip("结尾渐出过渡帧数（只修中间一段动画时建议填 2~5 帧防跳变；整段填 0）。")

        range_grid.addWidget(QtWidgets.QLabel("首尾淡入/出:", self), 1, 0)
        range_grid.addWidget(self.sp_fade_in, 1, 1)
        range_grid.addWidget(QtWidgets.QLabel("/", self), 1, 2)
        range_grid.addWidget(self.sp_fade_out, 1, 3)
        range_grid.addWidget(QtWidgets.QLabel("帧", self), 1, 4)

        self.cb_key_mode = QtWidgets.QComboBox(self)
        self.cb_key_mode.addItem("智能稀疏关键帧 (推荐 · 非满帧)", "sparse_adaptive")
        self.cb_key_mode.addItem("仅现有关键帧 (1帧不多加)", "existing_keys_only")
        self.cb_key_mode.addItem("逐帧烘焙 (满帧)", "every_frame")
        self.cb_key_mode.setToolTip(
            "选择写入 Additive 动画层的 K 帧方式：\n"
            "- 智能稀疏关键帧：只在过渡弧线关键位置 K 极少数帧并拟合平滑贝塞尔切线；\n"
            "- 仅现有关键帧：严格只在原 stretch_up/low 已 K 过的帧号上写增量，1 帧不多加；\n"
            "- 逐帧烘焙：每帧都写。"
        )

        self.chk_prefer_existing = QtWidgets.QCheckBox("对齐原关键帧", self)
        self.chk_prefer_existing.setChecked(True)
        self.chk_prefer_existing.setToolTip("智能稀疏模式下，优先将新增关键帧对齐到你原本已经 K 过的帧号。")

        self.cb_sparse_precision = QtWidgets.QComboBox(self)
        self.cb_sparse_precision.addItem("紧致（更贴合曲线）", 0.05)
        self.cb_sparse_precision.addItem("标准（推荐 · 帧少且顺滑）", 0.12)
        self.cb_sparse_precision.addItem("极简（最少关键帧）", 0.25)
        self.cb_sparse_precision.setCurrentIndex(1)
        self.cb_sparse_precision.setToolTip("智能稀疏模式的精简程度：越极简则 Graph Editor 关键帧越少。")

        range_grid.addWidget(QtWidgets.QLabel("K 帧方式:", self), 2, 0)
        range_grid.addWidget(self.cb_key_mode, 2, 1, 1, 3)
        range_grid.addWidget(self.chk_prefer_existing, 2, 4)

        range_grid.addWidget(QtWidgets.QLabel("稀疏精简:", self), 3, 0)
        range_grid.addWidget(self.cb_sparse_precision, 3, 1, 1, 4)

        self.le_layer_name = QtWidgets.QLineEdit(maya_ops.DEFAULT_LAYER_NAME, self)
        self.le_layer_name.setToolTip("结果写入的独立 Additive AnimLayer 名称；重复点击应用会自动覆盖，不叠加雪球。")
        self.lbl_layer_status = QtWidgets.QLabel("状态: 未创建", self)
        self.lbl_layer_status.setToolTip("显示目标动画层当前状态。")

        range_grid.addWidget(QtWidgets.QLabel("目标动画层:", self), 4, 0)
        range_grid.addWidget(self.le_layer_name, 4, 1, 1, 3)
        range_grid.addWidget(self.lbl_layer_status, 4, 4)

        root_layout.addWidget(range_group)

        # 3. Three Intuitive Plain-Language Sliders
        param_group = QtWidgets.QGroupBox("3. 过渡手感调节（大白话 3 滑杆）", self)
        param_vbox = QtWidgets.QVBoxLayout(param_group)
        param_vbox.setSpacing(6)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(6)
        self.btn_preset_light = QtWidgets.QPushButton("轻柔防弹 (上限 2.5%)", self)
        self.btn_preset_light.setToolTip("适合追求极限自然的游戏动画：几乎看不出任何拉长，专门柔和化绷直瞬间。")
        self.btn_preset_std = QtWidgets.QPushButton("标准顺滑 (上限 3.5%)", self)
        self.btn_preset_std.setToolTip("默认推荐：兼顾消除绷直咔哒弹跳和抹平反复一伸一缩抽搐。")
        self.btn_preset_strong = QtWidgets.QPushButton("强力缓震 (上限 5.0%)", self)
        self.btn_preset_strong.setToolTip("适合幅度很大的拖拽或重武器动作，提供更绵软的进出绷直阻尼。")
        for btn in (self.btn_preset_light, self.btn_preset_std, self.btn_preset_strong):
            preset_row.addWidget(btn)
        param_vbox.addLayout(preset_row)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(_qt_align_right_vcenter())
        form.setSpacing(6)

        self.sl_cushion = FloatSliderRow(
            0.0, 100.0, 55.0, decimals=0, step=5.0, suffix="%",
            tooltip="缓冲柔和度：数值越大，手臂靠近绷直时的阻尼越柔和，彻底消除“啪哒”一下锁死的硬弹跳感。",
            parent=self,
        )
        self.sl_smooth = FloatSliderRow(
            0.0, 100.0, 50.0, decimals=0, step=5.0, suffix="%",
            tooltip="防抽搐平滑：专门抚平手肘反复“一伸一缩 / 一弹一弹”的碎抖动；0% 则仅做进出绷直缓冲。",
            parent=self,
        )
        self.sl_max_stretch = FloatSliderRow(
            0.5, 15.0, 3.5, decimals=1, step=0.5, suffix="%",
            tooltip="最大微拉上限：限制上下臂 Stretch Up / Low 最多只允许微调百分之几（默认 3.5% 肉眼几乎无感，绝不拉成橡皮筋）。",
            parent=self,
        )
        self.sl_weight = FloatSliderRow(
            0.0, 100.0, 100.0, decimals=0, step=5.0, suffix="%",
            tooltip="动画层整体混合强度；生成结果层后直接拖动此滑杆即可在视口实时预览强弱。",
            parent=self,
        )

        form.addRow("缓冲柔和度:", self.sl_cushion)
        form.addRow("防抽搐平滑:", self.sl_smooth)
        form.addRow("最大微拉上限:", self.sl_max_stretch)
        form.addRow("动画层总权重:", self.sl_weight)

        param_vbox.addLayout(form)
        root_layout.addWidget(param_group)

        # 4. Plain-language diagnostic report
        report_group = QtWidgets.QGroupBox("4. 体检与处理效果报告", self)
        report_layout = QtWidgets.QVBoxLayout(report_group)
        self.txt_report = QtWidgets.QPlainTextEdit(self)
        self.txt_report.setObjectName("reportBox")
        self.txt_report.setReadOnly(True)
        self.txt_report.setMinimumHeight(135)
        self.txt_report.setMaximumHeight(175)
        self.txt_report.setToolTip("以直白中文展示接近绷直的帧段、弹跳改善比例、微拉幅度以及写入的稀疏关键帧数量。")
        self.txt_report.setPlainText(
            "使用步骤：\n"
            "1. 在 Maya 视口选中 IK 手腕控制器（如 rt_hand_ik_ctrl），点上方绿色「一键自动识别」；\n"
            "2. 点「体检分析」查看哪几帧在绷直弹跳，再点蓝色「应用平滑」写入独立稀疏动画层。\n"
            "提示：不修改 IK 位移/旋转/缩放，不修改骨骼，随时可一键静音对比或 Ctrl+Z 撤回。"
        )
        report_layout.addWidget(self.txt_report)
        root_layout.addWidget(report_group)

        # 5. Actions
        primary_row = QtWidgets.QHBoxLayout()
        primary_row.setSpacing(8)
        self.btn_analyze = QtWidgets.QPushButton("体检分析 (只读)", self)
        self.btn_analyze.setMinimumHeight(34)
        self.btn_analyze.setToolTip("只读分析哪些帧存在绷直弹跳并预估改善效果，不修改场景，不污染撤销栈。")

        self.btn_apply = QtWidgets.QPushButton("应用平滑 (仅改 Stretch Up / Low)", self)
        self.btn_apply.setObjectName("applyBtn")
        self.btn_apply.setMinimumHeight(34)
        self.btn_apply.setToolTip(
            "仅在独立 Additive 动画层中写入 Stretch Up / Stretch Low 的稀疏关键帧。\n"
            "绝不修改 IK 位移/旋转/缩放与骨骼；支持重复改参覆盖和单步 Ctrl+Z 撤回。"
        )
        primary_row.addWidget(self.btn_analyze, 1)
        primary_row.addWidget(self.btn_apply, 2)
        root_layout.addLayout(primary_row)

        layer_row = QtWidgets.QHBoxLayout()
        layer_row.setSpacing(6)
        self.btn_toggle_mute = QtWidgets.QPushButton("静音/启用层对比", self)
        self.btn_toggle_mute.setToolTip("一键开关平滑动画层，在视口直观对比处理前后的顺滑度。")

        self.btn_bake = QtWidgets.QPushButton("烘焙合并到 Base", self)
        self.btn_bake.setToolTip("满意后把 Stretch Up / Low 的修正层合并进 BaseAnimation 并删除临时层（支持单步 Ctrl+Z）。")

        self.btn_delete_layer = QtWidgets.QPushButton("删除平滑层", self)
        self.btn_delete_layer.setToolTip("删除结果动画层，瞬间恢复原状。")

        layer_row.addWidget(self.btn_toggle_mute)
        layer_row.addWidget(self.btn_bake)
        layer_row.addWidget(self.btn_delete_layer)
        root_layout.addLayout(layer_row)

        util_row = QtWidgets.QHBoxLayout()
        self.btn_test_scene = QtWidgets.QPushButton("生成测试场景 (含 Stretch Up/Low 的拖拽演示动画)", self)
        self.btn_test_scene.setToolTip("清空当前场景并生成带 stretch_up / stretch_low 驱动的拖拽测试动画，自动填好全部选项。")
        util_row.addWidget(self.btn_test_scene)
        root_layout.addLayout(util_row)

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
        pick_btn.setFixedWidth(54)
        pick_btn.setToolTip(f"填入当前 Maya 选中的节点。{tooltip}")

        grid.addWidget(lbl, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(pick_btn, row, 2)
        return edit, pick_btn

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.btn_auto_pick.clicked.connect(self._on_auto_pick)
        self.btn_pick_ik_ctrl.clicked.connect(self._on_pick_ik_ctrl)
        self.btn_pick_shoulder.clicked.connect(lambda: self._pick_single(self.le_shoulder))
        self.btn_pick_elbow.clicked.connect(lambda: self._pick_single(self.le_elbow))
        self.btn_pick_wrist.clicked.connect(lambda: self._pick_single(self.le_wrist))
        self.btn_toggle_joints.toggled.connect(self._on_toggle_joints)

        self.btn_sync_range.clicked.connect(self._sync_playback_range)
        self.le_layer_name.textChanged.connect(self._refresh_layer_status)
        self.cb_key_mode.currentIndexChanged.connect(self._on_key_mode_changed)

        self.btn_preset_light.clicked.connect(lambda: self._apply_preset(40.0, 35.0, 2.5))
        self.btn_preset_std.clicked.connect(lambda: self._apply_preset(55.0, 50.0, 3.5))
        self.btn_preset_strong.clicked.connect(lambda: self._apply_preset(75.0, 70.0, 5.0))

        self.sl_weight.valueChanged.connect(self._on_weight_changed)
        self.sl_weight.sliderPressed.connect(self._on_weight_drag_start)
        self.sl_weight.sliderReleased.connect(self._on_weight_drag_end)

        self.btn_analyze.clicked.connect(self._on_analyze)
        self.btn_apply.clicked.connect(self._on_apply)
        self.btn_toggle_mute.clicked.connect(self._on_toggle_mute)
        self.btn_bake.clicked.connect(self._on_bake_merge)
        self.btn_delete_layer.clicked.connect(self._on_delete_layer)
        self.btn_test_scene.clicked.connect(self._on_create_test_scene)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _on_toggle_joints(self, checked: bool) -> None:
        self.joints_panel.setVisible(checked)
        arrow = "▾" if checked else "▸"
        self.btn_toggle_joints.setText(f"{arrow} 查看/微调只读测距骨骼（肩 / 肘 / 腕，自动识别已填好）")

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
            cmds.warning("[IK Elbow Smoother] 未识别到手臂 IK 链路，请先在视口选中 IK 手腕控制器。")
            return
        if detected.get("shoulder"):
            self.le_shoulder.setText(str(detected["shoulder"]))
        if detected.get("elbow"):
            self.le_elbow.setText(str(detected["elbow"]))
        if detected.get("wrist"):
            self.le_wrist.setText(str(detected["wrist"]))
        if detected.get("ik_ctrl"):
            ctrl = str(detected["ik_ctrl"])
            self.le_ik_ctrl.setText(ctrl)
            self._populate_stretch_attr_combos(
                ctrl,
                preferred_up=str(detected.get("stretch_up_attr") or ""),
                preferred_low=str(detected.get("stretch_low_attr") or ""),
            )

        up_name = self.cb_stretch_up.currentText().strip()
        low_name = self.cb_stretch_low.currentText().strip()
        lines = [
            "=== 一键自动识别完成 ===",
            f"IK 控制器 : {self.le_ik_ctrl.text() or '(未识别)'}",
            f"拉伸属性  : {up_name or '(请手动选择)'} / {low_name or '(请手动选择)'}",
            f"只读骨骼  : {self.le_shoulder.text()} -> {self.le_elbow.text()} -> {self.le_wrist.text()}",
            "安全状态  : 仅微调以上两条拉伸属性，IK 位移/旋转/缩放与骨骼 0 改动。",
        ]
        if not up_name or not low_name:
            lines.append("提示      : 当前控制器未发现默认命名的上/下臂拉伸属性，请在上方下拉框中指定。")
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

    def _apply_preset(self, cushion: float, smooth: float, max_stretch: float) -> None:
        self.sl_cushion.setValue(cushion)
        self.sl_smooth.setValue(smooth)
        self.sl_max_stretch.setValue(max_stretch)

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
            self.lbl_layer_status.setText("状态: 未创建")
            self.btn_toggle_mute.setEnabled(False)
            self.btn_bake.setEnabled(False)
            self.btn_delete_layer.setEnabled(False)
            self.btn_toggle_mute.setText("静音/启用层对比")
            return

        muted = maya_ops.is_layer_muted(layer_name)
        self.lbl_layer_status.setText("状态: 已静音" if muted else "状态: 生效中")
        self.btn_toggle_mute.setEnabled(True)
        self.btn_bake.setEnabled(True)
        self.btn_delete_layer.setEnabled(True)
        self.btn_toggle_mute.setText("恢复启用平滑层" if muted else "静音平滑层对比")

    def _collect_target(self) -> maya_ops.StretchRigTarget:
        return maya_ops.StretchRigTarget(
            shoulder=self.le_shoulder.text().strip(),
            elbow=self.le_elbow.text().strip(),
            wrist=self.le_wrist.text().strip(),
            ik_ctrl=self.le_ik_ctrl.text().strip(),
            stretch_up_attr=self.cb_stretch_up.currentText().strip(),
            stretch_low_attr=self.cb_stretch_low.currentText().strip(),
        )

    def _collect_params(self) -> math_utils.StretchSmoothParams:
        tol_pct = float(self.cb_sparse_precision.currentData() or 0.12)
        return math_utils.StretchSmoothParams(
            cushion_strength=self.sl_cushion.value(),
            smooth_strength=self.sl_smooth.value(),
            max_stretch_pct=self.sl_max_stretch.value(),
            fade_in_frames=self.sp_fade_in.value(),
            fade_out_frames=self.sp_fade_out.value(),
            layer_weight=self.sl_weight.value() / 100.0,
            key_mode=str(self.cb_key_mode.currentData() or "sparse_adaptive"),
            sparse_tol_pct=tol_pct,
            prefer_existing_keys=bool(self.chk_prefer_existing.isChecked()),
        )

    def _format_plain_report(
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

        if res.before_max_pop_deg >= 25.0:
            severity = "较明显弹跳"
        elif res.before_max_pop_deg >= 10.0:
            severity = "轻中度弹跳"
        else:
            severity = "整体较平稳"

        lines = [
            f"=== {title} ===",
            f"调整范围 : 仅微调 {up_attr} / {low_attr}（IK 位移/旋转/缩放 0 改动，骨骼 0 改动）",
            f"接近绷直 : 原动画共 {res.before_straight_count} 帧（{range_str}），判定：{severity}",
            f"过渡效果 : 最直肘角 {res.before_max_angle_deg:.1f}° -> {res.after_max_angle_deg:.1f}°，弹跳尖峰降低 {pop_drop:+.1f}%",
            f"微拉幅度 : 上下臂等比例最大微拉 +{res.max_stretch_applied_pct:.2f}%（正常弯曲帧自动归 0）",
        ]
        if summary is not None and summary.total_frames > 0:
            pct = 100.0 * (1.0 - summary.written_key_count / float(summary.total_frames))
            lines.append(
                f"关键帧数 : 仅写入 {summary.written_key_count} / {summary.total_frames} 帧（精简 {pct:.1f}%，非满帧，可直接手调）"
            )
            if summary.used_fallback:
                lines.append("提示     : 该区间原拉伸属性关键帧不足 2 个，已自动切换为智能稀疏关键帧。")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _on_analyze(self) -> None:
        try:
            target = self._collect_target()
            params = self._collect_params()
            res, frames = maya_ops.analyze_stretch_smoothing(
                target=target,
                start_frame=self.sp_start.value(),
                end_frame=self.sp_end.value(),
                params=params,
                layer_name=self._get_layer_name(),
            )
            self.txt_report.setPlainText(
                self._format_plain_report(
                    "只读体检与预估效果",
                    res,
                    frames,
                    target.stretch_up_attr,
                    target.stretch_low_attr,
                )
            )
        except Exception as exc:
            self._handle_error("体检分析失败", exc)

    def _on_apply(self) -> None:
        try:
            target = self._collect_target()
            params = self._collect_params()
            layer_name = self._get_layer_name()
            summary = maya_ops.apply_stretch_smoothing(
                target=target,
                start_frame=self.sp_start.value(),
                end_frame=self.sp_end.value(),
                params=params,
                layer_name=layer_name,
            )
            self.le_layer_name.setText(summary.layer_name)
            self._refresh_layer_status()
            frames = list(range(summary.frame_start, summary.frame_end + 1))
            self.txt_report.setPlainText(
                self._format_plain_report(
                    f"已应用至 {summary.layer_name} ({summary.frame_start}-{summary.frame_end})",
                    summary.solve_result,
                    frames,
                    summary.stretch_up_attr,
                    summary.stretch_low_attr,
                    summary=summary,
                )
            )
        except Exception as exc:
            self._handle_error("应用平滑失败", exc)

    def _on_toggle_mute(self) -> None:
        try:
            layer_name = self._get_layer_name()
            muted = maya_ops.toggle_layer_mute(layer_name)
            self._refresh_layer_status()
            state_str = "已静音（显示原始动画）" if muted else "已启用（显示平滑过渡）"
            self.txt_report.appendPlainText(f"\n[对比切换] {layer_name} -> {state_str}")
        except Exception as exc:
            self._handle_error("切换静音失败", exc)

    def _on_bake_merge(self) -> None:
        try:
            layer_name = self._get_layer_name()
            yes_btn, no_btn = _qt_msg_buttons()
            reply = QtWidgets.QMessageBox.question(
                self,
                "确认烘焙合并",
                f"将动画层 '{layer_name}' 合并进 BaseAnimation 并删除该层？\n"
                f"帧范围：{self.sp_start.value()} - {self.sp_end.value()}（支持单步 Ctrl+Z 撤回）",
                yes_btn | no_btn,
                no_btn,
            )
            if reply != yes_btn:
                return
            baked = maya_ops.bake_and_merge_layer(
                layer_name=layer_name,
                start_frame=self.sp_start.value(),
                end_frame=self.sp_end.value(),
            )
            self._refresh_layer_status()
            self.txt_report.appendPlainText(f"\n[烘焙合并完成] 已合并 {len(baked)} 条属性曲线并清理层 '{layer_name}'。")
        except Exception as exc:
            self._handle_error("烘焙合并失败", exc)

    def _on_delete_layer(self) -> None:
        try:
            layer_name = self._get_layer_name()
            removed = maya_ops.delete_layer(layer_name)
            self._refresh_layer_status()
            if removed:
                self.txt_report.appendPlainText(f"\n[已删除动画层] '{layer_name}' 已移除，原始动画已恢复。")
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
            self._populate_stretch_attr_combos(
                str(info["ik_ctrl"]),
                preferred_up=str(info["stretch_up_attr"]),
                preferred_low=str(info["stretch_low_attr"]),
            )
            self.sp_start.setValue(int(info["start_frame"]))
            self.sp_end.setValue(int(info["end_frame"]))
            self._refresh_layer_status()

            res, frames = maya_ops.analyze_stretch_smoothing(
                target=self._collect_target(),
                start_frame=int(info["start_frame"]),
                end_frame=int(info["end_frame"]),
                params=self._collect_params(),
                layer_name=self._get_layer_name(),
            )
            self.txt_report.setPlainText(
                "已生成带 stretch_up / stretch_low 的测试场景并自动填入！先播放看原版弹跳，再点「应用平滑」。\n\n"
                + self._format_plain_report(
                    "测试场景体检",
                    res,
                    frames,
                    str(info["stretch_up_attr"]),
                    str(info["stretch_low_attr"]),
                )
            )
        except Exception as exc:
            self._handle_error("生成测试场景失败", exc)

    def _handle_error(self, title: str, exc: Exception) -> None:
        if not isinstance(exc, ValueError):
            traceback.print_exc()
        cmds.warning(f"[IK Elbow Smoother] {title}: {exc}")
        QtWidgets.QMessageBox.warning(self, title, str(exc))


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
