# -*- coding: utf-8 -*-
"""Native Maya-palette mini elbow/knee angle waveform widget for IK Elbow Smoother.

- Pure PySide6 / PySide2 widget (inherits Maya native palette colors).
- Zero disk I/O or os.stat inside paintEvent.
- Every QPainter is guarded by try/finally painter.end().
- Clicking or dragging horizontally emits `frame_clicked(int)` to jump Maya time.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Set

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets


def _qt_pen_style_dash():
    ps = getattr(QtCore.Qt, "PenStyle", QtCore.Qt)
    return ps.DashLine


def _qt_pen_style_dot():
    ps = getattr(QtCore.Qt, "PenStyle", QtCore.Qt)
    return ps.DotLine


def _qt_align_center():
    al = getattr(QtCore.Qt, "AlignmentFlag", QtCore.Qt)
    return al.AlignCenter


def _qt_left_button():
    mb = getattr(QtCore.Qt, "MouseButton", QtCore.Qt)
    return mb.LeftButton


def _qt_antialiasing():
    rh = getattr(QtGui.QPainter, "RenderHint", QtGui.QPainter)
    return rh.Antialiasing


class ElbowWaveformWidget(QtWidgets.QWidget):
    """Compact 80px-tall waveform comparing original vs smoothed elbow/knee angles."""

    frame_clicked = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(80)
        self.setMaximumHeight(92)
        self.setMouseTracking(False)
        self.setCursor(QtCore.Qt.PointingHandCursor if hasattr(QtCore.Qt, "PointingHandCursor") else QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            "肘/膝角波形预览（点击或拖动直接跳转 Maya 当前帧）：\n"
            "- 灰线：原始角度；高亮线：平滑后角度；\n"
            "- 虚线：175° 绷直警戒线；底部小点：问题/翻转帧。"
        )
        self._frames: List[int] = []
        self._before: List[float] = []
        self._after: List[float] = []
        self._problem_set: Set[int] = set()
        self._flip_set: Set[int] = set()
        self._current_frame: Optional[int] = None
        self._dragging: bool = False

    def set_data(
        self,
        frames: Sequence[int],
        before_angles_deg: Sequence[float],
        after_angles_deg: Sequence[float],
        problem_frames: Sequence[int] = (),
        flip_frames: Sequence[int] = (),
        current_frame: Optional[int] = None,
    ) -> None:
        n = min(len(frames), len(before_angles_deg), len(after_angles_deg))
        self._frames = [int(frames[i]) for i in range(n)]
        self._before = [float(before_angles_deg[i]) for i in range(n)]
        self._after = [float(after_angles_deg[i]) for i in range(n)]
        self._problem_set = {int(f) for f in problem_frames}
        self._flip_set = {int(f) for f in flip_frames}
        self._current_frame = int(round(current_frame)) if current_frame is not None else None
        self.update()

    def set_current_frame(self, frame: int) -> None:
        self._current_frame = int(round(frame))
        self.update()

    def clear_data(self) -> None:
        self._frames = []
        self._before = []
        self._after = []
        self._problem_set = set()
        self._flip_set = set()
        self._current_frame = None
        self.update()

    def _plot_rect(self) -> QtCore.QRectF:
        return QtCore.QRectF(28.0, 8.0, max(10.0, self.width() - 36.0), max(10.0, self.height() - 18.0))

    def _frame_from_x(self, x: float) -> Optional[int]:
        if not self._frames:
            return None
        if len(self._frames) == 1:
            return self._frames[0]
        rect = self._plot_rect()
        ratio = max(0.0, min(1.0, (x - rect.left()) / max(1.0, rect.width())))
        f0, f1 = self._frames[0], self._frames[-1]
        return int(round(f0 + ratio * (f1 - f0)))

    def mousePressEvent(self, event) -> None:
        if event.button() == _qt_left_button() and self._frames:
            pos = event.position() if hasattr(event, "position") else event.pos()
            f = self._frame_from_x(float(pos.x()))
            if f is not None:
                self._dragging = True
                self._current_frame = f
                self.update()
                self.frame_clicked.emit(f)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self._frames:
            pos = event.position() if hasattr(event, "position") else event.pos()
            f = self._frame_from_x(float(pos.x()))
            if f is not None and f != self._current_frame:
                self._current_frame = f
                self.update()
                self.frame_clicked.emit(f)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(_qt_antialiasing(), True)
            pal = self.palette()
            bg_col = pal.color(QtGui.QPalette.Base if hasattr(QtGui.QPalette, "Base") else QtGui.QPalette.ColorRole.Base)
            txt_col = pal.color(QtGui.QPalette.Text if hasattr(QtGui.QPalette, "Text") else QtGui.QPalette.ColorRole.Text)
            mid_col = pal.color(QtGui.QPalette.Mid if hasattr(QtGui.QPalette, "Mid") else QtGui.QPalette.ColorRole.Mid)
            hl_col = pal.color(QtGui.QPalette.Highlight if hasattr(QtGui.QPalette, "Highlight") else QtGui.QPalette.ColorRole.Highlight)

            w = float(self.width())
            h = float(self.height())
            painter.fillRect(QtCore.QRectF(0.0, 0.0, w, h), bg_col)
            painter.setPen(QtGui.QPen(mid_col, 1.0))
            painter.drawRect(QtCore.QRectF(0.5, 0.5, max(0.0, w - 1.0), max(0.0, h - 1.0)))

            if not self._frames:
                dim_txt = QtGui.QColor(txt_col)
                dim_txt.setAlpha(135)
                painter.setPen(dim_txt)
                painter.drawText(QtCore.QRectF(0.0, 0.0, w, h), _qt_align_center(), "点击「分析」或「应用」显示肘/膝角波形")
                return

            rect = self._plot_rect()
            all_vals = self._before + self._after + [175.0]
            y_min = max(0.0, min(140.0, min(all_vals) - 4.0))
            y_max = 182.0
            y_span = max(10.0, y_max - y_min)
            f0 = float(self._frames[0])
            f_span = max(1.0, float(self._frames[-1] - self._frames[0]))

            def _to_pt(frame_val: float, deg: float) -> QtCore.QPointF:
                px = rect.left() + ((frame_val - f0) / f_span) * rect.width()
                py = rect.bottom() - ((deg - y_min) / y_span) * rect.height()
                return QtCore.QPointF(px, max(rect.top(), min(rect.bottom(), py)))

            # Subtle reference lines + Y labels
            small_font = painter.font()
            small_font.setPointSize(7)
            painter.setFont(small_font)
            grid_col = QtGui.QColor(mid_col)
            grid_col.setAlpha(95)
            lbl_col = QtGui.QColor(txt_col)
            lbl_col.setAlpha(155)
            for deg_ref in (120, 150, 180):
                if deg_ref < y_min or deg_ref > y_max:
                    continue
                yy = _to_pt(f0, float(deg_ref)).y()
                painter.setPen(QtGui.QPen(grid_col, 0.8, _qt_pen_style_dot()))
                painter.drawLine(QtCore.QPointF(rect.left(), yy), QtCore.QPointF(rect.right(), yy))
                painter.setPen(lbl_col)
                painter.drawText(QtCore.QRectF(2.0, yy - 6.0, 24.0, 12.0), _qt_align_center(), str(deg_ref))

            # 175 deg dashed warning threshold
            y175 = _to_pt(f0, 175.0).y()
            warn_col = QtGui.QColor(215, 110, 95, 200)
            painter.setPen(QtGui.QPen(warn_col, 1.0, _qt_pen_style_dash()))
            painter.drawLine(QtCore.QPointF(rect.left(), y175), QtCore.QPointF(rect.right(), y175))

            # Original curve (neutral gray)
            raw_col = QtGui.QColor(txt_col)
            raw_col.setAlpha(115)
            if len(self._frames) >= 2:
                poly_before = QtGui.QPolygonF([_to_pt(float(f), v) for f, v in zip(self._frames, self._before)])
                painter.setPen(QtGui.QPen(raw_col, 1.25))
                painter.drawPolyline(poly_before)

                # Smoothed curve (Maya highlight accent)
                accent_col = QtGui.QColor(hl_col)
                if accent_col.lightness() < 110 and bg_col.lightness() < 100:
                    accent_col = accent_col.lighter(155)
                poly_after = QtGui.QPolygonF([_to_pt(float(f), v) for f, v in zip(self._frames, self._after)])
                painter.setPen(QtGui.QPen(accent_col, 1.8))
                painter.drawPolyline(poly_after)

            # Problem / flip markers along bottom edge
            for pf in self._problem_set:
                if self._frames[0] <= pf <= self._frames[-1]:
                    px = _to_pt(float(pf), y_min).x()
                    mc = QtGui.QColor(225, 165, 65, 220) if pf in self._flip_set else QtGui.QColor(215, 110, 95, 180)
                    painter.setPen(QtGui.QPen(mc, 2.0))
                    painter.drawLine(QtCore.QPointF(px, rect.bottom() + 1.0), QtCore.QPointF(px, rect.bottom() + 6.0))

            # Current Maya frame cursor
            if self._current_frame is not None and self._frames[0] <= self._current_frame <= self._frames[-1]:
                cx = _to_pt(float(self._current_frame), y_min).x()
                cur_col = QtGui.QColor(txt_col)
                cur_col.setAlpha(200)
                painter.setPen(QtGui.QPen(cur_col, 1.0))
                painter.drawLine(QtCore.QPointF(cx, rect.top()), QtCore.QPointF(cx, rect.bottom()))

            # Compact start/end frame labels
            painter.setPen(lbl_col)
            painter.drawText(QtCore.QRectF(rect.left(), rect.bottom() + 1.0, 36.0, 10.0), str(self._frames[0]))
            end_str = str(self._frames[-1])
            painter.drawText(QtCore.QRectF(rect.right() - 36.0, rect.bottom() + 1.0, 36.0, 10.0), end_str)
        finally:
            painter.end()
