# -*- coding: utf-8 -*-
"""Automated regression & smoke test suite for IK Elbow Smoother v1.4.0.

Usage (headless):
    set MAYA_SKIP_USERSETUP_PY=1
    set QT_QPA_PLATFORM=offscreen
    mayapy -m ik_elbow_smoother.smoke_test_maya
    # or:
    mayapy path/to/ik_elbow_smoother/smoke_test_maya.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_PARENT = os.path.dirname(_THIS_DIR)
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)


def _create_joint_arm(prefix: str, mirror_scale_z: float = 1.0):
    """Build a test IK arm with optional negative-scale mirror parent, locked clav.rx, & pairBlend."""
    import maya.cmds as cmds

    cmds.file(new=True, force=True)
    body = cmds.createNode("transform", name=f"{prefix}_body_ctrl")
    cmds.setAttr(f"{body}.t", 0, 130, 0)

    clav_ctrl = cmds.circle(name=f"{prefix}_clavicle_ctrl", nr=(1, 0, 0), r=4, ch=False)[0]
    cmds.parent(clav_ctrl, body)
    cmds.setAttr(f"{clav_ctrl}.t", 5, 5, 0)
    cmds.setAttr(f"{clav_ctrl}.rx", lock=True, keyable=False)

    cmds.select(body)
    clav_j = cmds.joint(name=f"{prefix}_clav_jnt", p=(5, 135, 0))
    sh = cmds.joint(name=f"{prefix}_shoulder", p=(18, 135, 0))
    el = cmds.joint(name=f"{prefix}_elbow", p=(23, 108, -2))
    wr = cmds.joint(name=f"{prefix}_wrist", p=(25, 82, 0))
    cmds.joint(clav_j, e=True, oj="xyz", sao="yup", ch=True, zso=True)
    cmds.joint(wr, e=True, oj="none", zso=True)
    # Damped 0.5x clavicle drive (tests two-stage live shoulder re-sample!)
    cmds.orientConstraint(body, clav_ctrl, clav_j, mo=True, weight=1.0)

    ikh, _ = cmds.ikHandle(name=f"{prefix}_ikHandle", sj=sh, ee=wr, solver="ikRPsolver")
    neg_grp = cmds.createNode("transform", name=f"{prefix}_hand_ik_neg")
    cmds.setAttr(f"{neg_grp}.sz", mirror_scale_z)
    ik_ctrl = cmds.circle(name=f"{prefix}_hand_ik_ctrl", nr=(0, 1, 0), r=4, ch=False)[0]
    cmds.parent(ik_ctrl, neg_grp)
    cmds.xform(ik_ctrl, ws=True, t=(25, 82, 0))
    cmds.parent(ikh, ik_ctrl)

    # pairBlend weapon constraint (blendParent1)
    prop_loc = cmds.spaceLocator(name=f"{prefix}_weapon_loc")[0]
    cmds.xform(prop_loc, ws=True, t=(25, 82, 0))
    cmds.parentConstraint(prop_loc, ik_ctrl, mo=True)
    cmds.setKeyframe(ik_ctrl, at="tx", t=1, v=cmds.getAttr(f"{ik_ctrl}.tx"))
    cmds.setKeyframe(prop_loc, at="ty", t=1, v=82.0)
    if not cmds.attributeQuery("blendParent1", node=ik_ctrl, exists=True):
        cmds.addAttr(ik_ctrl, ln="blendParent1", at="double", dv=0.5, min=0.0, max=1.0, k=True)
    pbs = cmds.listConnections(f"{ik_ctrl}.tx", s=True, d=False, type="pairBlend") or []
    if pbs:
        cmds.connectAttr(f"{ik_ctrl}.blendParent1", f"{pbs[0]}.weight", force=True)

    for f in range(1, 31):
        cmds.setKeyframe(body, at="ty", t=f, v=132.0 + 6.5 * math.sin((f - 1) * 0.28))

    return {
        "body": body,
        "clav_ctrl": clav_ctrl,
        "shoulder": sh,
        "elbow": el,
        "wrist": wr,
        "ik_ctrl": ik_ctrl,
        "prop_loc": prop_loc,
    }


def run_all() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MAYA_SKIP_USERSETUP_PY", "1")
    try:
        from PySide6 import QtWidgets as _QtW
    except ImportError:
        from PySide2 import QtWidgets as _QtW
    _app = _QtW.QApplication.instance() or _QtW.QApplication([])

    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as cmds

    import ik_elbow_smoother
    from ik_elbow_smoother import math_utils, maya_ops, test_scene, ui

    ver = cmds.about(version=True)

    # Snapshot existing optionVars so user prefs stay spotless after test run
    opt_keys = (
        "solve_mode", "key_mode", "sparse_precision_idx", "prefer_existing",
        "lock_bounds", "loop_mode", "sparse_bake", "fade_in", "fade_out",
        "edge_preserve", "stretch_up_ratio",
    )
    saved_opts = {}
    for k in opt_keys:
        full = f"ikElbowSmoother_{k}"
        if cmds.optionVar(exists=full):
            saved_opts[full] = cmds.optionVar(q=full)

    try:
        # 1. Multi-segment non-destructive apply
        info = test_scene.create_drag_test_scene(new_scene=True, start_frame=1, end_frame=60)
        ik_c = info["ik_ctrl"]
        st_tgt = maya_ops.StretchRigTarget(info["shoulder"], info["elbow"], info["wrist"], ik_c, "stretch_up", "stretch_low")
        p_seg = math_utils.StretchSmoothParams(max_stretch_pct=5.0, fade_in_frames=2, fade_out_frames=2, lock_boundary_frames=True)
        maya_ops.apply_stretch_smoothing(st_tgt, 1, 20, p_seg)
        with maya_ops.suspend_undo():
            seg1_pre = [
                (cmds.currentTime(f, edit=True) or True) and (cmds.getAttr(f"{ik_c}.stretch_up"), cmds.getAttr(f"{ik_c}.stretch_low"))
                for f in range(1, 21)
            ]
        maya_ops.apply_stretch_smoothing(st_tgt, 38, 58, p_seg)
        with maya_ops.suspend_undo():
            seg1_post = [
                (cmds.currentTime(f, edit=True) or True) and (cmds.getAttr(f"{ik_c}.stretch_up"), cmds.getAttr(f"{ik_c}.stretch_low"))
                for f in range(1, 21)
            ]
            gap_max = max(
                (cmds.currentTime(f, edit=True) or True) and max(abs(cmds.getAttr(f"{ik_c}.stretch_up")), abs(cmds.getAttr(f"{ik_c}.stretch_low")))
                for f in range(21, 38)
            )
        seg1_err = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(seg1_pre, seg1_post))
        assert seg1_err < 1e-10 and gap_max < 1e-6, f"Multi-segment error: seg1={seg1_err}, gap={gap_max}"
        print(f"[PASS] Maya {ver} S1 Multi-segment preserve (seg1_err={seg1_err:.2e}, gap={gap_max:.2e})")

        # 2. Single-channel + dual-channel + narrow [0, 0.05] limit + dead attr error
        cmds.file(new=True, force=True)
        cmds.select(clear=True)
        sh2 = cmds.joint(name="u2", p=(0, 100, 0))
        el2 = cmds.joint(name="l2", p=(30, 99, -2))
        wr2 = cmds.joint(name="w2", p=(60, 100, 0))
        cmds.joint(sh2, e=True, oj="xyz", sao="yup", ch=True, zso=True)
        cmds.joint(wr2, e=True, oj="none", zso=True)
        ikh2, _ = cmds.ikHandle(name="ik2", sj=sh2, ee=wr2, solver="ikRPsolver")
        c2 = cmds.circle(name="h2_ctrl", nr=(0, 1, 0), r=4, ch=False)[0]
        cmds.xform(c2, ws=True, t=(60, 100, 0))
        cmds.parent(ikh2, c2)
        cmds.addAttr(c2, ln="armLength", at="double", dv=1.0, min=0.5, max=2.0, k=True)
        cmds.connectAttr(f"{c2}.armLength", f"{sh2}.scaleX", force=True)
        cmds.connectAttr(f"{c2}.armLength", f"{el2}.scaleX", force=True)
        g_single, _ = maya_ops.calibrate_stretch_attr_gains(
            maya_ops.StretchRigTarget(sh2, el2, wr2, c2, "armLength", ""), cal_frame=1
        )
        assert 58.0 < g_single < 62.0, f"Single gain wrong: {g_single}"

        # Narrow min=0 / max=0.05 limit test
        cmds.addAttr(c2, ln="tightStretch", at="double", dv=0.0, min=0.0, max=0.05, k=True)
        pma2 = cmds.createNode("plusMinusAverage")
        cmds.setAttr(f"{pma2}.input1D[0]", cmds.getAttr(f"{el2}.tx"))
        cmds.connectAttr(f"{c2}.tightStretch", f"{pma2}.input1D[1]", force=True)
        cmds.connectAttr(f"{pma2}.output1D", f"{el2}.tx", force=True)
        g_tight, _ = maya_ops.calibrate_stretch_attr_gains(
            maya_ops.StretchRigTarget(sh2, el2, wr2, c2, "tightStretch", ""), cal_frame=1
        )
        assert 0.9 < g_tight < 1.1, f"Tight limit gain wrong: {g_tight}"

        # Dead attr MUST raise ValueError with empty Undo queue
        cmds.addAttr(c2, ln="deadStretch", at="double", dv=0.0, k=True)
        cmds.flushUndo()
        raised = False
        try:
            maya_ops.calibrate_stretch_attr_gains(
                maya_ops.StretchRigTarget(sh2, el2, wr2, c2, "deadStretch", ""), cal_frame=1
            )
        except ValueError as exc:
            raised = "未引起骨长变化" in str(exc)
        assert raised and cmds.undoInfo(q=True, undoQueueEmpty=True)
        print(f"[PASS] Maya {ver} S2 Stretch calibration (single={g_single:.2f}, tight={g_tight:.2f}, dead raises)")

        # 3. Cross-FPS (24/30/60) & Units (cm/m, deg/rad)
        max_tx_err = 0.0
        for fps in ("film", "ntsc", "ntscf"):
            for lin in ("cm", "m"):
                for ang in ("deg", "rad"):
                    cmds.file(new=True, force=True)
                    cmds.currentUnit(time=fps, linear=lin, angle=ang)
                    cu = cmds.createNode("transform", name="cu")
                    frames = list(range(1, 51))
                    dtx = [0.0 if (f <= 5 or f >= 45) else 2.5 * (math.sin(math.pi * (f - 5) / 40.0) ** 2) for f in frames]
                    lyu = cmds.animLayer("UL", override=False)
                    maya_ops._write_fitted_delta_curves(lyu, cu, ("translateX",), frames, {"translateX": dtx}, key_mode="sparse_adaptive", tolerance=0.05)
                    for idx, f in enumerate(frames):
                        cmds.currentTime(f, edit=True)
                        max_tx_err = max(max_tx_err, abs(cmds.getAttr(f"{cu}.tx") - dtx[idx]))
                    assert max_tx_err <= 0.08
        cmds.currentUnit(time="film", linear="cm", angle="deg")
        print(f"[PASS] Maya {ver} S3 Cross-FPS 24/30/60 & units (max_tx_err={max_tx_err:.5f})")

        # 4. Negative-scale mirror + locked clav.rx + pairBlend + damped resample + Undo + clean .ma
        rig = _create_joint_arm("rt", mirror_scale_z=-1.0)
        nodes_m = maya_ops.ArmRigNodes(rig["shoulder"], rig["elbow"], rig["wrist"], rig["ik_ctrl"], rig["clav_ctrl"])
        cmds.flushUndo()
        res_m = maya_ops.apply_elbow_smoothing(
            nodes_m, 1, 30,
            math_utils.SmoothParams(clavicle_share=0.7, max_clavicle_angle_deg=14.0, lock_boundary_frames=True),
            resample_shoulder=True,
        )
        assert res_m.ik_key_count > 0
        # Verify locked boundary delta == 0.000000
        with maya_ops.suspend_undo():
            for bf in (1, 30):
                cmds.currentTime(bf, edit=True)
                for ax in ("rotateY", "rotateZ"):
                    crv_c = maya_ops._find_layer_anim_curves(maya_ops.DEFAULT_LAYER_NAME, rig["clav_ctrl"], (ax,)).get(ax)
                    if crv_c:
                        ev = cmds.keyframe(crv_c, q=True, eval=True, time=(bf, bf))[0]
                        assert abs(ev) <= 1e-6, f"Boundary drift at f{bf} {ax}={ev}"
        tmp_ma = os.path.join(tempfile.gettempdir(), "elbow_smooth_smoke.ma")
        cmds.file(rename=tmp_ma)
        cmds.file(save=True, type="mayaAscii", force=True)
        with open(tmp_ma, "r", encoding="utf-8", errors="ignore") as fh:
            ma_lines = fh.read().splitlines()
        os.remove(tmp_ma)
        bad_reqs = [ln for ln in ma_lines if ln.lstrip().startswith("requires ") and "ik_elbow" in ln.lower()]
        assert not bad_reqs, f"Custom plugin requires leaked into .ma: {bad_reqs}"
        cmds.undo()
        assert cmds.undoInfo(q=True, undoQueueEmpty=True), "Mirrored+pairBlend apply pushed >1 undo!"
        print(f"[PASS] Maya {ver} S4 Mirror(-1)+LockedClav+pairBlend+Clean.ma+SingleUndo")

        # 5. Seamless loop velocity + value continuity
        cmds.file(new=True, force=True)
        cmds.select(clear=True)
        sh_l = cmds.joint(name="ls", p=(0, 100, 0))
        el_l = cmds.joint(name="le", p=(30, 99, -3))
        wr_l = cmds.joint(name="lw", p=(60, 100, 0))
        cmds.joint(sh_l, e=True, oj="xyz", sao="yup", ch=True, zso=True)
        cmds.joint(wr_l, e=True, oj="none", zso=True)
        ikh_l, _ = cmds.ikHandle(name="li", sj=sh_l, ee=wr_l, solver="ikRPsolver")
        c_l = cmds.circle(name="lf_hand_ik_ctrl", nr=(0, 1, 0), r=4, ch=False)[0]
        cmds.xform(c_l, ws=True, t=(60, 100, 0))
        cmds.parent(ikh_l, c_l)
        for f in range(1, 26):
            cmds.setKeyframe(c_l, at="tx", t=f, v=57.0 + 3.0 * math.cos(2.0 * math.pi * (f - 1) / 24.0))
        maya_ops.apply_elbow_smoothing(
            maya_ops.ArmRigNodes(sh_l, el_l, wr_l, c_l, None), 1, 25,
            math_utils.SmoothParams(knee_ratio=0.90, cap_ratio=0.985, gaussian_sigma=2.5, write_clavicle=False, loop_mode=True),
        )
        with maya_ops.suspend_undo():
            cmds.currentTime(1, edit=True)
            v1 = cmds.getAttr(f"{c_l}.tx")
            cmds.currentTime(25, edit=True)
            v25 = cmds.getAttr(f"{c_l}.tx")
        crv_l = maya_ops._find_layer_anim_curves(maya_ops.DEFAULT_LAYER_NAME, c_l, ("translateX",))["translateX"]
        oa1 = cmds.keyTangent(crv_l, q=True, time=(1, 1), outAngle=True)[0]
        ia25 = cmds.keyTangent(crv_l, q=True, time=(25, 25), inAngle=True)[0]
        assert abs(v1 - v25) < 1e-4 and abs(oa1 - ia25) < 1e-4
        print(f"[PASS] Maya {ver} S5 Seamless loop (dv={abs(v1-v25):.2e}, dtan={abs(oa1-ia25):.2e})")

        # 6. UI, Waveform paint & click-jump, L/R layer naming, optionVar roundtrip, 100% ToolTips, reload
        win = ik_elbow_smoother.show_ui()
        try:
            assert ui.suggest_side_layer_name("Char:lf_hand_ik_ctrl") == "IK_Elbow_Smoother_L"
            assert ui.suggest_side_layer_name("Char:rt_foot_ik_ctrl") == "IK_Elbow_Smoother_R"
            assert ui.suggest_side_layer_name("spine_ik_ctrl") == maya_ops.DEFAULT_LAYER_NAME

            # Exercise waveform paint + jump
            win._update_waveform([1, 2, 3, 4, 5], [150.0, 176.0, 179.0, 172.0, 152.0], [150.0, 162.0, 164.0, 161.0, 152.0], [1, 2], [2])
            win.resize(470, 825)
            win.waveform.resize(420, 84)
            _pix = win.waveform.grab()
            assert _pix.width() > 0 and _pix.height() > 0
            assert win.btn_next_pop.isEnabled()
            win._step_problem_frame(1)

            # optionVar persistence roundtrip
            win.chk_loop_mode.setChecked(True)
            win.chk_sparse_bake.setChecked(False)
            win._save_prefs()
            ui.close_existing_ui()
            win = ik_elbow_smoother.show_ui()
            assert win.chk_loop_mode.isChecked() and not win.chk_sparse_bake.isChecked()

            # 100% ToolTip check across all interactive widgets
            missing = []
            for w in win.findChildren(_QtW.QWidget):
                if isinstance(w, (_QtW.QPushButton, _QtW.QCheckBox, _QtW.QComboBox, _QtW.QLineEdit, _QtW.QSpinBox, _QtW.QDoubleSpinBox, _QtW.QSlider)):
                    if w.objectName() == "qt_spinbox_lineedit":
                        continue
                    if not w.toolTip().strip():
                        missing.append(f"{type(w).__name__}:{w.objectName()}")
            assert not missing, f"Missing tooltips: {missing}"
        finally:
            ui.close_existing_ui()

        win_r = ik_elbow_smoother.reload_plugin(reopen_ui=True)
        assert win_r is not None
        ui.close_existing_ui()
        print(f"[PASS] Maya {ver} S6 UI+Waveform+SideLayer+optionVar+ToolTips+Reload (v{ik_elbow_smoother.__version__})")
    finally:
        # Restore user optionVars cleanly
        for k in opt_keys:
            full = f"ikElbowSmoother_{k}"
            if full in saved_opts:
                val = saved_opts[full]
                if isinstance(val, str):
                    cmds.optionVar(sv=(full, val))
                elif isinstance(val, int):
                    cmds.optionVar(iv=(full, val))
                elif isinstance(val, float):
                    cmds.optionVar(fv=(full, val))
            elif cmds.optionVar(exists=full):
                cmds.optionVar(remove=full)
        maya.standalone.uninitialize()


if __name__ == "__main__":
    run_all()
