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

            # Verify start_angle slider removed + optionVar persistence roundtrip
            assert not hasattr(win, "sl_start_angle"), "sl_start_angle should be removed from UI"
            win.chk_loop_mode.setChecked(True)
            win.chk_sparse_bake.setChecked(False)
            win.sl_edge_preserve.setValue(12.0)
            win._save_prefs()
            ui.close_existing_ui()
            win = ik_elbow_smoother.show_ui()
            assert win.chk_loop_mode.isChecked() and not win.chk_sparse_bake.isChecked()
            assert abs(win.sl_edge_preserve.value() - 12.0) < 1e-4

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

        # 7. Screenshot 2 regression: 3 zero keys + multi-hump stretch must NOT balloon or go negative
        frames_s7 = list(range(0, 303))
        dense_s7 = [0.0] * 303
        for a7, b7 in ((8, 24), (60, 70), (103, 111), (118, 137), (143, 147), (178, 248)):
            for f7 in range(a7, b7 + 1):
                u7 = (f7 - a7) / max(1, b7 - a7)
                dense_s7[f7] = 0.7 * math.sin(math.pi * u7)
        in_s7, out_s7, _ = math_utils._fit_hermite_tangents_1d(dense_s7, [0, 282, 302])
        for t7 in range(0, 303):
            if t7 <= 282:
                pv7 = math_utils._eval_hermite_segment(dense_s7[0], dense_s7[282], out_s7[0], in_s7[1], 282.0, t7 / 282.0)
            else:
                pv7 = math_utils._eval_hermite_segment(dense_s7[282], dense_s7[302], out_s7[1], in_s7[2], 20.0, (t7 - 282) / 20.0)
            assert abs(pv7) <= 1e-10, f"Zero-to-zero balloon arch at f{t7}: {pv7}"

        fit_s7 = math_utils.fit_sparse_hermite_vector_curve(
            frames_s7, [dense_s7, dense_s7], tolerance=0.02,
            mode="existing_keys_only", preferred_frames=[0, 282, 302], lock_boundaries=True,
        )
        assert fit_s7.used_fallback and fit_s7.fallback_reason == "too_sparse"
        assert len(fit_s7.key_frames) >= 15, f"Expected adaptive fallback keys >= 15, got {len(fit_s7.key_frames)}"
        for j7 in range(len(fit_s7.key_indices) - 1):
            a7 = fit_s7.key_indices[j7]
            b7 = fit_s7.key_indices[j7 + 1]
            if b7 - a7 > 1:
                dt7 = float(b7 - a7)
                m07 = math.tan(math.radians(fit_s7.out_angles_per_channel[0][j7]))
                m17 = math.tan(math.radians(fit_s7.in_angles_per_channel[0][j7 + 1]))
                for t7 in range(a7 + 1, b7):
                    pv7 = math_utils._eval_hermite_segment(
                        dense_s7[a7], dense_s7[b7], m07, m17, dt7, (t7 - a7) / dt7
                    )
                    assert pv7 >= -1e-5, f"Negative overshoot in fallback fit at f{t7}: {pv7}"

        # Maya E2E: 3 zero keys on stretch_up/low, zero keys on ik_ctrl.t/r, oscillating body
        info7 = test_scene.create_drag_test_scene(new_scene=True, start_frame=1, end_frame=60)
        ik7 = info7["ik_ctrl"]
        for attr7 in ("stretch_up", "stretch_low"):
            old_c7 = cmds.listConnections(f"{ik7}.{attr7}", s=True, d=False, type="animCurve") or []
            if old_c7:
                cmds.delete(old_c7)
            for kf7 in (1, 52, 60):
                cmds.setKeyframe(ik7, at=attr7, t=kf7, v=0.0)
        # Clear any t/r keys on ik_ctrl so stretch fallback triggers purely from 3 zero stretch keys
        tr_c7 = cmds.listConnections(ik7, s=True, d=False, type="animCurve") or []
        for tc7 in tr_c7:
            con7 = cmds.listConnections(f"{tc7}.output", s=False, d=True, plugs=True) or []
            if any(p.split(".")[-1] in ("translateX", "translateY", "translateZ", "rotateX", "rotateY", "rotateZ") for p in con7):
                cmds.delete(tc7)
        st_tgt7 = maya_ops.StretchRigTarget(
            info7["shoulder"], info7["elbow"], info7["wrist"], ik7,
            "stretch_up", "stretch_low", clavicle_ctrl=info7["clavicle_ctrl"],
        )
        sum7 = maya_ops.apply_stretch_smoothing(
            st_tgt7, 1, 60,
            math_utils.StretchSmoothParams(
                clavicle_share=0.65, max_clavicle_angle_deg=12.0,
                max_stretch_pct=3.5, layer_weight=0.5,
                key_mode="existing_keys_only", lock_boundary_frames=True,
            ),
            resample_shoulder=True,
        )
        assert sum7.used_fallback and sum7.fallback_reason == "too_sparse", (
            f"Expected too_sparse fallback, got used={sum7.used_fallback}, reason={sum7.fallback_reason}"
        )
        assert sum7.written_key_count >= 10, f"Expected >= 10 stretch keys, got {sum7.written_key_count}"
        min_s7 = 0.0
        with maya_ops.suspend_undo():
            for f7 in range(1, 61):
                cmds.currentTime(f7, edit=True)
                vu7 = cmds.getAttr(f"{ik7}.stretch_up")
                vl7 = cmds.getAttr(f"{ik7}.stretch_low")
                min_s7 = min(min_s7, vu7, vl7)
                assert vu7 >= -1e-5 and vl7 >= -1e-5, f"Negative stretch at f{f7}: up={vu7}, low={vl7}"
                if f7 in (1, 60):
                    assert abs(vu7) <= 1e-6 and abs(vl7) <= 1e-6, f"Boundary drift at f{f7}: up={vu7}, low={vl7}"
        print(
            f"[PASS] Maya {ver} S7 Anti-balloon & too_sparse fallback "
            f"(fit_keys={len(fit_s7.key_frames)}, maya_keys={sum7.written_key_count}, min_stretch={min_s7:.2e})"
        )

        # 8. Pre-straight start_angle_deg activation threshold (never shrinks bones, 0.0 below threshold)
        l_arm = 30.0
        def _pt_for_angle(deg_val: float):
            d_val = 2.0 * l_arm * math.sin(math.radians(deg_val) * 0.5)
            return (d_val, 0.0, 0.0)
        sh8 = [(0.0, 0.0, 0.0)] * 3
        el8 = [(15.0, 10.0, 0.0)] * 3
        wr8 = [(30.0, 0.0, 0.0)] * 3
        # Make actual segment lengths == 30.0 each
        el8 = [(30.0 * math.cos(math.radians(40.0)), 30.0 * math.sin(math.radians(40.0)), 0.0)] * 3
        wr8 = [(el8[0][0] + 30.0 * math.cos(math.radians(-40.0)), 0.0, 0.0)] * 3
        cl8 = [(-10.0, 0.0, 0.0)] * 3
        tg8 = [_pt_for_angle(125.0), _pt_for_angle(148.0), _pt_for_angle(180.0)]
        r8_early = math_utils.solve_stretch_cushion_sequence(
            sh8, el8, wr8, tg8,
            math_utils.StretchSmoothParams(
                start_angle_deg=135.0, cushion_strength=55.0, smooth_strength=50.0,
                max_stretch_pct=8.0, lock_boundary_frames=False,
                clavicle_share=0.65, max_clavicle_angle_deg=12.0,
            ),
            clavicle_positions=cl8,
        )
        r8_late = math_utils.solve_stretch_cushion_sequence(
            sh8, el8, wr8, tg8,
            math_utils.StretchSmoothParams(
                start_angle_deg=160.0, cushion_strength=55.0, smooth_strength=50.0,
                max_stretch_pct=8.0, lock_boundary_frames=False,
                clavicle_share=0.65, max_clavicle_angle_deg=12.0,
            ),
            clavicle_positions=cl8,
        )
        assert r8_early.applied_stretch_pct[0] == 0.0 and r8_early.clavicle_angles_deg[0] == 0.0
        assert r8_early.applied_stretch_pct[1] > 0.0 or r8_early.clavicle_angles_deg[1] > 0.0
        assert all(p >= 0.0 for p in r8_early.applied_stretch_pct)
        assert r8_late.applied_stretch_pct[0] == 0.0 and r8_late.applied_stretch_pct[1] == 0.0
        assert r8_late.clavicle_angles_deg[1] == 0.0
        assert all(p >= 0.0 for p in r8_late.applied_stretch_pct)

        # Auto-linked start_angle_deg=None smooth entry check (zero shrink, monotonic, pop drop)
        r_seq8 = [0.70, 0.78, 0.85, 0.90, 0.94, 0.975, 1.005, 1.035, 1.06, 1.08, 1.09, 1.09, 1.08, 1.06, 1.03, 0.99, 0.94, 0.88, 0.80, 0.70]
        sh8a = [(0.0, 0.0, 0.0)] * len(r_seq8)
        el8a = []
        wr8a = []
        tg8a = []
        for rv in r_seq8:
            d8 = rv * 60.0
            sc8 = rv if rv > 1.0 else 1.0
            l18, l28 = 30.0 * sc8, 30.0 * sc8
            tg8a.append((d8, 0.0, 0.0))
            if d8 >= l18 + l28 - 1e-9:
                el8a.append((l18, 0.0, 0.0))
                wr8a.append((l18 + l28, 0.0, 0.0))
            else:
                x8 = 0.5 * d8
                y8 = math.sqrt(max(0.0, l18 * l18 - x8 * x8))
                el8a.append((x8, y8, 0.0))
                wr8a.append((d8, 0.0, 0.0))
        r8_auto = math_utils.solve_stretch_cushion_sequence(
            sh8a, el8a, wr8a, tg8a,
            math_utils.StretchSmoothParams(
                start_angle_deg=None, cushion_strength=55.0, smooth_strength=50.0,
                max_stretch_pct=3.5, lock_boundary_frames=True,
            ),
        )
        assert all(p >= 0.0 for p in r8_auto.applied_stretch_pct)
        recoil8 = sum(1 for i8 in range(0, 10) if r8_auto.after_angles_deg[i8 + 1] < r8_auto.after_angles_deg[i8] - 0.05)
        assert recoil8 == 0, f"Auto-linked cushion had entry recoil: {recoil8}"
        assert r8_auto.after_max_pop_deg < r8_auto.before_max_pop_deg * 0.45, (
            f"Pop reduction insufficient: {r8_auto.before_max_pop_deg:.2f} -> {r8_auto.after_max_pop_deg:.2f}"
        )
        print(
            f"[PASS] Maya {ver} S8 Auto-linked cushion & compat start_angle_deg "
            f"(pop {r8_auto.before_max_pop_deg:.1f}°->{r8_auto.after_max_pop_deg:.1f}°, recoil={recoil8} | "
            f"compat 148° @135 st={r8_early.applied_stretch_pct[1]:.2f}% @160 st={r8_late.applied_stretch_pct[1]:.2f}%)"
        )

        # 9. Exact TrapMan01 pre-auto-stretch simulation: s_auto = max(1, d / (L_rest + st_up + st_low)) at 150%!
        cmds.file(new=True, force=True)
        cmds.select(clear=True)
        sh9 = cmds.joint(name="s9_sh", p=(0, 100, 0))
        el9 = cmds.joint(name="s9_el", p=(35, 99, -2))
        wr9 = cmds.joint(name="s9_wr", p=(70, 100, 0))
        cmds.joint(sh9, e=True, oj="xyz", sao="yup", ch=True, zso=True)
        cmds.joint(wr9, e=True, oj="none", zso=True)
        rest_l1_9 = cmds.getAttr(f"{el9}.tx")
        rest_l2_9 = cmds.getAttr(f"{wr9}.tx")
        ikh9, _ = cmds.ikHandle(name="s9_ikh", sj=sh9, ee=wr9, solver="ikRPsolver")
        c9 = cmds.circle(name="s9_hand_ik_ctrl", nr=(0, 1, 0), r=4, ch=False)[0]
        cmds.xform(c9, ws=True, t=(70, 100, 0))
        cmds.parent(ikh9, c9)
        cmds.addAttr(c9, ln="stretch_up", at="double", dv=0.0, k=True)
        cmds.addAttr(c9, ln="stretch_low", at="double", dv=0.0, k=True)

        db9 = cmds.createNode("distanceBetween", name="s9_db")
        cmds.connectAttr(f"{sh9}.worldMatrix[0]", f"{db9}.inMatrix1", force=True)
        cmds.connectAttr(f"{c9}.worldMatrix[0]", f"{db9}.inMatrix2", force=True)

        pma_l1 = cmds.createNode("plusMinusAverage")
        cmds.setAttr(f"{pma_l1}.input1D[0]", rest_l1_9)
        cmds.connectAttr(f"{c9}.stretch_up", f"{pma_l1}.input1D[1]", force=True)

        pma_l2 = cmds.createNode("plusMinusAverage")
        cmds.setAttr(f"{pma_l2}.input1D[0]", rest_l2_9)
        cmds.connectAttr(f"{c9}.stretch_low", f"{pma_l2}.input1D[1]", force=True)

        pma_tot = cmds.createNode("plusMinusAverage")
        cmds.connectAttr(f"{pma_l1}.output1D", f"{pma_tot}.input1D[0]", force=True)
        cmds.connectAttr(f"{pma_l2}.output1D", f"{pma_tot}.input1D[1]", force=True)

        md_rat = cmds.createNode("multiplyDivide")
        cmds.setAttr(f"{md_rat}.operation", 2)  # divide
        cmds.connectAttr(f"{db9}.distance", f"{md_rat}.input1X", force=True)
        cmds.connectAttr(f"{pma_tot}.output1D", f"{md_rat}.input2X", force=True)

        cond9 = cmds.createNode("condition")
        cmds.setAttr(f"{cond9}.operation", 2)  # greater than
        cmds.setAttr(f"{cond9}.secondTerm", 1.0)
        cmds.connectAttr(f"{md_rat}.outputX", f"{cond9}.firstTerm", force=True)
        cmds.connectAttr(f"{md_rat}.outputX", f"{cond9}.colorIfTrueR", force=True)
        cmds.setAttr(f"{cond9}.colorIfFalseR", 1.0)

        md_out = cmds.createNode("multiplyDivide")
        cmds.connectAttr(f"{pma_l1}.output1D", f"{md_out}.input1X", force=True)
        cmds.connectAttr(f"{pma_l2}.output1D", f"{md_out}.input1Y", force=True)
        cmds.connectAttr(f"{cond9}.outColorR", f"{md_out}.input2X", force=True)
        cmds.connectAttr(f"{cond9}.outColorR", f"{md_out}.input2Y", force=True)
        cmds.connectAttr(f"{md_out}.outputX", f"{el9}.tx", force=True)
        cmds.connectAttr(f"{md_out}.outputY", f"{wr9}.tx", force=True)

        for f9 in range(1, 31):
            # 45 cm (bent ~80 deg) -> 105 cm (150% over-extended!) -> 45 cm
            cmds.setKeyframe(c9, at="tx", t=f9, v=45.0 + 60.0 * (math.sin(math.pi * (f9 - 1) / 29.0) ** 2))

        st_tgt9 = maya_ops.StretchRigTarget(sh9, el9, wr9, c9, "stretch_up", "stretch_low")
        g9_u, g9_l = maya_ops.calibrate_stretch_attr_gains(st_tgt9, 1, fallback_cal_frame=15)
        assert maya_ops.detect_pre_auto_stretch(st_tgt9, 1, 15, g9_u), "Failed to detect pre_auto_stretch rig!"

        with maya_ops.suspend_undo():
            s9_before_angs = []
            for f9 in range(1, 31):
                cmds.currentTime(f9, edit=True)
                ps9_b, pe9_b, pw9_b = maya_ops.get_world_pivot(sh9), maya_ops.get_world_pivot(el9), maya_ops.get_world_pivot(wr9)
                s9_before_angs.append(math.degrees(math_utils.law_of_cosines_elbow_angle(
                    math_utils.vec_dist(ps9_b, pe9_b), math_utils.vec_dist(pe9_b, pw9_b), math_utils.vec_dist(ps9_b, pw9_b)
                )))
            ang9_before = s9_before_angs[14]
            assert ang9_before >= 179.0
            _, s9_pop_b, _ = math_utils._angle_dynamics(s9_before_angs)

        cmds.flushUndo()
        sum9 = maya_ops.apply_stretch_smoothing(
            st_tgt9, 1, 30,
            math_utils.StretchSmoothParams(max_stretch_pct=6.0, cushion_strength=65.0),
        )
        assert sum9.pre_auto_stretch_detected
        with maya_ops.suspend_undo():
            s9_after_angs = []
            for f9 in range(1, 31):
                cmds.currentTime(f9, edit=True)
                ps9_a, pe9_a, pw9_a = maya_ops.get_world_pivot(sh9), maya_ops.get_world_pivot(el9), maya_ops.get_world_pivot(wr9)
                l1_9a_f = math_utils.vec_dist(ps9_a, pe9_a)
                l2_9a_f = math_utils.vec_dist(pe9_a, pw9_a)
                d9_a_f = math_utils.vec_dist(ps9_a, pw9_a)
                s9_after_angs.append(math.degrees(math_utils.law_of_cosines_elbow_angle(l1_9a_f, l2_9a_f, d9_a_f)))
                if f9 == 15:
                    l1_9a, l2_9a = l1_9a_f, l2_9a_f
                    ang9_after = s9_after_angs[-1]
            _, s9_pop_a, _ = math_utils._angle_dynamics(s9_after_angs)
            assert ang9_after < 152.0, f"150% auto-stretch arm failed to bend! ang={ang9_after:.1f}"
            assert (l1_9a + l2_9a) <= 105.0 * 1.065, f"Bone bloated: {l1_9a + l2_9a:.2f}"
            assert s9_pop_a < s9_pop_b * 0.50, f"S9 pop reduction <50%: {s9_pop_b:.2f} -> {s9_pop_a:.2f}"
            for bf9 in (1, 30):
                cmds.currentTime(bf9, edit=True)
                assert abs(cmds.getAttr(f"{c9}.stretch_up")) <= 1e-6
                assert abs(cmds.getAttr(f"{c9}.stretch_low")) <= 1e-6
        cmds.undo()
        assert cmds.undoInfo(q=True, undoQueueEmpty=True), "S9 auto-stretch apply pushed >1 undo!"
        print(
            f"[PASS] Maya {ver} S9 Pre-Auto-Stretch 150% takeover "
            f"(f15 ang {ang9_before:.1f}°->{ang9_after:.1f}°, pop {s9_pop_b:.1f}°->{s9_pop_a:.1f}°, len={l1_9a + l2_9a:.2f}cm)"
        )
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
