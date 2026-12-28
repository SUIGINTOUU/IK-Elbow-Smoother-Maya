# -*- coding: utf-8 -*-
"""Standalone Maya test scene generator & verifier for IK Elbow Smoother.

Generates a clean, self-contained heavy-weapon dragging test animation in an empty
Maya scene featuring:
- A bobbing torso/body controller (vertical stride + sudden heave + subtle 3D sway)
- A clavicle controller & clavicle joint (non-XYZ rotateOrder to exercise real rigs)
- A 3-joint IK arm (Shoulder -> Elbow -> Wrist, Stretchy=0, ikRPsolver + Pole Vector)
- A low-slung IK wrist controller dragging a proxy heavy weapon along the floor,
  intentionally producing classic "一伸一缩" elbow pumping and 180 deg IK Pop snaps.

Usage in Maya Script Editor (Python):
    from ik_elbow_smoother import test_scene
    info = test_scene.create_drag_test_scene()
    # Or run automated before/after comparison right in Maya:
    test_scene.run_demo_comparison()
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import maya.cmds as cmds

from . import math_utils, maya_ops


def _create_ctrl_box(name: str, size: float = 4.0, color_index: int = 17) -> str:
    """Create a lightweight NURBS wireframe cube controller."""
    h = size * 0.5
    pts = [
        (-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h), (-h, -h, -h),
        (-h, h, -h), (h, h, -h), (h, -h, -h), (h, h, -h), (h, h, h),
        (h, -h, h), (h, h, h), (-h, h, h), (-h, -h, h), (-h, h, h), (-h, h, -h),
    ]
    crv = cmds.curve(name=name, degree=1, point=pts)
    for shape in (cmds.listRelatives(crv, shapes=True) or []):
        cmds.setAttr(f"{shape}.overrideEnabled", 1)
        cmds.setAttr(f"{shape}.overrideColor", color_index)
    return crv


def create_drag_test_scene(
    new_scene: bool = True,
    start_frame: int = 1,
    end_frame: int = 60,
) -> Dict[str, object]:
    """Create a complete clavicle + 3-joint IK arm heavy-dragging test scene.

    Returns:
        dict with created node names and frame range.
    """
    if new_scene:
        cmds.file(new=True, force=True)

    cmds.playbackOptions(
        minTime=start_frame,
        maxTime=end_frame,
        animationStartTime=start_frame,
        animationEndTime=end_frame,
    )
    cmds.currentTime(start_frame, edit=True)

    root_grp = cmds.group(empty=True, name="DragTest_Rig_GRP")

    # 1. Body/Torso root controller (standing at chest height y=135 cm)
    body_ctrl = cmds.circle(name="body_ctrl", normal=(0, 1, 0), radius=18.0, constructionHistory=False)[0]
    cmds.parent(body_ctrl, root_grp)
    for shape in (cmds.listRelatives(body_ctrl, shapes=True) or []):
        cmds.setAttr(f"{shape}.overrideEnabled", 1)
        cmds.setAttr(f"{shape}.overrideColor", 17)  # yellow
    cmds.setAttr(f"{body_ctrl}.translate", 0.0, 135.0, 0.0)

    # Subtle visual torso box
    torso_geo = cmds.polyCube(name="torso_proxy_geo", width=26, height=40, depth=16, constructionHistory=False)[0]
    cmds.setAttr(f"{torso_geo}.translate", 0.0, -10.0, 0.0)
    cmds.parent(torso_geo, body_ctrl)
    cmds.setAttr(f"{torso_geo}.overrideEnabled", 1)
    cmds.setAttr(f"{torso_geo}.overrideDisplayType", 2)  # reference

    # 2. Clavicle offset + controller (using ZXY rotateOrder = 2 for realistic rig coverage)
    clav_offset = cmds.group(empty=True, name="clavicle_ctrl_offset", parent=body_ctrl)
    cmds.setAttr(f"{clav_offset}.translate", 4.0, 4.0, 0.0)
    clavicle_ctrl = _create_ctrl_box("clavicle_ctrl", size=6.0, color_index=6)  # blue
    cmds.parent(clavicle_ctrl, clav_offset)
    cmds.setAttr(f"{clavicle_ctrl}.translate", 0.0, 0.0, 0.0)
    cmds.setAttr(f"{clavicle_ctrl}.rotate", 0.0, 0.0, 0.0)
    cmds.setAttr(f"{clavicle_ctrl}.rotateOrder", 2)  # ZXY

    # 3. Clavicle joint + 3-joint IK arm (L1 = 28 cm, L2 = 26 cm, L_max = 54 cm, Stretchy = 0)
    cmds.select(clear=True)
    clavicle_jnt = cmds.joint(name="clavicle_jnt", position=(4.0, 139.0, 0.0))
    shoulder_jnt = cmds.joint(name="shoulder_jnt", position=(18.0, 139.0, 0.0))
    elbow_jnt = cmds.joint(name="elbow_jnt", position=(24.0, 111.65, -3.5))
    wrist_jnt = cmds.joint(name="wrist_jnt", position=(28.0, 86.0, 0.0))

    # Orient joints cleanly and set preferred angle so ikRPsolver bends backward naturally
    cmds.joint(clavicle_jnt, e=True, orientJoint="xyz", secondaryAxisOrient="yup", children=True, zeroScaleOrient=True)
    cmds.joint(wrist_jnt, e=True, orientJoint="none", zeroScaleOrient=True)
    cmds.parent(clavicle_jnt, clavicle_ctrl)

    # Measure exact built rigid bone lengths (L1, L2)
    p_sh = maya_ops.get_world_pivot(shoulder_jnt)
    p_el = maya_ops.get_world_pivot(elbow_jnt)
    p_wr = maya_ops.get_world_pivot(wrist_jnt)
    l1 = math_utils.vec_dist(p_sh, p_el)
    l2 = math_utils.vec_dist(p_el, p_wr)
    l_max = l1 + l2

    # 4. IK Rotate-Plane Solver + IK Wrist Ctrl + Pole Vector + Stretch Up / Stretch Low attrs
    ik_handle, _effector = cmds.ikHandle(
        name="arm_ikHandle",
        startJoint=shoulder_jnt,
        endEffector=wrist_jnt,
        solver="ikRPsolver",
    )
    ik_ctrl = _create_ctrl_box("ik_wrist_ctrl", size=7.0, color_index=13)  # red
    cmds.parent(ik_ctrl, root_grp)
    cmds.setAttr(f"{ik_ctrl}.translate", p_wr[0], p_wr[1], p_wr[2])
    cmds.parent(ik_handle, ik_ctrl)
    cmds.setAttr(f"{ik_handle}.visibility", 0)

    # Wire authentic additive-cm `stretch_up` and `stretch_low` custom attributes (matching LZ_RIG_Grp!)
    cmds.addAttr(ik_ctrl, longName="stretch", attributeType="double", min=0.0, max=1.0, defaultValue=0.0, keyable=True)
    cmds.addAttr(ik_ctrl, longName="stretch_up", attributeType="double", defaultValue=0.0, keyable=True)
    cmds.addAttr(ik_ctrl, longName="stretch_low", attributeType="double", defaultValue=0.0, keyable=True)

    rest_el_tx = cmds.getAttr(f"{elbow_jnt}.translateX")
    rest_wr_tx = cmds.getAttr(f"{wrist_jnt}.translateX")
    sign_el = 1.0 if rest_el_tx >= 0.0 else -1.0
    sign_wr = 1.0 if rest_wr_tx >= 0.0 else -1.0

    pma_up = cmds.createNode("plusMinusAverage", name="arm_stretch_up_pma")
    cmds.setAttr(f"{pma_up}.input1D[0]", rest_el_tx)
    if sign_el < 0.0:
        md_up = cmds.createNode("multiplyDivide", name="arm_stretch_up_sign_md")
        cmds.setAttr(f"{md_up}.input2X", -1.0)
        cmds.connectAttr(f"{ik_ctrl}.stretch_up", f"{md_up}.input1X", force=True)
        cmds.connectAttr(f"{md_up}.outputX", f"{pma_up}.input1D[1]", force=True)
    else:
        cmds.connectAttr(f"{ik_ctrl}.stretch_up", f"{pma_up}.input1D[1]", force=True)
    cmds.connectAttr(f"{pma_up}.output1D", f"{elbow_jnt}.translateX", force=True)

    pma_low = cmds.createNode("plusMinusAverage", name="arm_stretch_low_pma")
    cmds.setAttr(f"{pma_low}.input1D[0]", rest_wr_tx)
    if sign_wr < 0.0:
        md_low = cmds.createNode("multiplyDivide", name="arm_stretch_low_sign_md")
        cmds.setAttr(f"{md_low}.input2X", -1.0)
        cmds.connectAttr(f"{ik_ctrl}.stretch_low", f"{md_low}.input1X", force=True)
        cmds.connectAttr(f"{md_low}.outputX", f"{pma_low}.input1D[1]", force=True)
    else:
        cmds.connectAttr(f"{ik_ctrl}.stretch_low", f"{pma_low}.input1D[1]", force=True)
    cmds.connectAttr(f"{pma_low}.output1D", f"{wrist_jnt}.translateX", force=True)

    pole_ctrl = _create_ctrl_box("elbow_pv_ctrl", size=4.0, color_index=14)  # green
    cmds.parent(pole_ctrl, root_grp)
    cmds.setAttr(f"{pole_ctrl}.translate", 22.0, 112.0, -42.0)
    cmds.poleVectorConstraint(pole_ctrl, ik_handle)

    # Heavy weapon proxy attached to IK wrist (visually clarifies dragging grip)
    weapon_grp = cmds.group(empty=True, name="heavy_weapon_proxy", parent=ik_ctrl)
    blade = cmds.polyCube(name="weapon_blade_geo", width=4.0, height=5.0, depth=65.0, constructionHistory=False)[0]
    cmds.setAttr(f"{blade}.translate", 0.0, -2.0, -28.0)
    cmds.parent(blade, weapon_grp)
    cmds.setAttr(f"{blade}.overrideEnabled", 1)
    cmds.setAttr(f"{blade}.overrideDisplayType", 2)

    # 5. Keyframe heavy-dragging animation engineered to trigger clear elbow pumping + IK Pop
    # Shoulder starts at (18, 139, 0); total arm length l_max ~= 54.0 cm.
    # Place hand dragging low near y=88..90 while body walks forward (+Z) and bobs vertically
    # so distance repeatedly pumps between ~0.88 * L_max and ~1.04 * L_max!
    for f in range(start_frame, end_frame + 1):
        t = (f - start_frame) / float(max(1, end_frame - start_frame))
        z_walk = 65.0 * t

        # Stride vertical bob + sharp high-frequency "pumping" heave that triggers 180 deg pop
        stride_bob = 3.8 * math.sin(2.0 * math.pi * 3.0 * t)
        heave_spike = 2.2 * math.sin(2.0 * math.pi * 9.0 * t)
        body_y = 133.2 + stride_bob + heave_spike
        body_x = 1.6 * math.sin(2.0 * math.pi * 1.5 * t)
        body_ry = 5.0 * math.sin(2.0 * math.pi * 3.0 * t)

        cmds.setKeyframe(body_ctrl, at="tx", t=f, v=body_x)
        cmds.setKeyframe(body_ctrl, at="ty", t=f, v=body_y)
        cmds.setKeyframe(body_ctrl, at="tz", t=f, v=z_walk)
        cmds.setKeyframe(body_ctrl, at="ry", t=f, v=body_ry)

        # Subtle natural breathing/weight sway on clavicle
        cmds.setKeyframe(clavicle_ctrl, at="rx", t=f, v=0.0)
        cmds.setKeyframe(clavicle_ctrl, at="ry", t=f, v=0.0)
        cmds.setKeyframe(clavicle_ctrl, at="rz", t=f, v=-2.0 + 1.5 * math.sin(2.0 * math.pi * 3.0 * t))

        # IK hand drags heavy weapon behind body along the floor with sticky resistance
        # (reaches ~101.5% on heave peaks, triggering sharp 180 deg elbow pop & pumping!)
        drag_lag = -7.5 - 2.2 * math.sin(2.0 * math.pi * 3.0 * t - 0.6)
        hand_x = 22.0 + 1.0 * math.sin(2.0 * math.pi * 2.0 * t)
        hand_y = 87.5 + 0.5 * math.sin(2.0 * math.pi * 6.0 * t)
        hand_z = z_walk + drag_lag

        cmds.setKeyframe(ik_ctrl, at="tx", t=f, v=hand_x)
        cmds.setKeyframe(ik_ctrl, at="ty", t=f, v=hand_y)
        cmds.setKeyframe(ik_ctrl, at="tz", t=f, v=hand_z)

        # Pole vector tracks behind character
        cmds.setKeyframe(pole_ctrl, at="tx", t=f, v=24.0)
        cmds.setKeyframe(pole_ctrl, at="ty", t=f, v=115.0)
        cmds.setKeyframe(pole_ctrl, at="tz", t=f, v=z_walk - 45.0)

    cmds.currentTime(start_frame, edit=True)
    cmds.select(clear=True)

    return {
        "root_grp": root_grp,
        "body_ctrl": body_ctrl,
        "clavicle_ctrl": clavicle_ctrl,
        "clavicle_jnt": clavicle_jnt,
        "shoulder": shoulder_jnt,
        "elbow": elbow_jnt,
        "wrist": wrist_jnt,
        "ik_ctrl": ik_ctrl,
        "stretch_up_attr": "stretch_up",
        "stretch_low_attr": "stretch_low",
        "ik_handle": ik_handle,
        "pole_ctrl": pole_ctrl,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "l1": l1,
        "l2": l2,
        "l_max": l_max,
    }


def _measure_actual_maya_elbow_metrics(
    shoulder: str,
    elbow: str,
    wrist: str,
    start_frame: int,
    end_frame: int,
    knee_ratio: float = 0.92,
) -> math_utils.ArmMetrics:
    """Measure true evaluated Maya joint positions (including live ikRPsolver result)."""
    sh_pts = []
    el_pts = []
    wr_pts = []
    with maya_ops.preserve_scene_state(layer_to_mute=None, pause_undo=True):
        for f in range(start_frame, end_frame + 1):
            cmds.currentTime(f, edit=True)
            sh_pts.append(maya_ops.get_world_pivot(shoulder))
            el_pts.append(maya_ops.get_world_pivot(elbow))
            wr_pts.append(maya_ops.get_world_pivot(wrist))
    l1 = math_utils.median([math_utils.vec_dist(s, e) for s, e in zip(sh_pts, el_pts)])
    l2 = math_utils.median([math_utils.vec_dist(e, w) for e, w in zip(el_pts, wr_pts)])
    return math_utils.compute_arm_metrics(l1, l2, sh_pts, wr_pts, knee_ratio=knee_ratio)


def run_demo_comparison(params: Optional[math_utils.SmoothParams] = None) -> Dict[str, object]:
    """Build test scene, apply IK Elbow Smoother, and report live Maya IK evaluation metrics."""
    info = create_drag_test_scene(new_scene=True)
    nodes = maya_ops.ArmRigNodes(
        shoulder=str(info["shoulder"]),
        elbow=str(info["elbow"]),
        wrist=str(info["wrist"]),
        ik_ctrl=str(info["ik_ctrl"]),
        clavicle_ctrl=str(info["clavicle_ctrl"]),
    )
    use_params = params if params is not None else math_utils.SmoothParams()
    start_f = int(info["start_frame"])
    end_f = int(info["end_frame"])

    before_live = _measure_actual_maya_elbow_metrics(
        nodes.shoulder, nodes.elbow, nodes.wrist, start_f, end_f, use_params.knee_ratio
    )
    summary = maya_ops.apply_elbow_smoothing(nodes, start_f, end_f, use_params)
    after_live = _measure_actual_maya_elbow_metrics(
        nodes.shoulder, nodes.elbow, nodes.wrist, start_f, end_f, use_params.knee_ratio
    )

    print("=== IK Elbow Smoother - Live Maya IK Evaluation ===")
    print(f"Max Elbow Angle : {before_live.max_elbow_angle_deg:.2f} deg -> {after_live.max_elbow_angle_deg:.2f} deg")
    print(f"Near-Straight Fr: {before_live.near_straight_frame_count} -> {after_live.near_straight_frame_count}")
    print(f"Max Angular Vel : {before_live.max_angular_velocity_deg:.2f} deg/f -> {after_live.max_angular_velocity_deg:.2f} deg/f")
    print(f"Max Pop Accel   : {before_live.max_angular_accel_deg:.2f} deg/f^2 -> {after_live.max_angular_accel_deg:.2f} deg/f^2")
    print(f"RMS Pumping Acc : {before_live.rms_angular_accel_deg:.2f} deg/f^2 -> {after_live.rms_angular_accel_deg:.2f} deg/f^2")
    print(f"Clavicle Max Rot: {summary.solve_result.max_clavicle_angle_deg:.2f} deg | Max IK Offset: {summary.solve_result.max_ik_offset:.3f} cm")

    return {
        "scene_info": info,
        "summary": summary,
        "before_live": before_live,
        "after_live": after_live,
    }


def run_stretch_demo_comparison(
    params: Optional[math_utils.StretchSmoothParams] = None,
) -> Dict[str, object]:
    """Build test scene, apply pure Stretch Up/Low smoothing (zero IK T/R/S edit), and compare live."""
    info = create_drag_test_scene(new_scene=True)
    target = maya_ops.StretchRigTarget(
        shoulder=str(info["shoulder"]),
        elbow=str(info["elbow"]),
        wrist=str(info["wrist"]),
        ik_ctrl=str(info["ik_ctrl"]),
        stretch_up_attr=str(info["stretch_up_attr"]),
        stretch_low_attr=str(info["stretch_low_attr"]),
    )
    use_params = params if params is not None else math_utils.StretchSmoothParams()
    start_f = int(info["start_frame"])
    end_f = int(info["end_frame"])

    before_live = _measure_actual_maya_elbow_metrics(
        target.shoulder, target.elbow, target.wrist, start_f, end_f
    )
    summary = maya_ops.apply_stretch_smoothing(target, start_f, end_f, use_params)

    # Measure true live elbow angle directly from actual bone positions (accounting for stretched lengths!)
    live_angles = []
    with maya_ops.preserve_scene_state(layer_to_mute=None, pause_undo=True):
        for f in range(start_f, end_f + 1):
            cmds.currentTime(f, edit=True)
            ps = maya_ops.get_world_pivot(target.shoulder)
            pe = maya_ops.get_world_pivot(target.elbow)
            pw = maya_ops.get_world_pivot(target.wrist)
            l1 = math_utils.vec_dist(ps, pe)
            l2 = math_utils.vec_dist(pe, pw)
            d = math_utils.vec_dist(ps, pw)
            live_angles.append(math.degrees(math_utils.law_of_cosines_elbow_angle(l1, l2, d)))

    after_vel, after_pop, after_rms = math_utils._angle_dynamics(live_angles)
    after_max_ang = max(live_angles)

    print("=== IK Elbow Smoother (Stretch Up/Low Only - Zero IK T/R/S Edit) ===")
    print(f"Max Elbow Angle : {before_live.max_elbow_angle_deg:.2f} deg -> {after_max_ang:.2f} deg")
    print(f"Max Angular Vel : {before_live.max_angular_velocity_deg:.2f} deg/f -> {after_vel:.2f} deg/f")
    print(f"Max Pop Accel   : {before_live.max_angular_accel_deg:.2f} deg/f^2 -> {after_pop:.2f} deg/f^2")
    print(f"RMS Pumping Acc : {before_live.rms_angular_accel_deg:.2f} deg/f^2 -> {after_rms:.2f} deg/f^2")
    print(f"Max MicroStretch: +{summary.solve_result.max_stretch_applied_pct:.2f}% | Keys: {summary.written_key_count}/{summary.total_frames}")

    return {
        "scene_info": info,
        "summary": summary,
        "before_live": before_live,
        "after_live_angles": live_angles,
        "after_max_angle_deg": after_max_ang,
        "after_vel_deg": after_vel,
        "after_pop_deg": after_pop,
        "after_rms_deg": after_rms,
    }
