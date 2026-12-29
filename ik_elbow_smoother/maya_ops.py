# -*- coding: utf-8 -*-
"""Maya scene interaction module for IK Elbow Smoother.

Uses `maya.cmds` and `maya.api.OpenMaya` (API 2.0) exclusively.
Key guarantees:
- Rig-agnostic world-space sampling (supports non-zero rotatePivot, frozen
  transforms, offsetParentMatrix, jointOrient, and negative-scale mirrored rigs).
- Row-vector matrix conversion matching Maya API 2.0 (`world = local * parent`).
- Non-destructive Additive AnimLayer creation / idempotent overwrite / mute /
  clear / bake-merge (never modifies original BaseAnimation keys unless user
  explicitly chooses Bake & Merge).
- Single-step Undo chunk protection for all write operations; zero Undo stack
  pollution during read-only analysis.
- Zero custom plugin nodes or scene `requires` pollution.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import maya.api.OpenMaya as om2
import maya.cmds as cmds

from . import math_utils

DEFAULT_LAYER_NAME = "IK_Elbow_Smoother_Layer"

_TRANSLATE_ATTRS = ("translateX", "translateY", "translateZ")
_ROTATE_ATTRS = ("rotateX", "rotateY", "rotateZ")
_ROT_BLEND_INPUTS = ("inputBX", "inputBY", "inputBZ")


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ArmRigNodes:
    """Scene node names defining an IK arm (rig-agnostic)."""

    shoulder: str
    elbow: str
    wrist: str
    ik_ctrl: str
    clavicle_ctrl: Optional[str] = None


@dataclass
class SampledArmData:
    """World-space & controller-space animation samples across a frame range."""

    frames: List[int]
    shoulder_positions: List[math_utils.Vec3]
    elbow_positions: List[math_utils.Vec3]
    wrist_positions: List[math_utils.Vec3]
    target_positions: List[math_utils.Vec3]
    ik_ctrl_parent_mats: List[om2.MMatrix]
    clavicle_positions: Optional[List[math_utils.Vec3]] = None
    clavicle_world_mats: Optional[List[om2.MMatrix]] = None
    clavicle_base_eulers_deg: Optional[List[Tuple[float, float, float]]] = None
    clavicle_scales: Optional[List[Tuple[float, float, float]]] = None
    clavicle_rotate_axes_deg: Optional[List[Tuple[float, float, float]]] = None
    clavicle_rotate_order: int = 0
    effector_local_offset: math_utils.Vec3 = (0.0, 0.0, 0.0)


@dataclass
class StretchRigTarget:
    """Target nodes and custom stretch attributes (strictly zero IK T/R/S or joint edits)."""

    shoulder: str
    elbow: str
    wrist: str
    ik_ctrl: str
    stretch_up_attr: str
    stretch_low_attr: str = ""
    clavicle_ctrl: Optional[str] = None

    @property
    def is_single_attr(self) -> bool:
        up = (self.stretch_up_attr or "").strip()
        low = (self.stretch_low_attr or "").strip()
        return (not up) or (not low) or (up == low)

    @property
    def primary_attr(self) -> str:
        return (self.stretch_up_attr or self.stretch_low_attr or "").strip()


@dataclass
class StretchApplySummary:
    """Result summary returned by `apply_stretch_smoothing`."""

    layer_name: str
    frame_start: int
    frame_end: int
    solve_result: math_utils.StretchSolveResult
    stretch_up_attr: str
    stretch_low_attr: str
    gain_up_cm_per_unit: float
    gain_low_cm_per_unit: float
    key_mode: str = "sparse_adaptive"
    total_frames: int = 0
    written_key_count: int = 0
    fit_error_units: float = 0.0
    used_fallback: bool = False
    fallback_reason: str = ""
    keyed_clavicle_attrs: List[str] = field(default_factory=list)
    clavicle_key_count: int = 0
    used_fallback_clavicle: bool = False
    fallback_reason_clavicle: str = ""
    pre_auto_stretch_detected: bool = False


def list_writable_custom_numeric_attrs(node: str) -> List[str]:
    """List unlocked, keyable numeric user-defined attributes on `node`."""
    if not node or not cmds.objExists(node):
        return []
    ud = cmds.listAttr(node, userDefined=True) or []
    out: List[str] = []
    for attr in ud:
        plug = f"{node}.{attr}"
        try:
            atype = cmds.getAttr(plug, type=True)
        except Exception:
            continue
        if atype not in ("double", "float", "doubleLinear"):
            continue
        if _is_attr_writable(node, attr):
            out.append(attr)
    return out


def detect_stretch_attrs(ik_ctrl: str) -> Tuple[Optional[str], Optional[str]]:
    """Auto-detect upper/lower (or single unified) arm stretch custom attributes.

    Recognizes common naming conventions: stretch_up/low, stretchy, length1/length2,
    len1/len2, armLength, upperLen/lowerLen, etc. Falls back to `(single_attr, None)`
    when only a unified stretch attribute exists.
    """
    attrs = list_writable_custom_numeric_attrs(ik_ctrl)
    if not attrs:
        return None, None

    up_scores: List[Tuple[int, str]] = []
    low_scores: List[Tuple[int, str]] = []
    single_scores: List[Tuple[int, str]] = []

    for attr in attrs:
        low = attr.lower()
        tokens = set(re.split(r"[_\-\s\.]+", low))
        is_stretch_like = any(
            k in low
            for k in (
                "stretch", "stretchy", "length", "armlen", "leglen",
                "scale", "len1", "len2", "uplen", "lowlen",
            )
        ) or ("len" in tokens)
        if not is_stretch_like:
            continue

        is_up_token = (
            "up" in tokens
            or "upper" in low
            or "top" in tokens
            or "bicep" in low
            or "thigh" in low
            or "hip" in tokens
            or "1" in tokens
            or low.endswith("up")
            or low.endswith("len1")
            or low.endswith("length1")
        )
        is_low_token = (
            "low" in tokens
            or "lower" in low
            or "fore" in low
            or "bot" in low
            or "shin" in low
            or "calf" in low
            or "knee" in low
            or "2" in tokens
            or low.endswith("low")
            or low.endswith("dn")
            or low.endswith("down")
            or low.endswith("len2")
            or low.endswith("length2")
        )

        # Base keyword score
        base = 30 if ("stretch" in low or "stretchy" in low) else 20
        if "length" in low or "armlen" in low or "leglen" in low:
            base += 10

        u_sc = base + (50 if is_up_token else 0) - (80 if is_low_token else 0)
        l_sc = base + (50 if is_low_token else 0) - (80 if is_up_token else 0)
        if u_sc >= 50:
            up_scores.append((u_sc, attr))
        if l_sc >= 50:
            low_scores.append((l_sc, attr))

        # Unified single-channel candidate (skip binary 0/1 auto-stretch toggle named exactly "stretch"?)
        # Keep as fallback only if no up/low pair exists (and prefer non-boolean double/float).
        if not is_up_token and not is_low_token:
            s_sc = base
            if "armlength" in low or "armlen" in low or "leglength" in low or "leglen" in low or "length" in low:
                s_sc += 25
            elif "stretchy" in low or "stretch" in low:
                s_sc += 15
            single_scores.append((s_sc, attr))

    up_attr = max(up_scores, key=lambda x: x[0])[1] if up_scores else None
    low_attr = max(low_scores, key=lambda x: x[0])[1] if low_scores else None
    if up_attr and low_attr and up_attr == low_attr:
        low_attr = None
    if not up_attr and not low_attr and single_scores:
        best_single = max(single_scores, key=lambda x: x[0])[1]
        return best_single, None
    return up_attr, low_attr


@dataclass
class ApplySummary:
    """Result summary returned by `apply_elbow_smoothing`."""

    layer_name: str
    frame_start: int
    frame_end: int
    solve_result: math_utils.SequenceSolveResult
    keyed_ik_attrs: List[str]
    keyed_clavicle_attrs: List[str]
    key_mode: str = "sparse_adaptive"
    total_frames: int = 0
    ik_key_count: int = 0
    clavicle_key_count: int = 0
    ik_fit_error: float = 0.0
    clavicle_fit_error: float = 0.0
    used_fallback_ik: bool = False
    used_fallback_clavicle: bool = False
    fallback_reason_ik: str = ""
    fallback_reason_clavicle: str = ""


# ---------------------------------------------------------------------------
# Context managers (Undo safety & viewport refresh suspension)
# ---------------------------------------------------------------------------

@contextmanager
def undo_chunk(name: str = "IK_Elbow_Smoother"):
    """Group all Maya edits inside one atomic Ctrl+Z undo step."""
    cmds.undoInfo(openChunk=True, chunkName=name)
    try:
        yield
    finally:
        cmds.undoInfo(closeChunk=True)


@contextmanager
def suspend_undo():
    """Temporarily pause Undo recording for read-only time scrubbing / inspection."""
    was_enabled = cmds.undoInfo(q=True, stateWithoutFlush=True)
    if was_enabled:
        cmds.undoInfo(stateWithoutFlush=False)
    try:
        yield
    finally:
        if was_enabled:
            cmds.undoInfo(stateWithoutFlush=True)


@contextmanager
def preserve_scene_state(
    layer_to_mute: Optional[str] = None,
    pause_undo: bool = False,
    fast_eval: bool = True,
):
    """Preserve currentTime, VP2/refresh, evaluationManager, and AnimLayer mute state."""
    orig_time = cmds.currentTime(q=True)
    is_batch = cmds.about(batch=True)

    had_layer = bool(layer_to_mute and cmds.objExists(layer_to_mute))
    orig_mute = None
    if had_layer:
        orig_mute = cmds.animLayer(layer_to_mute, q=True, mute=True)

    was_undo = cmds.undoInfo(q=True, stateWithoutFlush=True)
    if pause_undo and was_undo:
        cmds.undoInfo(stateWithoutFlush=False)

    orig_eval_mode = None
    if fast_eval:
        try:
            modes = cmds.evaluationManager(q=True, mode=True)
            if modes:
                orig_eval_mode = modes[0]
                if orig_eval_mode != "off":
                    cmds.evaluationManager(mode="off")
        except Exception:
            orig_eval_mode = None

    was_ogs_paused = False
    if not is_batch:
        cmds.refresh(suspend=True)
        try:
            was_ogs_paused = bool(cmds.ogs(q=True, pause=True))
            if not was_ogs_paused:
                cmds.ogs(pause=True)
        except Exception:
            was_ogs_paused = True

    try:
        if had_layer and not orig_mute:
            cmds.animLayer(layer_to_mute, e=True, mute=True)
        yield
    finally:
        if had_layer and orig_mute is not None and cmds.objExists(layer_to_mute):
            cmds.animLayer(layer_to_mute, e=True, mute=orig_mute)
        cmds.currentTime(orig_time, edit=True)
        if orig_eval_mode is not None and orig_eval_mode != "off":
            try:
                cmds.evaluationManager(mode=orig_eval_mode)
            except Exception:
                pass
        if not is_batch:
            if not was_ogs_paused:
                try:
                    cmds.ogs(pause=True)  # toggles unpause back to active state
                except Exception:
                    pass
            cmds.refresh(suspend=False)
        if pause_undo and was_undo:
            cmds.undoInfo(stateWithoutFlush=True)


# ---------------------------------------------------------------------------
# Low-level OpenMaya API 2.0 & attribute helpers
# ---------------------------------------------------------------------------

def get_playback_range() -> Tuple[int, int]:
    """Return current Maya playback min/max integer frames."""
    start = int(round(cmds.playbackOptions(q=True, minTime=True)))
    end = int(round(cmds.playbackOptions(q=True, maxTime=True)))
    return start, end


def get_selected_nodes() -> List[str]:
    """Return currently selected transform/joint DAG nodes."""
    return cmds.ls(selection=True, transforms=True) or []


_RIG_BFS_DOWNSTREAM_TYPES = {
    "transform",
    "joint",
    "ikHandle",
    "parentConstraint",
    "pointConstraint",
    "orientConstraint",
    "scaleConstraint",
    "aimConstraint",
    "decomposeMatrix",
    "multMatrix",
    "wtAddMatrix",
    "blendMatrix",
    "pairBlend",
    "choice",
    "blendColors",
}

_RIG_BFS_UPSTREAM_MATRIX_TYPES = {
    "decomposeMatrix",
    "multMatrix",
    "wtAddMatrix",
    "blendMatrix",
    "pairBlend",
    "choice",
    "blendColors",
}


def _short_name(node: str) -> str:
    return node.split("|")[-1]


def _extract_namespace(node: str) -> str:
    leaf = _short_name(node)
    if ":" in leaf:
        return leaf.rsplit(":", 1)[0]
    return ""


def _extract_side_token(node: str) -> Optional[str]:
    leaf = _short_name(node).split(":")[-1].lower()
    tokens = [t for t in re.split(r"[_\-\s\.]+", leaf) if t]
    for tok in tokens:
        if tok in ("l", "lf", "lt", "left"):
            return "L"
        if tok in ("r", "rt", "right"):
            return "R"
    if leaf.startswith("left"):
        return "L"
    if leaf.startswith("right"):
        return "R"
    return None


def _constraint_targets(constraint_node: str) -> List[str]:
    ctype = cmds.nodeType(constraint_node)
    cmd_map = {
        "parentConstraint": cmds.parentConstraint,
        "pointConstraint": cmds.pointConstraint,
        "orientConstraint": cmds.orientConstraint,
        "aimConstraint": cmds.aimConstraint,
        "scaleConstraint": cmds.scaleConstraint,
    }
    fn = cmd_map.get(ctype)
    if fn is None:
        return []
    try:
        return fn(constraint_node, q=True, targetList=True) or []
    except Exception:
        return []


def _extract_joints_from_ik_handle(ik_handle: str) -> Optional[Tuple[str, str, str]]:
    """Return (shoulder, elbow, wrist) for a 2-bone ikRPsolver handle (namespace-safe)."""
    if not cmds.objExists(ik_handle) or cmds.nodeType(ik_handle) != "ikHandle":
        return None
    solver = cmds.ikHandle(ik_handle, q=True, solver=True)
    if not solver or not cmds.objExists(solver) or cmds.nodeType(solver) != "ikRPsolver":
        return None
    jnts = cmds.ikHandle(ik_handle, q=True, jointList=True) or []
    if len(jnts) != 2:
        return None
    shoulder, elbow = jnts[0], jnts[1]

    ee = cmds.ikHandle(ik_handle, q=True, endEffector=True)
    wrist = None
    if ee and cmds.objExists(ee):
        # Reliable across Maya 2022-2027 & LZ_RIG_Grp: effector translate is driven by wrist joint
        for attr in ("translateX", "translateY", "translateZ"):
            conns = cmds.listConnections(f"{ee}.{attr}", s=True, d=False, type="joint") or []
            for cand in conns:
                if _short_to_long_node(cand) != _short_to_long_node(elbow):
                    wrist = cand
                    break
            if wrist:
                break

        if not wrist:
            # Fallback: child joint of elbow closest in world space to endEffector
            ee_pos = get_world_pivot(ee)
            child_jnts = cmds.listRelatives(elbow, children=True, type="joint") or []
            if child_jnts:
                wrist = min(child_jnts, key=lambda j: math_utils.vec_dist(get_world_pivot(j), ee_pos))

    if not wrist:
        return None
    return (shoulder, elbow, wrist)


def _find_downstream_rp_ik_handle(start_node: str, max_depth: int = 10) -> Optional[Tuple[str, str, str, str]]:
    """BFS downstream from an IK controller to find the 2-bone ikRPsolver handle it drives."""
    start_long = _short_to_long_node(start_node)
    start_pos = get_world_pivot(start_node)
    visited: Set[str] = {start_long}
    queue = deque([(start_long, 0)])
    candidates: List[Tuple[int, float, str, str, str, str]] = []

    while queue:
        cur, depth = queue.popleft()
        if depth > max_depth:
            continue

        cur_type = cmds.nodeType(cur)
        if cur_type == "ikHandle":
            chain = _extract_joints_from_ik_handle(cur)
            if chain is not None:
                sh, el, wr = chain
                d_wr = math_utils.vec_dist(start_pos, get_world_pivot(wr))
                candidates.append((depth, d_wr, cur, sh, el, wr))
            continue

        if depth == max_depth:
            continue

        neighbors: List[str] = []
        if cmds.objectType(cur, isAType="transform"):
            children = cmds.listRelatives(cur, children=True, type="transform", fullPath=True) or []
            neighbors.extend(children)

        outs = cmds.listConnections(cur, s=False, d=True, skipConversionNodes=True) or []
        for out_n in set(outs):
            if not cmds.objExists(out_n):
                continue
            otype = cmds.nodeType(out_n)
            if otype == "poleVectorConstraint":
                continue
            if otype in _RIG_BFS_DOWNSTREAM_TYPES:
                neighbors.append(_short_to_long_node(out_n))

        for nxt in neighbors:
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append((nxt, depth + 1))

    if not candidates:
        return None
    # Prefer closest wrist world proximity when multiple handles reachable, breaking ties by depth
    candidates.sort(key=lambda item: (round(item[1], 1), item[0]))
    _, _, ikh, sh, el, wr = candidates[0]
    return (_short_name(ikh), sh, el, wr)


def _find_upstream_ik_ctrl_from_handle(ik_handle: str, exclude_nodes: Set[str], max_depth: int = 8) -> Optional[str]:
    """Walk upstream from an ikHandle to locate its animator-facing IK wrist controller."""
    start_long = _short_to_long_node(ik_handle)
    visited: Set[str] = {start_long}
    queue = deque([(start_long, 0)])
    found: List[Tuple[int, int, str]] = []

    while queue:
        cur, depth = queue.popleft()
        if depth > max_depth:
            continue
        if depth > 0 and cur not in exclude_nodes and cmds.objectType(cur, isAType="transform"):
            if get_writable_attrs(cur, _TRANSLATE_ATTRS):
                has_crv = bool(cmds.listRelatives(cur, shapes=True, type="nurbsCurve"))
                if has_crv:
                    leaf = _short_name(cur).lower()
                    bonus = -10 if any(k in leaf for k in ("ik", "hand", "wrist", "foot", "ankle", "leg")) else 0
                    found.append((depth + bonus, depth, _short_name(cur)))

        if depth == max_depth:
            continue

        parents = cmds.listRelatives(cur, parent=True, fullPath=True) or []
        cons = (
            (cmds.listConnections(cur, s=True, d=False, type="constraint") or [])
            + (cmds.listRelatives(cur, children=True, type="constraint", fullPath=True) or [])
        )
        upstream: List[str] = list(parents)
        for c in set(cons):
            for tgt in _constraint_targets(c):
                if cmds.objExists(tgt):
                    upstream.append(_short_to_long_node(tgt))

        for u in upstream:
            if u not in visited:
                visited.add(u)
                queue.append((u, depth + 1))

    if not found:
        return None
    found.sort(key=lambda x: (x[0], x[1]))
    return found[0][2]


def _find_upstream_clavicle_ctrl(
    shoulder: str,
    elbow: str,
    wrist: str,
    ik_ctrl: Optional[str],
    max_depth: int = 10,
) -> Optional[str]:
    """Graph-based upstream search from shoulder joint to locate the primary clavicle controller."""
    sh_pos = get_world_pivot(shoulder)
    el_pos = get_world_pivot(elbow)
    wr_pos = get_world_pivot(wrist)
    l_max = math_utils.vec_dist(sh_pos, el_pos) + math_utils.vec_dist(el_pos, wr_pos)
    if l_max < math_utils.EPS:
        return None

    sh_ns = _extract_namespace(shoulder)
    target_side = _extract_side_token(ik_ctrl or shoulder) or _extract_side_token(shoulder)
    exclude_long = {
        _short_to_long_node(n)
        for n in (shoulder, elbow, wrist, ik_ctrl)
        if n and cmds.objExists(n)
    }

    start_long = _short_to_long_node(shoulder)
    visited: Set[str] = {start_long}
    queue = deque([(start_long, 0)])
    scored: List[Tuple[float, str]] = []

    torso_words = ("body", "spine", "chest", "pelvis", "root", "global", "all", "hip", "torso", "cog", "main", "world")
    secondary_words = ("pec", "out", "in", "sub", "detail", "tweak", "bck", "fwd", "back", "front", "drv", "offset", "zero", "grp", "con", "follow", "sdk")

    while queue:
        cur, depth = queue.popleft()
        if depth > max_depth:
            continue

        if depth > 0 and cur not in exclude_long and cmds.objectType(cur, isAType="transform"):
            writable_rot = get_writable_attrs(cur, _ROTATE_ATTRS)
            if writable_rot:
                has_crv = bool(cmds.listRelatives(cur, shapes=True, type="nurbsCurve"))
                is_joint = cmds.nodeType(cur) == "joint"
                if has_crv or is_joint:
                    c_pos = get_world_pivot(cur)
                    dist_sh = math_utils.vec_dist(c_pos, sh_pos)
                    if 0.04 * l_max <= dist_sh <= 1.25 * l_max:
                        leaf = _short_name(cur).split(":")[-1].lower()
                        score = 0.0
                        score += 25.0 if has_crv else 5.0
                        if _extract_namespace(cur) == sh_ns:
                            score += 20.0
                        c_side = _extract_side_token(cur)
                        if target_side and c_side == target_side:
                            score += 30.0
                        elif target_side and c_side and c_side != target_side:
                            score -= 90.0

                        if any(k in leaf for k in ("clav", "collar", "scap")):
                            score += 45.0
                        # Prefer primary clavicle ctrl over secondary scap/pec/out tweaks
                        if "clav" in leaf and "scap" in leaf:
                            score -= 25.0
                        tokens = set(re.split(r"[_\-\s\.]+", leaf))
                        if any(w in tokens for w in torso_words):
                            score -= 75.0
                        if any(w in tokens for w in secondary_words):
                            score -= 25.0
                        if "ctrl" in tokens or "ctl" in tokens or leaf.endswith("ctrl"):
                            score += 12.0
                        score -= 2.0 * depth
                        scored.append((score, _short_name(cur)))

        if depth == max_depth:
            continue

        next_nodes: List[str] = []
        # 1) Incoming constraints (both connected and child constraints)
        cons = set(cmds.listConnections(cur, s=True, d=False, type="constraint") or [])
        if cmds.objectType(cur, isAType="transform"):
            cons.update(cmds.listRelatives(cur, children=True, type="constraint", fullPath=True) or [])
        for c in cons:
            if not cmds.objExists(c) or cmds.nodeType(c) == "poleVectorConstraint":
                continue
            for tgt in _constraint_targets(c):
                if cmds.objExists(tgt):
                    next_nodes.append(_short_to_long_node(tgt))

        # 2) Connected ikHandle / ikEffector (e.g. LZ_RIG_Grp rt_clavicle_cladrv_ikHandle driving clavicle joint!)
        ikh_conns = set(cmds.listConnections(cur, s=True, d=True, type="ikHandle") or [])
        for ee_n in set(cmds.listConnections(cur, s=True, d=True, type="ikEffector") or []):
            ikh_conns.update(cmds.listConnections(ee_n, s=True, d=True, type="ikHandle") or [])
        for ikh in ikh_conns:
            if cmds.objExists(ikh):
                next_nodes.append(_short_to_long_node(ikh))

        # 3) Incoming matrix/blend driver nodes
        src_nodes = cmds.listConnections(cur, s=True, d=False, skipConversionNodes=True) or []
        for sn in set(src_nodes):
            if not cmds.objExists(sn):
                continue
            stype = cmds.nodeType(sn)
            if stype in _RIG_BFS_UPSTREAM_MATRIX_TYPES or stype in ("transform", "joint"):
                next_nodes.append(_short_to_long_node(sn))

        # 4) DAG parent
        if cmds.objectType(cur, isAType="transform"):
            parents = cmds.listRelatives(cur, parent=True, fullPath=True) or []
            next_nodes.extend(parents)

        for nxt in next_nodes:
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_node = scored[0]
    if best_score < 20.0:
        return None
    return best_node


def inspect_ctrl_constraint_note(ik_ctrl: str) -> str:
    """Return a concise Chinese status note if `ik_ctrl` is driven by a constraint or pairBlend."""
    if not ik_ctrl or not cmds.objExists(ik_ctrl):
        return ""
    has_pair_blend = False
    direct_cons: Set[str] = set()
    for attr in _TRANSLATE_ATTRS:
        srcs = cmds.listConnections(f"{ik_ctrl}.{attr}", s=True, d=False) or []
        for s in srcs:
            ntype = cmds.nodeType(s)
            if ntype == "pairBlend":
                has_pair_blend = True
            elif ntype.endswith("Constraint"):
                direct_cons.add(ntype)
    if direct_cons:
        return f"手腕受 {', '.join(sorted(direct_cons))} 直接约束（将优先用锁骨补偿，或先转 pairBlend/烘焙约束）"
    if has_pair_blend:
        return "手腕含 pairBlend 约束（Additive 动画层可正常叠加，不破坏原武器约束）"
    return "手腕通道自由可写"


def _is_leg_chain(
    shoulder: str,
    elbow: str,
    wrist: str,
    ik_ctrl: Optional[str] = None,
) -> bool:
    """Return True when the detected 2-bone IK chain looks like a leg (hip-knee-ankle/foot)."""
    leg_keys = ("hip", "thigh", "upleg", "leg", "knee", "shin", "calf", "ankle", "foot", "toe", "ball")
    arm_keys = ("arm", "shoulder", "elbow", "forearm", "wrist", "hand", "clav", "collar")
    leg_hits = 0
    arm_hits = 0
    for name in (shoulder, elbow, wrist, ik_ctrl or ""):
        if not name:
            continue
        leaf = _short_name(name).split(":")[-1].lower()
        if any(k in leaf for k in leg_keys):
            leg_hits += 1
        if any(k in leaf for k in arm_keys):
            arm_hits += 1
    return leg_hits > 0 and leg_hits >= arm_hits


def auto_detect_arm_rig(selected: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Universal graph-based auto-detection of Arm or Leg 2-bone IK chains."""
    nodes = list(selected) if selected is not None else get_selected_nodes()
    result: Dict[str, object] = {}
    notes: List[str] = []

    if not nodes:
        return result

    if len(nodes) >= 3:
        result["shoulder"] = nodes[0]
        result["elbow"] = nodes[1]
        result["wrist"] = nodes[2]
        if len(nodes) >= 4:
            result["ik_ctrl"] = nodes[3]
            up_a, low_a = detect_stretch_attrs(nodes[3])
            if up_a:
                result["stretch_up_attr"] = up_a
            if low_a:
                result["stretch_low_attr"] = low_a
        is_leg = _is_leg_chain(nodes[0], nodes[1], nodes[2], str(result.get("ik_ctrl") or ""))
        result["limb_type"] = "leg" if is_leg else "arm"
        if len(nodes) >= 5:
            result["clavicle_ctrl"] = nodes[4]
        elif not is_leg:
            clav = _find_upstream_clavicle_ctrl(nodes[0], nodes[1], nodes[2], result.get("ik_ctrl"))  # type: ignore[arg-type]
            if clav:
                result["clavicle_ctrl"] = clav
        else:
            notes.append("已识别腿部 IK（髋-膝-踝，无锁骨联动），建议使用拉伸或 IK 位移模式")
        if result.get("ik_ctrl"):
            notes.append(inspect_ctrl_constraint_note(str(result["ik_ctrl"])))
        result["notes"] = notes
        return result

    sel_node = nodes[0]
    sel_type = cmds.nodeType(sel_node)

    # Case A: User selected an ikHandle directly
    if sel_type == "ikHandle":
        chain = _extract_joints_from_ik_handle(sel_node)
        if chain:
            sh, el, wr = chain
            result["shoulder"], result["elbow"], result["wrist"] = sh, el, wr
            result["ik_handle"] = _short_name(sel_node)
            ik_c = _find_upstream_ik_ctrl_from_handle(sel_node, {_short_to_long_node(x) for x in chain})
            if ik_c:
                result["ik_ctrl"] = ik_c
                up_a, low_a = detect_stretch_attrs(ik_c)
                if up_a:
                    result["stretch_up_attr"] = up_a
                if low_a:
                    result["stretch_low_attr"] = low_a
            is_leg = _is_leg_chain(sh, el, wr, ik_c)
            result["limb_type"] = "leg" if is_leg else "arm"
            if not is_leg:
                clav = _find_upstream_clavicle_ctrl(sh, el, wr, ik_c)
                if clav:
                    result["clavicle_ctrl"] = clav
            else:
                notes.append("已识别腿部 IK（髋-膝-踝，无锁骨联动），建议使用拉伸或 IK 位移模式")
            notes.append(f"由 IK 手柄 {_short_name(sel_node)} 自动解析三节只读骨骼")
            if result.get("stretch_up_attr") and result.get("stretch_low_attr"):
                notes.append(f"已识别拉伸属性: {result['stretch_up_attr']} / {result['stretch_low_attr']}")
            result["notes"] = notes
            return result

    # Case B: User selected an IK Wrist / Foot Controller (most common workflow!)
    downstream_hit = _find_downstream_rp_ik_handle(sel_node)
    if downstream_hit is not None:
        ikh, sh, el, wr = downstream_hit
        result["shoulder"] = sh
        result["elbow"] = el
        result["wrist"] = wr
        result["ik_ctrl"] = sel_node
        result["ik_handle"] = ikh
        up_a, low_a = detect_stretch_attrs(sel_node)
        if up_a:
            result["stretch_up_attr"] = up_a
        if low_a:
            result["stretch_low_attr"] = low_a
        is_leg = _is_leg_chain(sh, el, wr, sel_node)
        result["limb_type"] = "leg" if is_leg else "arm"
        if not is_leg:
            clav = _find_upstream_clavicle_ctrl(sh, el, wr, sel_node)
            if clav:
                result["clavicle_ctrl"] = clav
        else:
            notes.append("已识别腿部 IK（髋-膝-踝，无锁骨联动），建议使用拉伸或 IK 位移模式")
        if up_a and low_a:
            notes.append(f"已识别拉伸属性: {up_a} / {low_a}（零改动 IK 位移/旋转/缩放，不动骨骼）")
        elif up_a:
            notes.append(f"已识别单通道拉伸属性: {up_a}")
        else:
            notes.append("未在控制器上自动发现拉伸属性，可在下方下拉框手动指定")
        notes.append(f"通过 {ikh} 自动识别 3 节只读测距骨骼")
        result["notes"] = notes
        return result

    # Case C: User selected a shoulder/hip joint directly
    if sel_type == "joint":
        sh = sel_node
        result["shoulder"] = sh
        children1 = cmds.listRelatives(sh, children=True, type="joint", fullPath=False) or []
        if children1:
            el = children1[0]
            result["elbow"] = el
            children2 = cmds.listRelatives(el, children=True, type="joint", fullPath=False) or []
            if children2:
                wr = children2[0]
                result["wrist"] = wr
                # Also try locating attached ikHandle -> ik_ctrl & clavicle
                ikhs = cmds.listConnections(sh, s=True, d=True, type="ikHandle") or []
                for ikh in set(ikhs):
                    if _extract_joints_from_ik_handle(ikh):
                        ik_c = _find_upstream_ik_ctrl_from_handle(
                            ikh, {_short_to_long_node(x) for x in (sh, el, wr)}
                        )
                        if ik_c:
                            result["ik_ctrl"] = ik_c
                            up_a, low_a = detect_stretch_attrs(ik_c)
                            if up_a:
                                result["stretch_up_attr"] = up_a
                            if low_a:
                                result["stretch_low_attr"] = low_a
                            notes.append(inspect_ctrl_constraint_note(ik_c))
                        break
                is_leg = _is_leg_chain(sh, el, wr, str(result.get("ik_ctrl") or ""))
                result["limb_type"] = "leg" if is_leg else "arm"
                if not is_leg:
                    clav = _find_upstream_clavicle_ctrl(sh, el, wr, result.get("ik_ctrl"))  # type: ignore[arg-type]
                    if clav:
                        result["clavicle_ctrl"] = clav
                else:
                    notes.append("已识别腿部 IK（髋-膝-踝，无锁骨联动），建议使用拉伸或 IK 位移模式")
        result["notes"] = notes
    return result


def auto_detect_arm_chain(selected: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """Backward-compatible wrapper returning string fields from `auto_detect_arm_rig`."""
    detected = auto_detect_arm_rig(selected)
    return {
        k: str(v)
        for k, v in detected.items()
        if k in ("shoulder", "elbow", "wrist", "ik_ctrl", "clavicle_ctrl") and v
    }


def collect_existing_key_frames(
    node: str,
    attrs: Sequence[str],
    start_frame: int,
    end_frame: int,
    exclude_layer: Optional[str] = DEFAULT_LAYER_NAME,
) -> List[int]:
    """Collect animator's existing keyframe times on `node.attrs` excluding `exclude_layer`.

    Traverses upstream through animBlendNode / pairBlend / unitConversion so keys remain
    discoverable on rigs with pairBlend constraints (like TrapMan01) or stacked layers,
    while ignoring curves created by `exclude_layer` to stay strictly idempotent.
    """
    if not node or not cmds.objExists(node):
        return []

    excluded_curves: Set[str] = set()
    if exclude_layer and layer_exists(exclude_layer):
        excluded_curves.update(cmds.animLayer(exclude_layer, q=True, animCurves=True) or [])

    found_curves: Set[str] = set()
    visited_plugs: Set[str] = set()
    queue: deque = deque()

    for attr in attrs:
        plug = f"{node}.{attr}"
        if cmds.objExists(plug):
            queue.append(plug)

    while queue:
        plug = queue.popleft()
        if plug in visited_plugs:
            continue
        visited_plugs.add(plug)

        srcs = cmds.listConnections(plug, s=True, d=False, plugs=True) or []
        for src in srcs:
            src_node = src.split(".")[0]
            ntype = cmds.nodeType(src_node)
            if ntype.startswith("animCurve"):
                if src_node not in excluded_curves:
                    found_curves.add(src_node)
            elif ntype.startswith("animBlendNode"):
                for in_ch in (
                    "inputA", "inputB",
                    "inputAX", "inputAY", "inputAZ",
                    "inputBX", "inputBY", "inputBZ",
                ):
                    p_ch = f"{src_node}.{in_ch}"
                    if cmds.objExists(p_ch):
                        queue.append(p_ch)
            elif ntype == "unitConversion":
                p_ch = f"{src_node}.input"
                if cmds.objExists(p_ch):
                    queue.append(p_ch)
            elif ntype == "pairBlend":
                # Follow animator key inputs (inTranslate1 / inRotate1) first
                for in_ch in (
                    "inTranslateX1", "inTranslateY1", "inTranslateZ1",
                    "inRotateX1", "inRotateY1", "inRotateZ1",
                ):
                    p_ch = f"{src_node}.{in_ch}"
                    if cmds.objExists(p_ch):
                        queue.append(p_ch)

    times: Set[int] = set()
    for crv in found_curves:
        kt = cmds.keyframe(crv, q=True, time=(start_frame, end_frame), timeChange=True) or []
        for t in kt:
            ti = int(round(t))
            if start_frame <= ti <= end_frame:
                times.add(ti)
    return sorted(times)


def validate_nodes(nodes: ArmRigNodes) -> None:
    """Validate that required scene nodes exist and are distinct transforms/joints."""
    required = [
        ("Shoulder", nodes.shoulder),
        ("Elbow", nodes.elbow),
        ("Wrist", nodes.wrist),
        ("IK Wrist Ctrl", nodes.ik_ctrl),
    ]
    for label, name in required:
        if not name or not cmds.objExists(name):
            raise ValueError(f"{label} 节点不存在或未设置: {name!r}")
        if not cmds.objectType(name, isAType="transform"):
            raise ValueError(f"{label} 不是有效的 Transform/Joint 节点: {name!r}")

    if len({nodes.shoulder, nodes.elbow, nodes.wrist}) < 3:
        raise ValueError("肩、肘、腕必须指定为 3 个不同的关节节点。")

    if nodes.clavicle_ctrl:
        if not cmds.objExists(nodes.clavicle_ctrl):
            raise ValueError(f"锁骨控制器节点不存在: {nodes.clavicle_ctrl!r}")
        if not cmds.objectType(nodes.clavicle_ctrl, isAType="transform"):
            raise ValueError(f"锁骨控制器不是有效的 Transform/Joint 节点: {nodes.clavicle_ctrl!r}")


def get_world_pivot(node: str) -> math_utils.Vec3:
    """Return node world-space rotatePivot position (handles OPM, pivots, mirror)."""
    pos = cmds.xform(node, q=True, ws=True, rp=True)
    return (float(pos[0]), float(pos[1]), float(pos[2]))


def get_matrix_attr(node: str, attr: str) -> om2.MMatrix:
    """Read a matrix attribute via OpenMaya API 2.0 (row-vector MMatrix)."""
    sel = om2.MSelectionList()
    sel.add(f"{node}.{attr}")
    plug = sel.getPlug(0)
    return om2.MFnMatrixData(plug.asMObject()).matrix()


def _strip_translation(mat: om2.MMatrix) -> om2.MMatrix:
    """Return a copy of `mat` with row-vector translation entries zeroed."""
    lin = om2.MMatrix(mat)
    lin[12] = 0.0
    lin[13] = 0.0
    lin[14] = 0.0
    return lin


def _scale_matrix(sx: float, sy: float, sz: float) -> om2.MMatrix:
    m = om2.MMatrix()
    m[0] = sx
    m[5] = sy
    m[10] = sz
    return m


def _is_attr_writable(node: str, attr: str) -> bool:
    """Return True if `node.attr` can receive keys on an Additive AnimLayer."""
    plug = f"{node}.{attr}"
    if not cmds.objExists(plug):
        return False
    if cmds.getAttr(plug, lock=True):
        return False
    if not cmds.getAttr(plug, keyable=True) and not cmds.getAttr(plug, channelBox=True):
        return False
    # Reject attributes driven by non-animCurve/non-animBlend constraints/expressions
    src_nodes = cmds.listConnections(plug, s=True, d=False) or []
    for src in src_nodes:
        ntype = cmds.nodeType(src)
        if not (
            ntype.startswith("animCurve")
            or ntype.startswith("animBlendNode")
            or ntype == "unitConversion"
            or ntype == "pairBlend"
        ):
            return False
    return True


def get_writable_attrs(node: str, attrs: Sequence[str]) -> List[str]:
    return [a for a in attrs if _is_attr_writable(node, a)]


# ---------------------------------------------------------------------------
# Row-vector coordinate space conversions (Maya API 2.0)
# ---------------------------------------------------------------------------

def world_delta_to_local_translate(
    delta_world: math_utils.Vec3,
    parent_world_mat: om2.MMatrix,
) -> Tuple[float, float, float]:
    """Convert a world-space translation delta to controller local space.

    Uses Maya API 2.0 row-vector convention:
        delta_local = MVector(delta_world) * parent_world_mat.inverse()

    Note:
    - `MVector * MMatrix` ignores the translation row automatically.
    - `ctrl.parentMatrix[0]` in Maya already includes `ctrl.offsetParentMatrix * parent.worldMatrix[0]`.
    """
    dv = om2.MVector(delta_world[0], delta_world[1], delta_world[2])
    local_v = dv * parent_world_mat.inverse()
    return (float(local_v.x), float(local_v.y), float(local_v.z))


def world_quat_to_local_euler_delta(
    q_world_xyzw: math_utils.Quat,
    node_world_mat: om2.MMatrix,
    base_euler_deg: Tuple[float, float, float],
    rotate_order: int,
    local_scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotate_axis_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    unlocked_mask: Tuple[bool, bool, bool] = (True, True, True),
    prev_delta_deg: Optional[Tuple[float, float, float]] = None,
) -> Tuple[Tuple[float, float, float], om2.MMatrix]:
    """Convert an extrinsic world-space rotation quaternion to local Additive Euler delta.

    Maya row-vector chain (exact for both Transforms with offsetParentMatrix and
    Joints with jointOrient / segmentScaleCompensate, including negative-scale mirrors):
        M_world_lin = S * R_axis * R_base * M_post
        M_post      = (S * R_axis * R_base)^-1 * M_world_lin
        R_delta_loc = M_post * R_delta_world * M_post^-1
        R_target    = R_base * R_delta_loc

    Because Maya Additive AnimLayers with `rotationAccumulationMode = 0` (By Component)
    evaluate `R_out_euler = R_base_euler + R_layer_euler` in the node's `rotateOrder`,
    the exact additive delta is `e_target - e_base` (with closestSolution unwrapping).

    Returns:
        (delta_euler_deg, achieved_world_rot_matrix)
        where `achieved_world_rot_matrix` accounts for any locked rotation axis so
        callers can compute the exact resulting shoulder position.
    """
    e_base = om2.MEulerRotation(
        math.radians(base_euler_deg[0]),
        math.radians(base_euler_deg[1]),
        math.radians(base_euler_deg[2]),
        rotate_order,
    )
    r_base = e_base.asMatrix()

    # Handle non-zero local scale & rotateAxis safely
    sx = local_scale[0] if abs(local_scale[0]) > 1e-6 else 1.0
    sy = local_scale[1] if abs(local_scale[1]) > 1e-6 else 1.0
    sz = local_scale[2] if abs(local_scale[2]) > 1e-6 else 1.0
    s_mat = _scale_matrix(sx, sy, sz)

    r_axis = om2.MEulerRotation(
        math.radians(rotate_axis_deg[0]),
        math.radians(rotate_axis_deg[1]),
        math.radians(rotate_axis_deg[2]),
        om2.MEulerRotation.kXYZ,
    ).asMatrix()

    m_w_lin = _strip_translation(node_world_mat)
    pre_mat = s_mat * r_axis * r_base
    m_post = pre_mat.inverse() * m_w_lin

    q_dw = om2.MQuaternion(
        q_world_xyzw[0], q_world_xyzw[1], q_world_xyzw[2], q_world_xyzw[3]
    )
    r_dw = q_dw.asMatrix()

    # Similarity transform maps world delta rotation into local rotation space
    # (works identically even when det(m_post) < 0 on mirrored negative-scale rigs).
    r_delta_local = m_post * r_dw * m_post.inverse()
    r_target_local = r_base * r_delta_local

    tm_target = om2.MTransformationMatrix(r_target_local)
    e_target = tm_target.rotation(asQuaternion=False)
    e_target.reorderIt(rotate_order)
    # Pick closest equivalent Euler branch to base rotation (no gimbal flip / +/-360 jump)
    e_target = e_target.closestSolution(e_base)

    dx = math.degrees(e_target.x - e_base.x) if unlocked_mask[0] else 0.0
    dy = math.degrees(e_target.y - e_base.y) if unlocked_mask[1] else 0.0
    dz = math.degrees(e_target.z - e_base.z) if unlocked_mask[2] else 0.0

    # Unwrap consecutive delta frames against previous frame to avoid +/-360 deg spikes
    if prev_delta_deg is not None:
        dx = _unwrap_deg(dx, prev_delta_deg[0])
        dy = _unwrap_deg(dy, prev_delta_deg[1])
        dz = _unwrap_deg(dz, prev_delta_deg[2])

    # Compute exact achieved world rotation (identical to r_dw if all 3 axes unlocked)
    if all(unlocked_mask):
        achieved_r_dw = r_dw
    else:
        e_achieved = om2.MEulerRotation(
            e_base.x + math.radians(dx),
            e_base.y + math.radians(dy),
            e_base.z + math.radians(dz),
            rotate_order,
        )
        r_achieved_local = e_achieved.asMatrix()
        # World rotation effect on descendants: M_w_lin^-1 * (S * R_axis * R_ach * M_post)
        # = M_post^-1 * R_base^-1 * R_ach * M_post
        achieved_r_dw = m_post.inverse() * r_base.inverse() * r_achieved_local * m_post

    return (dx, dy, dz), achieved_r_dw


def _unwrap_deg(angle: float, ref: float) -> float:
    while angle - ref > 180.0:
        angle -= 360.0
    while angle - ref < -180.0:
        angle += 360.0
    return angle


# ---------------------------------------------------------------------------
# Baseline animation sampling
# ---------------------------------------------------------------------------

def sample_arm_animation(
    nodes: ArmRigNodes,
    start_frame: int,
    end_frame: int,
    exclude_layer: Optional[str] = DEFAULT_LAYER_NAME,
    pause_undo: bool = True,
) -> SampledArmData:
    """Sample clean baseline world transforms across [start_frame, end_frame].

    If `exclude_layer` exists, it is temporarily muted during sampling so re-running
    Apply with tweaked parameters never accumulates deltas on top of previous results.
    """
    validate_nodes(nodes)
    start_f = int(round(start_frame))
    end_f = int(round(end_frame))
    if end_f < start_f:
        raise ValueError(f"结束帧 ({end_f}) 不能小于起始帧 ({start_f})。")

    frames = list(range(start_f, end_f + 1))
    shoulder_pos: List[math_utils.Vec3] = []
    elbow_pos: List[math_utils.Vec3] = []
    wrist_pos: List[math_utils.Vec3] = []
    ik_ctrl_pos: List[math_utils.Vec3] = []
    ik_ctrl_world_mats: List[om2.MMatrix] = []
    ik_ctrl_parent_mats: List[om2.MMatrix] = []

    use_clav = bool(nodes.clavicle_ctrl)
    clav_pos: Optional[List[math_utils.Vec3]] = [] if use_clav else None
    clav_wmats: Optional[List[om2.MMatrix]] = [] if use_clav else None
    clav_base_r: Optional[List[Tuple[float, float, float]]] = [] if use_clav else None
    clav_scales: Optional[List[Tuple[float, float, float]]] = [] if use_clav else None
    clav_ra: Optional[List[Tuple[float, float, float]]] = [] if use_clav else None
    clav_ro = int(cmds.getAttr(f"{nodes.clavicle_ctrl}.rotateOrder")) if use_clav else 0

    with preserve_scene_state(layer_to_mute=exclude_layer, pause_undo=pause_undo):
        for f in frames:
            cmds.currentTime(f, edit=True)
            shoulder_pos.append(get_world_pivot(nodes.shoulder))
            elbow_pos.append(get_world_pivot(nodes.elbow))
            wrist_pos.append(get_world_pivot(nodes.wrist))
            ik_ctrl_pos.append(get_world_pivot(nodes.ik_ctrl))
            ik_ctrl_world_mats.append(get_matrix_attr(nodes.ik_ctrl, "worldMatrix[0]"))
            # Note: parentMatrix[0] in Maya already equals offsetParentMatrix * parent.worldMatrix[0]
            ik_ctrl_parent_mats.append(get_matrix_attr(nodes.ik_ctrl, "parentMatrix[0]"))

            if use_clav and nodes.clavicle_ctrl:
                assert clav_pos is not None
                assert clav_wmats is not None
                assert clav_base_r is not None
                assert clav_scales is not None
                assert clav_ra is not None
                clav_pos.append(get_world_pivot(nodes.clavicle_ctrl))
                clav_wmats.append(get_matrix_attr(nodes.clavicle_ctrl, "worldMatrix[0]"))
                r_val = cmds.getAttr(f"{nodes.clavicle_ctrl}.rotate")[0]
                s_val = cmds.getAttr(f"{nodes.clavicle_ctrl}.scale")[0]
                ra_val = cmds.getAttr(f"{nodes.clavicle_ctrl}.rotateAxis")[0]
                clav_base_r.append((float(r_val[0]), float(r_val[1]), float(r_val[2])))
                clav_scales.append((float(s_val[0]), float(s_val[1]), float(s_val[2])))
                clav_ra.append((float(ra_val[0]), float(ra_val[1]), float(ra_val[2])))

    # Auto-calibrate constant local offset between IK controller and wrist joint
    # using the most clearly bent (non-overstretched) frame and rest bone length.
    l1 = math_utils.robust_rest_bone_length([math_utils.vec_dist(s, e) for s, e in zip(shoulder_pos, elbow_pos)])
    l2 = math_utils.robust_rest_bone_length([math_utils.vec_dist(e, w) for e, w in zip(elbow_pos, wrist_pos)])
    max_len = l1 + l2

    best_idx = 0
    best_joint_dist = float("inf")
    for idx, (sh, wr) in enumerate(zip(shoulder_pos, wrist_pos)):
        d = math_utils.vec_dist(sh, wr)
        if d < best_joint_dist:
            best_joint_dist = d
            best_idx = idx

    effector_offset_local = (0.0, 0.0, 0.0)
    if max_len > math_utils.EPS and best_joint_dist < 0.985 * max_len:
        # Express wrist joint world point in IK controller's local frame at most-bent frame
        w_pt = om2.MPoint(*wrist_pos[best_idx])
        c_pt = om2.MPoint(*ik_ctrl_pos[best_idx])
        if (w_pt - c_pt).length() > 1e-4:
            local_pt = w_pt * ik_ctrl_world_mats[best_idx].inverse()
            effector_offset_local = (float(local_pt.x), float(local_pt.y), float(local_pt.z))

    if math_utils.vec_len(effector_offset_local) > 1e-4:
        off_pt = om2.MPoint(*effector_offset_local)
        target_pos: List[math_utils.Vec3] = []
        for mat in ik_ctrl_world_mats:
            p = off_pt * mat
            target_pos.append((float(p.x), float(p.y), float(p.z)))
    else:
        target_pos = list(ik_ctrl_pos)

    return SampledArmData(
        frames=frames,
        shoulder_positions=shoulder_pos,
        elbow_positions=elbow_pos,
        wrist_positions=wrist_pos,
        target_positions=target_pos,
        ik_ctrl_parent_mats=ik_ctrl_parent_mats,
        clavicle_positions=clav_pos,
        clavicle_world_mats=clav_wmats,
        clavicle_base_eulers_deg=clav_base_r,
        clavicle_scales=clav_scales,
        clavicle_rotate_axes_deg=clav_ra,
        clavicle_rotate_order=clav_ro,
        effector_local_offset=effector_offset_local,
    )


# ---------------------------------------------------------------------------
# Additive AnimLayer management
# ---------------------------------------------------------------------------

def layer_exists(layer_name: str) -> bool:
    return bool(layer_name and cmds.objExists(layer_name) and cmds.nodeType(layer_name) == "animLayer")


def is_layer_muted(layer_name: str) -> bool:
    if not layer_exists(layer_name):
        return False
    return bool(cmds.animLayer(layer_name, q=True, mute=True))


def toggle_layer_mute(layer_name: str) -> bool:
    """Toggle mute on an existing AnimLayer inside an Undo chunk; return new mute state."""
    if not layer_exists(layer_name):
        raise ValueError(f"动画层不存在: {layer_name!r}")
    new_mute = not is_layer_muted(layer_name)
    with undo_chunk("IK_Elbow_Smoother_ToggleMute"):
        cmds.animLayer(layer_name, e=True, mute=new_mute)
    return new_mute


def get_layer_weight(layer_name: str) -> float:
    if not layer_exists(layer_name):
        return 1.0
    return float(cmds.getAttr(f"{layer_name}.weight"))


def set_layer_weight(layer_name: str, weight: float, undoable: bool = True) -> None:
    if not layer_exists(layer_name):
        return
    w = math_utils.clamp(float(weight), 0.0, 1.0)
    if undoable:
        with undo_chunk("IK_Elbow_Smoother_SetWeight"):
            cmds.setAttr(f"{layer_name}.weight", w)
    else:
        with suspend_undo():
            cmds.setAttr(f"{layer_name}.weight", w)


def delete_layer(layer_name: str) -> bool:
    """Delete an AnimLayer cleanly inside one Undo step."""
    if not layer_exists(layer_name):
        return False
    with undo_chunk("IK_Elbow_Smoother_DeleteLayer"):
        cmds.delete(layer_name)
    return True


def _ensure_additive_layer(layer_name: str) -> str:
    """Create (or reuse) an Additive AnimLayer configured in By-Component rotation mode."""
    if not layer_exists(layer_name):
        # Maya automatically creates BaseAnimation root when the first layer is added.
        layer_name = cmds.animLayer(layer_name, override=False)
    else:
        cmds.animLayer(layer_name, e=True, override=False)
    # rotationAccumulationMode = 0 (By Component) guarantees exact Euler additive math
    # across all 6 rotateOrders, jointOrient, offsetParentMatrix, and mirrored scales.
    cmds.setAttr(f"{layer_name}.rotationAccumulationMode", 0)
    cmds.animLayer(layer_name, e=True, mute=False)
    return layer_name


def _trace_blend_destination_plug(blend_node: str, output_attr: str = "output") -> Optional[str]:
    """Trace downstream through stacked animBlendNode chains to find final `node.attr`."""
    visited = set()
    queue = [f"{blend_node}.{output_attr}"]
    while queue:
        src_plug = queue.pop(0)
        if src_plug in visited:
            continue
        visited.add(src_plug)
        dests = cmds.listConnections(src_plug, s=False, d=True, plugs=True) or []
        for dst in dests:
            dst_node = dst.split(".")[0]
            ntype = cmds.nodeType(dst_node)
            if ntype.startswith("animBlendNode"):
                # Follow matching component or generic output through stacked layers
                if output_attr.startswith("output") and cmds.attributeQuery(output_attr, node=dst_node, exists=True):
                    queue.append(f"{dst_node}.{output_attr}")
                elif cmds.attributeQuery("output", node=dst_node, exists=True):
                    queue.append(f"{dst_node}.output")
            elif ntype == "unitConversion":
                queue.append(f"{dst_node}.output")
            else:
                return dst
    return None


def _short_to_long_node(node: str) -> str:
    found = cmds.ls(node, long=True) or []
    return found[0] if found else node


def _find_layer_anim_curves(
    layer_name: str,
    node: str,
    attrs: Sequence[str],
) -> Dict[str, str]:
    """Locate the exact `animCurve` driving `inputB` on `layer_name` for each `node.attr`."""
    target_long = _short_to_long_node(node)
    wanted = set(attrs)
    found: Dict[str, str] = {}

    blend_nodes = cmds.animLayer(layer_name, q=True, blendNodes=True) or []
    for bn in blend_nodes:
        ntype = cmds.nodeType(bn)
        if ntype == "animBlendNodeAdditiveRotation":
            for out_ch, in_ch, attr_name in zip(
                ("outputX", "outputY", "outputZ"),
                _ROT_BLEND_INPUTS,
                _ROTATE_ATTRS,
            ):
                if attr_name not in wanted:
                    continue
                dst = _trace_blend_destination_plug(bn, out_ch)
                if not dst:
                    # Fallback: check compound .output -> node.rotate
                    dst_comp = _trace_blend_destination_plug(bn, "output")
                    if dst_comp and _short_to_long_node(dst_comp.split(".")[0]) == target_long:
                        dst = f"{dst_comp.split('.')[0]}.{attr_name}"
                if not dst:
                    continue
                dst_node, dst_attr = dst.split(".", 1)
                if _short_to_long_node(dst_node) == target_long and dst_attr == attr_name:
                    src = cmds.listConnections(f"{bn}.{in_ch}", s=True, d=False, type="animCurve") or []
                    if src:
                        found[attr_name] = src[0]
        else:
            dst = _trace_blend_destination_plug(bn, "output")
            if not dst:
                continue
            dst_node, dst_attr = dst.split(".", 1)
            if _short_to_long_node(dst_node) == target_long and dst_attr in wanted:
                src = cmds.listConnections(f"{bn}.inputB", s=True, d=False, type="animCurve") or []
                if src:
                    found[dst_attr] = src[0]

    return found


def _merge_preferred_frames(
    existing_keys: Sequence[int],
    protected_frames: Sequence[int],
    start_f: int,
    end_f: int,
) -> List[int]:
    """Merge existing animator keys and user protected frames within [start_f, end_f]."""
    merged = {int(f) for f in existing_keys if start_f <= int(f) <= end_f}
    for f in protected_frames:
        fi = int(f)
        if start_f <= fi <= end_f:
            merged.add(fi)
    return sorted(merged)


def _write_fitted_delta_curves(
    layer_name: str,
    node: str,
    attrs: Sequence[str],
    frames: Sequence[int],
    dense_values_per_attr: Dict[str, Sequence[float]],
    key_mode: str = "sparse_adaptive",
    tolerance: float = 0.08,
    preferred_frames: Optional[Sequence[int]] = None,
    prefer_existing: bool = True,
    lock_boundaries: bool = True,
    range_start: Optional[int] = None,
    range_end: Optional[int] = None,
    loop_mode: bool = False,
) -> Tuple[List[str], Optional[math_utils.SparseCurveFit]]:
    """Add `attrs` to `layer_name` and write sparse-fitted (or dense) delta curves cleanly.

    Preserves all keyframes strictly OUTSIDE `[range_start, range_end]` so multi-segment
    edits on the same arm/layer never overwrite earlier segments. Handles both degree and
    radian Maya angular units when converting tangent slopes to `inAngle`/`outAngle`.
    """
    writable = get_writable_attrs(node, attrs)
    skipped = [a for a in attrs if a not in writable]
    if skipped:
        _zero_node_layer_curves(layer_name, node, skipped)
    if not writable or not frames:
        return [], None

    active_attrs = [a for a in writable if a in dense_values_per_attr]
    if not active_attrs:
        return [], None

    fit = math_utils.fit_sparse_hermite_vector_curve(
        frames=frames,
        channels=[dense_values_per_attr[a] for a in active_attrs],
        tolerance=tolerance,
        mode=key_mode,
        preferred_frames=preferred_frames,
        prefer_existing=prefer_existing,
        lock_boundaries=lock_boundaries,
    )
    if not fit.key_frames:
        return [], fit

    r_start = int(frames[0]) if range_start is None else int(round(range_start))
    r_end = int(frames[-1]) if range_end is None else int(round(range_end))
    new_time_set = {int(round(t)) for t in fit.key_frames}
    use_rad_tangents = (cmds.currentUnit(q=True, angle=True) == "rad")

    for attr in active_attrs:
        cmds.animLayer(layer_name, e=True, attribute=f"{node}.{attr}")

    first_f = fit.key_frames[0]
    last_f = fit.key_frames[-1]
    cmds.setKeyframe(node, attribute=active_attrs, time=first_f, animLayer=layer_name)
    curve_map = _find_layer_anim_curves(layer_name, node, active_attrs)

    use_custom_tangents = (key_mode != "every_frame") and (len(fit.key_frames) >= 2)
    written: List[str] = []

    for ch_idx, attr in enumerate(active_attrs):
        crv = curve_map.get(attr)
        if not crv:
            continue
        vals = fit.values_per_channel[ch_idx]
        in_angs = fit.in_angles_per_channel[ch_idx]
        out_angs = fit.out_angles_per_channel[ch_idx]
        locks = fit.locks_per_channel[ch_idx]

        existing_times = cmds.keyframe(crv, q=True, timeChange=True) or []
        has_before = any(t < r_start - 1e-3 for t in existing_times)
        has_after = any(t > r_end + 1e-3 for t in existing_times)

        # Write ALL new keyframes FIRST so Maya never auto-deletes `crv` during cleanup
        for f, v in zip(fit.key_frames, vals):
            cmds.setKeyframe(
                crv,
                time=(f, f),
                value=float(v),
                inTangentType="auto",
                outTangentType="auto",
            )

        # Cut ONLY stale keys strictly INSIDE [r_start, r_end] that are not in new_time_set.
        # Keys strictly outside [r_start, r_end] and their tangents remain 100% untouched.
        stale_in_range = [
            t for t in existing_times
            if (r_start - 1e-3 <= t <= r_end + 1e-3) and (int(round(t)) not in new_time_set)
        ]
        for st in stale_in_range:
            cmds.cutKey(crv, time=(st - 1e-3, st + 1e-3), clear=True)

        if use_custom_tangents:
            cmds.keyTangent(crv, e=True, weightedTangents=False)
            loop_seam_ang: Optional[float] = None
            if loop_mode and len(fit.key_frames) >= 2 and abs(vals[0] - vals[-1]) <= 1e-4:
                loop_seam_ang = 0.5 * (float(out_angs[0]) + float(in_angs[-1]))
            for idx_k, (f, ia, oa, lk) in enumerate(zip(fit.key_frames, in_angs, out_angs, locks)):
                ia_deg = float(ia)
                oa_deg = float(oa)
                lk_flag = bool(lk)

                if loop_seam_ang is not None and (idx_k == 0 or idx_k == len(fit.key_frames) - 1):
                    ia_deg = loop_seam_ang
                    oa_deg = loop_seam_ang
                    lk_flag = True
                # Flatten outer tangent handles at zero-locked boundaries so adjacent segments
                # outside [r_start, r_end] never suffer Hermite overshoot/bulge.
                elif not loop_mode and lock_boundaries:
                    if idx_k == 0 and abs(vals[0]) <= 1e-6 and (has_before or abs(ia_deg) > 1e-4):
                        if abs(oa_deg) > 1e-4:
                            ia_deg = 0.0
                            lk_flag = False
                    if idx_k == len(fit.key_frames) - 1 and abs(vals[-1]) <= 1e-6 and (has_after or abs(oa_deg) > 1e-4):
                        if abs(ia_deg) > 1e-4:
                            oa_deg = 0.0
                            lk_flag = False

                ia_val = math.radians(ia_deg) if use_rad_tangents else ia_deg
                oa_val = math.radians(oa_deg) if use_rad_tangents else oa_deg
                cmds.keyTangent(
                    crv,
                    e=True,
                    time=(f, f),
                    lock=False,
                    inAngle=ia_val,
                    outAngle=oa_val,
                )
                if lk_flag:
                    cmds.keyTangent(crv, e=True, time=(f, f), lock=True)
        elif not loop_mode and lock_boundaries:
            # Even in every_frame mode, flatten outer handles toward outside segments if 0.0
            if abs(vals[0]) <= 1e-6 and has_before:
                cmds.keyTangent(crv, e=True, time=(first_f, first_f), lock=False, inAngle=0.0)
            if abs(vals[-1]) <= 1e-6 and has_after:
                cmds.keyTangent(crv, e=True, time=(last_f, last_f), lock=False, outAngle=0.0)

        written.append(attr)

    return written, fit


def _clear_stale_clavicle_curves(
    layer_name: str,
    shoulder: str,
    ik_ctrl: str,
    explicit_clav: Optional[str] = None,
) -> None:
    """Zero clavicle rotation curves belonging to THIS arm on `layer_name` (never touches opposite arm)."""
    if not layer_exists(layer_name):
        return
    if explicit_clav and cmds.objExists(explicit_clav):
        _zero_node_layer_curves(layer_name, explicit_clav, _ROTATE_ATTRS)
        return

    # Fallback: match upstream clavicle node via topology OR same-namespace+same-side clavicle name
    arm_ns = _extract_namespace(ik_ctrl or shoulder)
    arm_side = _extract_side_token(ik_ctrl or shoulder) or _extract_side_token(shoulder)
    blend_nodes = cmds.animLayer(layer_name, q=True, blendNodes=True) or []
    matched_nodes: Set[str] = set()
    for bn in blend_nodes:
        if cmds.nodeType(bn) != "animBlendNodeAdditiveRotation":
            continue
        dst = _trace_blend_destination_plug(bn, "outputX") or _trace_blend_destination_plug(bn, "output")
        if not dst:
            continue
        dst_node = dst.split(".")[0]
        leaf = _short_name(dst_node).split(":")[-1].lower()
        if not any(k in leaf for k in ("clav", "collar", "scap")):
            continue
        if _extract_namespace(dst_node) != arm_ns:
            continue
        dst_side = _extract_side_token(dst_node)
        if arm_side and dst_side and dst_side != arm_side:
            continue
        matched_nodes.add(dst_node)
    for node in matched_nodes:
        _zero_node_layer_curves(layer_name, node, _ROTATE_ATTRS)


def _zero_node_layer_curves(layer_name: str, node: str, attrs: Sequence[str]) -> None:
    """Clear any existing keys on `layer_name` for `node.attrs` and reset blend input to 0."""
    old_curves = _find_layer_anim_curves(layer_name, node, attrs)
    for crv in old_curves.values():
        dst_plugs = cmds.listConnections(f"{crv}.output", s=False, d=True, plugs=True) or []
        if cmds.objExists(crv) and cmds.keyframe(crv, q=True, keyframeCount=True):
            cmds.cutKey(crv, clear=True)
        for dst in dst_plugs:
            if cmds.objExists(dst) and not cmds.listConnections(dst, s=True, d=False):
                cmds.setAttr(dst, 0.0)


# ---------------------------------------------------------------------------
# High-level Analysis, Apply, and Bake/Merge entry points
# ---------------------------------------------------------------------------

def analyze_arm_animation(
    nodes: ArmRigNodes,
    start_frame: int,
    end_frame: int,
    params: math_utils.SmoothParams,
    layer_name: str = DEFAULT_LAYER_NAME,
) -> math_utils.SequenceSolveResult:
    """Read-only diagnostic analysis (does NOT modify scene or Undo stack)."""
    sampled = sample_arm_animation(
        nodes=nodes,
        start_frame=start_frame,
        end_frame=end_frame,
        exclude_layer=layer_name,
        pause_undo=True,
    )
    return math_utils.solve_elbow_smoothing_sequence(
        shoulder_positions=sampled.shoulder_positions,
        elbow_positions=sampled.elbow_positions,
        wrist_positions=sampled.wrist_positions,
        target_positions=sampled.target_positions,
        params=params,
        clavicle_positions=sampled.clavicle_positions,
        frames=sampled.frames,
    )


def apply_elbow_smoothing(
    nodes: ArmRigNodes,
    start_frame: int,
    end_frame: int,
    params: math_utils.SmoothParams,
    layer_name: str = DEFAULT_LAYER_NAME,
    clear_stretch_attrs: Optional[Sequence[str]] = None,
    clear_clavicle_ctrl: Optional[str] = None,
    resample_shoulder: bool = True,
) -> ApplySummary:
    """Solve & apply IK elbow smoothing non-destructively to an Additive AnimLayer.

    - Samples clean baseline (excluding `layer_name` if it already exists).
    - Runs pure-math solver (Soft-Knee + Zero-Phase Gaussian + Clavicle Swing + IK Residual).
    - Honors `params.write_clavicle` and `params.write_ik_translate` independently so
      clavicle-only, IK-only, and combined modes work cleanly on the same layer.
    - Converts world deltas to exact local space (row-vector API 2.0) honoring
      offsetParentMatrix, jointOrient, rotateOrder, negative-scale mirrors, and locked axes.
    - Writes keys in one atomic Ctrl+Z Undo chunk.
    """
    # Step 1: Read clean baseline without polluting Undo
    sampled = sample_arm_animation(
        nodes=nodes,
        start_frame=start_frame,
        end_frame=end_frame,
        exclude_layer=layer_name,
        pause_undo=True,
    )

    # Step 2: Pure-math solve
    solve_res = math_utils.solve_elbow_smoothing_sequence(
        shoulder_positions=sampled.shoulder_positions,
        elbow_positions=sampled.elbow_positions,
        wrist_positions=sampled.wrist_positions,
        target_positions=sampled.target_positions,
        params=params,
        clavicle_positions=sampled.clavicle_positions,
        frames=sampled.frames,
    )

    n = len(sampled.frames)
    has_clav = bool(
        params.write_clavicle
        and nodes.clavicle_ctrl
        and sampled.clavicle_positions is not None
        and sampled.clavicle_world_mats is not None
        and sampled.clavicle_base_eulers_deg is not None
        and sampled.clavicle_scales is not None
        and sampled.clavicle_rotate_axes_deg is not None
        and params.clavicle_share > 1e-6
        and params.max_clavicle_angle_deg > 1e-6
    )

    clav_rx: List[float] = []
    clav_ry: List[float] = []
    clav_rz: List[float] = []
    ik_tx: List[float] = []
    ik_ty: List[float] = []
    ik_tz: List[float] = []

    clav_unlocked_attrs = get_writable_attrs(nodes.clavicle_ctrl, _ROTATE_ATTRS) if has_clav and nodes.clavicle_ctrl else []
    clav_mask = (
        "rotateX" in clav_unlocked_attrs,
        "rotateY" in clav_unlocked_attrs,
        "rotateZ" in clav_unlocked_attrs,
    )
    use_clav_write = has_clav and any(clav_mask)

    prev_clav_delta: Optional[Tuple[float, float, float]] = None

    for i in range(n):
        p_sh_after = sampled.shoulder_positions[i]

        if use_clav_write:
            assert sampled.clavicle_positions is not None
            assert sampled.clavicle_world_mats is not None
            assert sampled.clavicle_base_eulers_deg is not None
            assert sampled.clavicle_scales is not None
            assert sampled.clavicle_rotate_axes_deg is not None

            delta_deg, achieved_r_dw = world_quat_to_local_euler_delta(
                q_world_xyzw=solve_res.clavicle_world_quats[i],
                node_world_mat=sampled.clavicle_world_mats[i],
                base_euler_deg=sampled.clavicle_base_eulers_deg[i],
                rotate_order=sampled.clavicle_rotate_order,
                local_scale=sampled.clavicle_scales[i],
                rotate_axis_deg=sampled.clavicle_rotate_axes_deg[i],
                unlocked_mask=clav_mask,
                prev_delta_deg=prev_clav_delta,
            )
            prev_clav_delta = delta_deg
            clav_rx.append(delta_deg[0])
            clav_ry.append(delta_deg[1])
            clav_rz.append(delta_deg[2])

            if all(clav_mask):
                p_sh_after = solve_res.predicted_shoulder_positions[i]
            else:
                # Recompute exact achieved shoulder world position when some clavicle axis is locked
                p_c = sampled.clavicle_positions[i]
                v0 = om2.MVector(
                    sampled.shoulder_positions[i][0] - p_c[0],
                    sampled.shoulder_positions[i][1] - p_c[1],
                    sampled.shoulder_positions[i][2] - p_c[2],
                )
                v_rot = v0 * achieved_r_dw
                p_sh_after = (p_c[0] + float(v_rot.x), p_c[1] + float(v_rot.y), p_c[2] + float(v_rot.z))

        if params.write_ik_translate:
            if use_clav_write and all(clav_mask):
                delta_ik_world = solve_res.ik_world_deltas[i]
            else:
                delta_ik_world = math_utils.compute_ik_residual_delta(
                    p_sh_after,
                    sampled.target_positions[i],
                    solve_res.target_distances[i],
                )
            lx, ly, lz = world_delta_to_local_translate(
                delta_ik_world,
                sampled.ik_ctrl_parent_mats[i],
            )
            ik_tx.append(lx)
            ik_ty.append(ly)
            ik_tz.append(lz)

    # Collect animator's existing keyframe timestamps BEFORE modifying target layer
    ik_existing_keys = (
        _merge_preferred_frames(
            collect_existing_key_frames(
                nodes.ik_ctrl, _TRANSLATE_ATTRS, sampled.frames[0], sampled.frames[-1], exclude_layer=layer_name
            ),
            params.protected_frames,
            sampled.frames[0],
            sampled.frames[-1],
        )
        if params.write_ik_translate
        else []
    )
    clav_existing_keys = (
        _merge_preferred_frames(
            collect_existing_key_frames(
                nodes.clavicle_ctrl, _ROTATE_ATTRS, sampled.frames[0], sampled.frames[-1], exclude_layer=layer_name
            ),
            params.protected_frames,
            sampled.frames[0],
            sampled.frames[-1],
        )
        if use_clav_write and nodes.clavicle_ctrl
        else []
    )
    eff_lock_bounds = bool(params.lock_boundary_frames and not params.loop_mode)

    # Step 3: Atomic Undo-protected write to Additive AnimLayer (sparse or dense)
    orig_time = cmds.currentTime(q=True)
    ik_fit: Optional[math_utils.SparseCurveFit] = None
    clav_fit: Optional[math_utils.SparseCurveFit] = None

    with undo_chunk("IK_Elbow_Smoother_Apply"):
        target_layer = _ensure_additive_layer(layer_name)

        # Clear stale stretch curves from previous Stretch-mode runs on this same layer
        if clear_stretch_attrs:
            _zero_node_layer_curves(target_layer, nodes.ik_ctrl, clear_stretch_attrs)

        keyed_clav: List[str] = []
        if use_clav_write and nodes.clavicle_ctrl:
            keyed_clav, clav_fit = _write_fitted_delta_curves(
                layer_name=target_layer,
                node=nodes.clavicle_ctrl,
                attrs=_ROTATE_ATTRS,
                frames=sampled.frames,
                dense_values_per_attr={
                    "rotateX": clav_rx,
                    "rotateY": clav_ry,
                    "rotateZ": clav_rz,
                },
                key_mode=params.key_mode,
                tolerance=params.sparse_rot_tol,
                preferred_frames=clav_existing_keys,
                prefer_existing=params.prefer_existing_keys,
                lock_boundaries=eff_lock_bounds,
                range_start=sampled.frames[0],
                range_end=sampled.frames[-1],
                loop_mode=params.loop_mode,
            )
            # Two-stage live shoulder re-sample: handles non-FK / damped / IK-driven clavicles
            # inside the exact same undo_chunk so Ctrl+Z stays strictly single-step.
            if params.write_ik_translate and resample_shoulder and keyed_clav:
                cmds.setAttr(f"{target_layer}.weight", 1.0)
                ik_tx, ik_ty, ik_tz = [], [], []
                with preserve_scene_state(layer_to_mute=None, pause_undo=False, fast_eval=True):
                    for i, f in enumerate(sampled.frames):
                        cmds.currentTime(f, edit=True)
                        p_sh_live = get_world_pivot(nodes.shoulder)
                        d_ik_w = math_utils.compute_ik_residual_delta(
                            p_sh_live,
                            sampled.target_positions[i],
                            solve_res.target_distances[i],
                        )
                        lx, ly, lz = world_delta_to_local_translate(d_ik_w, sampled.ik_ctrl_parent_mats[i])
                        ik_tx.append(lx)
                        ik_ty.append(ly)
                        ik_tz.append(lz)
        else:
            _clear_stale_clavicle_curves(
                target_layer, nodes.shoulder, nodes.ik_ctrl, explicit_clav=clear_clavicle_ctrl or nodes.clavicle_ctrl
            )

        keyed_ik: List[str] = []
        if params.write_ik_translate:
            keyed_ik, ik_fit = _write_fitted_delta_curves(
                layer_name=target_layer,
                node=nodes.ik_ctrl,
                attrs=_TRANSLATE_ATTRS,
                frames=sampled.frames,
                dense_values_per_attr={
                    "translateX": ik_tx,
                    "translateY": ik_ty,
                    "translateZ": ik_tz,
                },
                key_mode=params.key_mode,
                tolerance=params.sparse_pos_tol,
                preferred_frames=ik_existing_keys,
                prefer_existing=params.prefer_existing_keys,
                lock_boundaries=eff_lock_bounds,
                range_start=sampled.frames[0],
                range_end=sampled.frames[-1],
                loop_mode=params.loop_mode,
            )
        else:
            # Pure clavicle-rotation mode: zero any stale IK translate curves on this layer
            _zero_node_layer_curves(target_layer, nodes.ik_ctrl, _TRANSLATE_ATTRS)

        cmds.setAttr(f"{target_layer}.weight", math_utils.clamp(params.layer_weight, 0.0, 1.0))
        cmds.currentTime(orig_time, edit=True)

    return ApplySummary(
        layer_name=target_layer,
        frame_start=sampled.frames[0],
        frame_end=sampled.frames[-1],
        solve_result=solve_res,
        keyed_ik_attrs=keyed_ik,
        keyed_clavicle_attrs=keyed_clav,
        key_mode=params.key_mode,
        total_frames=n,
        ik_key_count=len(ik_fit.key_frames) if ik_fit else 0,
        clavicle_key_count=len(clav_fit.key_frames) if clav_fit else 0,
        ik_fit_error=ik_fit.max_fit_error if ik_fit else 0.0,
        clavicle_fit_error=clav_fit.max_fit_error if clav_fit else 0.0,
        used_fallback_ik=bool(ik_fit.used_fallback) if ik_fit else False,
        used_fallback_clavicle=bool(clav_fit.used_fallback) if clav_fit else False,
        fallback_reason_ik=ik_fit.fallback_reason if ik_fit else "",
        fallback_reason_clavicle=clav_fit.fallback_reason if clav_fit else "",
    )


def _find_dest_anim_curve_for_plug(dest_layer: str, plug: str) -> Optional[str]:
    """Locate the animCurve driving `plug` on `dest_layer` (or BaseAnimation/pairBlend)."""
    node, attr = plug.split(".", 1)
    root_layer = cmds.animLayer(q=True, root=True) or "BaseAnimation"
    if dest_layer != root_layer:
        found = _find_layer_anim_curves(dest_layer, node, (attr,))
        return found.get(attr)
    src = cmds.listConnections(plug, s=True, d=False, skipConversionNodes=True) or []
    for s in src:
        if cmds.objectType(s, isAType="animCurve"):
            return s
        if cmds.nodeType(s) == "pairBlend":
            pb_in = "in" + attr[0].upper() + attr[1:] + "1"
            if cmds.attributeQuery(pb_in, node=s, exists=True):
                sub = cmds.listConnections(f"{s}.{pb_in}", s=True, d=False, skipConversionNodes=True) or []
                for sc in sub:
                    if cmds.objectType(sc, isAType="animCurve"):
                        return sc
    return None


def _reduce_baked_curve_in_range(
    crv: str,
    start_f: int,
    end_f: int,
    preferred_frames: Sequence[int],
    tolerance: float,
) -> None:
    """Sparsify a freshly baked animCurve inside [start_f, end_f] while preserving outside keys."""
    frames = list(range(start_f, end_f + 1))
    if len(frames) < 4 or not cmds.objExists(crv):
        return
    vals: List[float] = []
    for f in frames:
        ev = cmds.keyframe(crv, q=True, eval=True, time=(f, f))
        if not ev:
            return
        vals.append(float(ev[0]))

    fit = math_utils.fit_sparse_hermite_vector_curve(
        frames=frames,
        channels=[vals],
        tolerance=tolerance,
        mode="sparse_adaptive",
        preferred_frames=preferred_frames,
        prefer_existing=True,
        lock_boundaries=False,
    )
    if not fit.key_frames or len(fit.key_frames) >= len(frames):
        return

    existing_times = cmds.keyframe(crv, q=True, timeChange=True) or []
    new_time_set = {int(round(t)) for t in fit.key_frames}
    use_rad_tangents = (cmds.currentUnit(q=True, angle=True) == "rad")

    f_vals = fit.values_per_channel[0]
    in_angs = fit.in_angles_per_channel[0]
    out_angs = fit.out_angles_per_channel[0]
    locks = fit.locks_per_channel[0]

    for f, v in zip(fit.key_frames, f_vals):
        cmds.setKeyframe(crv, time=(f, f), value=float(v), inTangentType="auto", outTangentType="auto")

    for st in existing_times:
        if (start_f - 1e-3 <= st <= end_f + 1e-3) and (int(round(st)) not in new_time_set):
            cmds.cutKey(crv, time=(st - 1e-3, st + 1e-3), clear=True)

    if len(fit.key_frames) >= 2:
        cmds.keyTangent(crv, e=True, weightedTangents=False)
        for f, ia, oa, lk in zip(fit.key_frames, in_angs, out_angs, locks):
            ia_v = math.radians(float(ia)) if use_rad_tangents else float(ia)
            oa_v = math.radians(float(oa)) if use_rad_tangents else float(oa)
            cmds.keyTangent(crv, e=True, time=(f, f), lock=False, inAngle=ia_v, outAngle=oa_v)
            if lk:
                cmds.keyTangent(crv, e=True, time=(f, f), lock=True)


def bake_and_merge_layer(
    layer_name: str,
    start_frame: int,
    end_frame: int,
    destination_layer: Optional[str] = None,
    sparse_bake: bool = False,
) -> List[str]:
    """Bake all attributes on `layer_name` into `destination_layer` and delete `layer_name`.

    When `sparse_bake=True`: passes `sparseAnimCurveBake=True` to Maya AND runs an exact
    post-bake sparse Hermite reduction pass preserving the union of BaseAnimation and
    layer keyframes (Maya's `sparseAnimCurveBake` alone still keys every frame, while
    `smart=(1, 0)` drops BaseAnimation keys). Single-step Ctrl+Z stays intact.
    """
    if not layer_exists(layer_name):
        raise ValueError(f"动画层不存在: {layer_name!r}")

    layer_attrs = cmds.animLayer(layer_name, q=True, attribute=True) or []
    if not layer_attrs:
        delete_layer(layer_name)
        return []

    start_f = int(round(start_frame))
    end_f = int(round(end_frame))
    if end_f < start_f:
        raise ValueError(f"结束帧 ({end_f}) 不能小于起始帧 ({start_f})。")

    # Pre-collect union of Base + Layer keyframes before baking when sparse_bake=True
    pref_frames_by_plug: Dict[str, List[int]] = {}
    if sparse_bake:
        for plug in layer_attrs:
            node, attr = plug.split(".", 1)
            base_k = collect_existing_key_frames(node, (attr,), start_f, end_f, exclude_layer=layer_name)
            layer_crv = _find_layer_anim_curves(layer_name, node, (attr,)).get(attr)
            layer_k = (
                [int(round(t)) for t in (cmds.keyframe(layer_crv, q=True, timeChange=True) or []) if start_f <= round(t) <= end_f]
                if layer_crv
                else []
            )
            pref_frames_by_plug[plug] = sorted(set(base_k) | set(layer_k))

    dest = destination_layer or cmds.animLayer(q=True, root=True) or "BaseAnimation"
    orig_time = cmds.currentTime(q=True)
    with undo_chunk("IK_Elbow_Smoother_BakeMerge"):
        cmds.bakeResults(
            layer_attrs,
            time=(start_f, end_f),
            simulation=False,
            sampleBy=1,
            preserveOutsideKeys=True,
            resolveWithoutLayer=[layer_name],
            destinationLayer=dest,
            sparseAnimCurveBake=bool(sparse_bake),
            removeBakedAttributeFromLayer=False,
        )
        cmds.delete(layer_name)
        if sparse_bake:
            for plug in layer_attrs:
                crv = _find_dest_anim_curve_for_plug(dest, plug)
                if not crv:
                    continue
                attr = plug.split(".", 1)[1]
                tol = 0.02 if attr in _ROTATE_ATTRS else 0.01
                _reduce_baked_curve_in_range(crv, start_f, end_f, pref_frames_by_plug.get(plug, []), tol)
        cmds.currentTime(orig_time, edit=True)
    return layer_attrs


# ---------------------------------------------------------------------------
# Pure Stretch Up / Stretch Low Soft-IK Pipeline (Zero IK T/R/S & Zero Joint Edits)
# ---------------------------------------------------------------------------

def validate_stretch_target(target: StretchRigTarget) -> None:
    """Validate nodes and writable custom stretch attribute(s) (dual or single unified channel)."""
    validate_nodes(
        ArmRigNodes(
            shoulder=target.shoulder,
            elbow=target.elbow,
            wrist=target.wrist,
            ik_ctrl=target.ik_ctrl,
            clavicle_ctrl=target.clavicle_ctrl,
        )
    )
    up_attr = (target.stretch_up_attr or "").strip()
    low_attr = (target.stretch_low_attr or "").strip()
    if not up_attr and not low_attr:
        raise ValueError("请至少指定 1 个拉伸属性（如 stretch_up / stretch_low 或单通道 armLength）。")

    checks = []
    if target.is_single_attr:
        checks.append(("拉伸属性", target.primary_attr))
    else:
        checks.append(("上臂拉伸属性", up_attr))
        checks.append(("下臂拉伸属性", low_attr))

    for label, attr in checks:
        plug = f"{target.ik_ctrl}.{attr}"
        if not cmds.objExists(plug):
            raise ValueError(f"控制器 {target.ik_ctrl} 上不存在 {label}: {attr!r}")
        if not _is_attr_writable(target.ik_ctrl, attr):
            raise ValueError(f"{label} {plug} 被锁定或不可 K 帧，无法写入叠加层。")


def calibrate_stretch_attr_gains(
    target: StretchRigTarget,
    cal_frame: int,
    exclude_layer: Optional[str] = DEFAULT_LAYER_NAME,
    fallback_cal_frame: Optional[int] = None,
) -> Tuple[float, float]:
    """Empirically calibrate exact cm/unit sensitivity with zero scene/Undo trace.

    - Dual-channel mode: calibrates `stretch_up` on (shoulder->elbow) and `stretch_low` on (elbow->wrist).
    - Single-channel mode: calibrates the unified attribute on TOTAL arm length `(L1 + L2)`.
    - If `cal_frame` yields zero response (e.g. Auto-Stretch rigs active only when extended),
      retries once at `fallback_cal_frame`. Raises `ValueError` instead of silently returning 1.0.
    """
    def _measure_gain_on_frame(attr: str, joint_pairs: Sequence[Tuple[str, str]], frame: int) -> Optional[float]:
        plug = f"{target.ik_ctrl}.{attr}"
        cmds.currentTime(frame, edit=True)
        base_val = float(cmds.getAttr(plug))
        base_len = sum(math_utils.vec_dist(get_world_pivot(a), get_world_pivot(b)) for a, b in joint_pairs)

        has_max = cmds.attributeQuery(attr, node=target.ik_ctrl, maxExists=True)
        max_lim = cmds.attributeQuery(attr, node=target.ik_ctrl, maximum=True)[0] if has_max else None
        has_min = cmds.attributeQuery(attr, node=target.ik_ctrl, minExists=True)
        min_lim = cmds.attributeQuery(attr, node=target.ik_ctrl, minimum=True)[0] if has_min else None

        for eps in (0.1, 0.5, 1.0):
            test_eps = eps
            if max_lim is not None and base_val + test_eps > max_lim:
                cand_neg = -eps
                if min_lim is not None and base_val + cand_neg < min_lim:
                    up_room = max_lim - base_val
                    dn_room = base_val - min_lim
                    test_eps = up_room if up_room >= dn_room else -dn_room
                else:
                    test_eps = cand_neg
            elif min_lim is not None and base_val + test_eps < min_lim:
                test_eps = min_lim - base_val
            if abs(test_eps) <= 1e-6:
                continue
            cmds.setAttr(plug, base_val + test_eps)
            new_len = sum(math_utils.vec_dist(get_world_pivot(a), get_world_pivot(b)) for a, b in joint_pairs)
            dl = new_len - base_len
            cmds.setAttr(plug, base_val)
            cmds.currentTime(frame, edit=True)
            if abs(dl) > 1e-4:
                return dl / test_eps
        return None

    def _calibrate_with_retry(attr: str, joint_pairs: Sequence[Tuple[str, str]]) -> float:
        g = _measure_gain_on_frame(attr, joint_pairs, cal_frame)
        if g is not None:
            return g
        if fallback_cal_frame is not None and fallback_cal_frame != cal_frame:
            g = _measure_gain_on_frame(attr, joint_pairs, fallback_cal_frame)
            if g is not None:
                return g
        plug = f"{target.ik_ctrl}.{attr}"
        raise ValueError(
            f"拉伸属性 {plug} 在弯曲帧（{cal_frame}）与伸直帧（{fallback_cal_frame}）均未引起骨长变化，请检查绑定连接或 stretch 开关是否开启。"
        )

    with preserve_scene_state(layer_to_mute=exclude_layer, pause_undo=True, fast_eval=False):
        if target.is_single_attr:
            g_tot = _calibrate_with_retry(
                target.primary_attr,
                ((target.shoulder, target.elbow), (target.elbow, target.wrist)),
            )
            return g_tot, g_tot
        gain_up = _calibrate_with_retry(target.stretch_up_attr, ((target.shoulder, target.elbow),))
        gain_low = _calibrate_with_retry(target.stretch_low_attr, ((target.elbow, target.wrist),))

    return gain_up, gain_low


def detect_pre_auto_stretch(
    target: StretchRigTarget,
    bent_frame: int,
    ext_frame: int,
    gain_up: float,
    exclude_layer: Optional[str] = DEFAULT_LAYER_NAME,
) -> bool:
    """Detect rigs whose auto-stretch runs AFTER manual stretch_up/low (e.g. TrapMan01).

    On such rigs: L_man = L_rest + stretch_up + stretch_low, s_auto = max(1, d / L_man).
    Adding a small +eps to stretch_up on an over-extended frame changes total bone length
    by ~0 instead of +eps * gain_up until manual stretch overtakes the auto-stretch offset.
    """
    if bent_frame == ext_frame or abs(gain_up) <= 1e-5:
        return False
    attr = target.primary_attr if target.is_single_attr else target.stretch_up_attr.strip()
    plug = f"{target.ik_ctrl}.{attr}"
    with preserve_scene_state(layer_to_mute=exclude_layer, pause_undo=True, fast_eval=False):
        cmds.currentTime(bent_frame, edit=True)
        l_bent = (
            math_utils.vec_dist(get_world_pivot(target.shoulder), get_world_pivot(target.elbow))
            + math_utils.vec_dist(get_world_pivot(target.elbow), get_world_pivot(target.wrist))
        )
        cmds.currentTime(ext_frame, edit=True)
        l_ext = (
            math_utils.vec_dist(get_world_pivot(target.shoulder), get_world_pivot(target.elbow))
            + math_utils.vec_dist(get_world_pivot(target.elbow), get_world_pivot(target.wrist))
        )
        if l_ext <= l_bent + 0.25:
            return False

        base_val = float(cmds.getAttr(plug))
        has_max = cmds.attributeQuery(attr, node=target.ik_ctrl, maxExists=True)
        max_lim = cmds.attributeQuery(attr, node=target.ik_ctrl, maximum=True)[0] if has_max else None
        has_min = cmds.attributeQuery(attr, node=target.ik_ctrl, minExists=True)
        min_lim = cmds.attributeQuery(attr, node=target.ik_ctrl, minimum=True)[0] if has_min else None

        test_eps = 0.5
        if max_lim is not None and base_val + test_eps > max_lim:
            if min_lim is not None and base_val - test_eps < min_lim:
                test_eps = min(0.1, max(0.0, max_lim - base_val))
                if abs(test_eps) <= 1e-5:
                    return False
            else:
                test_eps = -test_eps
        if abs(test_eps) <= 1e-5:
            return False

        cmds.setAttr(plug, base_val + test_eps)
        new_l_ext = (
            math_utils.vec_dist(get_world_pivot(target.shoulder), get_world_pivot(target.elbow))
            + math_utils.vec_dist(get_world_pivot(target.elbow), get_world_pivot(target.wrist))
        )
        cmds.setAttr(plug, base_val)
        cmds.currentTime(ext_frame, edit=True)

        exp_dl = abs(test_eps * gain_up)
        act_dl = abs(new_l_ext - l_ext)
        return exp_dl > 1e-4 and act_dl < 0.35 * exp_dl


def _pick_calibration_frames(sampled: SampledArmData) -> Tuple[int, int]:
    """Return (most_bent_frame, most_extended_frame) for stretch gain calibration & retry."""
    best_bent_f = sampled.frames[0]
    best_bent_r = float("inf")
    best_ext_f = sampled.frames[0]
    best_ext_r = -1.0
    for f, sh, el, wr, tg in zip(
        sampled.frames,
        sampled.shoulder_positions,
        sampled.elbow_positions,
        sampled.wrist_positions,
        sampled.target_positions,
    ):
        lsum = math_utils.vec_dist(sh, el) + math_utils.vec_dist(el, wr)
        if lsum <= math_utils.EPS:
            continue
        r = math_utils.vec_dist(sh, tg) / lsum
        if r < best_bent_r:
            best_bent_r = r
            best_bent_f = f
        if r > best_ext_r:
            best_ext_r = r
            best_ext_f = f
    return best_bent_f, best_ext_f


def _pick_calibration_frame(sampled: SampledArmData) -> int:
    """Choose the most clearly bent frame in `sampled` (backward-compatible wrapper)."""
    bent_f, _ = _pick_calibration_frames(sampled)
    return bent_f


def analyze_stretch_smoothing(
    target: StretchRigTarget,
    start_frame: int,
    end_frame: int,
    params: math_utils.StretchSmoothParams,
    layer_name: str = DEFAULT_LAYER_NAME,
) -> Tuple[math_utils.StretchSolveResult, List[int]]:
    """Read-only diagnostic analysis for Stretch / Clavicle+Stretch modes (zero Undo pollution)."""
    validate_stretch_target(target)
    arm_nodes = ArmRigNodes(
        shoulder=target.shoulder,
        elbow=target.elbow,
        wrist=target.wrist,
        ik_ctrl=target.ik_ctrl,
        clavicle_ctrl=target.clavicle_ctrl,
    )
    sampled = sample_arm_animation(
        nodes=arm_nodes,
        start_frame=start_frame,
        end_frame=end_frame,
        exclude_layer=layer_name,
        pause_undo=True,
    )
    res = math_utils.solve_stretch_cushion_sequence(
        shoulder_positions=sampled.shoulder_positions,
        elbow_positions=sampled.elbow_positions,
        wrist_positions=sampled.wrist_positions,
        target_positions=sampled.target_positions,
        params=params,
        clavicle_positions=sampled.clavicle_positions,
        frames=sampled.frames,
    )
    return res, sampled.frames


def apply_stretch_smoothing(
    target: StretchRigTarget,
    start_frame: int,
    end_frame: int,
    params: math_utils.StretchSmoothParams,
    layer_name: str = DEFAULT_LAYER_NAME,
    clear_clavicle_ctrl: Optional[str] = None,
    resample_shoulder: bool = True,
) -> StretchApplySummary:
    """Apply Soft-IK elbow smoothing via dual or single stretch attribute(s) (+ optional clavicle).

    Guarantees:
    - ZERO edits to `ik_ctrl` translate / rotate / scale.
    - ZERO edits to any skeleton joint.
    - Supports both dual (`stretch_up` + `stretch_low`) and unified single stretch attributes.
    - Auto-calibrates rig stretch units empirically (retries at most-extended frame; raises
      clear Chinese error instead of silently falling back to 1.0).
    - Optional two-stage live shoulder re-sample inside the same single-step Undo chunk.
    """
    validate_stretch_target(target)
    arm_nodes = ArmRigNodes(
        shoulder=target.shoulder,
        elbow=target.elbow,
        wrist=target.wrist,
        ik_ctrl=target.ik_ctrl,
        clavicle_ctrl=target.clavicle_ctrl,
    )

    # 1. Clean baseline sample (excluding target layer, zero Undo trace)
    sampled = sample_arm_animation(
        nodes=arm_nodes,
        start_frame=start_frame,
        end_frame=end_frame,
        exclude_layer=layer_name,
        pause_undo=True,
    )

    # 2. Auto-calibrate exact cm/unit sensitivity (bent frame, retry at extended frame)
    bent_frame, ext_frame = _pick_calibration_frames(sampled)
    gain_up, gain_low = calibrate_stretch_attr_gains(
        target, bent_frame, exclude_layer=layer_name, fallback_cal_frame=ext_frame
    )
    pre_auto_stretch = detect_pre_auto_stretch(
        target, bent_frame, ext_frame, gain_up, exclude_layer=layer_name
    )

    base_up_vals: List[float] = []
    base_low_vals: List[float] = []
    bent_idx = sampled.frames.index(bent_frame) if bent_frame in sampled.frames else 0
    l1_bent = math_utils.vec_dist(sampled.shoulder_positions[bent_idx], sampled.elbow_positions[bent_idx])
    l2_bent = math_utils.vec_dist(sampled.elbow_positions[bent_idx], sampled.wrist_positions[bent_idx])
    if pre_auto_stretch:
        up_plug = f"{target.ik_ctrl}.{target.primary_attr if target.is_single_attr else target.stretch_up_attr.strip()}"
        low_plug = None if target.is_single_attr else f"{target.ik_ctrl}.{target.stretch_low_attr.strip()}"
        with preserve_scene_state(layer_to_mute=layer_name, pause_undo=True, fast_eval=True):
            for f in sampled.frames:
                cmds.currentTime(f, edit=True)
                base_up_vals.append(float(cmds.getAttr(up_plug)))
                base_low_vals.append(float(cmds.getAttr(low_plug)) if low_plug else 0.0)
    base_up_bent = base_up_vals[bent_idx] if base_up_vals else 0.0
    base_low_bent = base_low_vals[bent_idx] if base_low_vals else 0.0
    base_manual_lengths: Optional[List[float]] = None
    if pre_auto_stretch:
        if target.is_single_attr:
            base_manual_lengths = [
                (l1_bent + l2_bent) + (base_up_vals[i] - base_up_bent) * gain_up
                for i in range(len(sampled.frames))
            ]
        else:
            base_manual_lengths = [
                (l1_bent + (base_up_vals[i] - base_up_bent) * gain_up)
                + (l2_bent + (base_low_vals[i] - base_low_bent) * gain_low)
                for i in range(len(sampled.frames))
            ]

    # 3. Pure-math Soft-IK cushion (+ optional clavicle spherical swing)
    solve_res = math_utils.solve_stretch_cushion_sequence(
        shoulder_positions=sampled.shoulder_positions,
        elbow_positions=sampled.elbow_positions,
        wrist_positions=sampled.wrist_positions,
        target_positions=sampled.target_positions,
        params=params,
        clavicle_positions=sampled.clavicle_positions,
        frames=sampled.frames,
        base_manual_lengths=base_manual_lengths,
    )

    n = len(sampled.frames)
    sampled_l1s = [
        math_utils.vec_dist(sampled.shoulder_positions[i], sampled.elbow_positions[i])
        for i in range(n)
    ]
    sampled_l2s = [
        math_utils.vec_dist(sampled.elbow_positions[i], sampled.wrist_positions[i])
        for i in range(n)
    ]
    has_clav = bool(
        target.clavicle_ctrl
        and sampled.clavicle_positions is not None
        and sampled.clavicle_world_mats is not None
        and sampled.clavicle_base_eulers_deg is not None
        and sampled.clavicle_scales is not None
        and sampled.clavicle_rotate_axes_deg is not None
        and params.clavicle_share > 1e-6
        and params.max_clavicle_angle_deg > 1e-6
    )
    clav_unlocked_attrs = (
        get_writable_attrs(target.clavicle_ctrl, _ROTATE_ATTRS)
        if has_clav and target.clavicle_ctrl
        else []
    )
    clav_mask = (
        "rotateX" in clav_unlocked_attrs,
        "rotateY" in clav_unlocked_attrs,
        "rotateZ" in clav_unlocked_attrs,
    )
    use_clav_write = has_clav and any(clav_mask)

    clav_rx: List[float] = []
    clav_ry: List[float] = []
    clav_rz: List[float] = []
    delta_l1_cm = list(solve_res.delta_l1_cm)
    delta_l2_cm = list(solve_res.delta_l2_cm)

    up_ratio = math_utils.clamp(params.stretch_up_ratio, 0.0, 1.0)

    def _apply_auto_stretch_takeover(
        dl1_bend: float,
        dl2_bend: float,
        l1_cur: float,
        l2_cur: float,
        idx: int,
    ) -> Tuple[float, float]:
        if not pre_auto_stretch or (dl1_bend + dl2_bend) <= 1e-5:
            return dl1_bend, dl2_bend
        if target.is_single_attr:
            l_man_base = (l1_bent + l2_bent) + (base_up_vals[idx] - base_up_bent) * gain_up
            takeover_tot = max(0.0, (l1_cur + l2_cur) - l_man_base)
            return takeover_tot * up_ratio + dl1_bend, takeover_tot * (1.0 - up_ratio) + dl2_bend
        l1_man_base = l1_bent + (base_up_vals[idx] - base_up_bent) * gain_up
        l2_man_base = l2_bent + (base_low_vals[idx] - base_low_bent) * gain_low
        takeover_1 = max(0.0, l1_cur - l1_man_base)
        takeover_2 = max(0.0, l2_cur - l2_man_base)
        return takeover_1 + dl1_bend, takeover_2 + dl2_bend

    did_path_a = False
    if use_clav_write:
        prev_clav_delta: Optional[Tuple[float, float, float]] = None
        ach_shoulders: List[math_utils.Vec3] = []
        for i in range(n):
            assert sampled.clavicle_positions is not None
            assert sampled.clavicle_world_mats is not None
            assert sampled.clavicle_base_eulers_deg is not None
            assert sampled.clavicle_scales is not None
            assert sampled.clavicle_rotate_axes_deg is not None

            delta_deg, achieved_r_dw = world_quat_to_local_euler_delta(
                q_world_xyzw=solve_res.clavicle_world_quats[i],
                node_world_mat=sampled.clavicle_world_mats[i],
                base_euler_deg=sampled.clavicle_base_eulers_deg[i],
                rotate_order=sampled.clavicle_rotate_order,
                local_scale=sampled.clavicle_scales[i],
                rotate_axis_deg=sampled.clavicle_rotate_axes_deg[i],
                unlocked_mask=clav_mask,
                prev_delta_deg=prev_clav_delta,
            )
            prev_clav_delta = delta_deg
            clav_rx.append(delta_deg[0])
            clav_ry.append(delta_deg[1])
            clav_rz.append(delta_deg[2])

            if not all(clav_mask) and not resample_shoulder:
                p_c = sampled.clavicle_positions[i]
                v0 = om2.MVector(
                    sampled.shoulder_positions[i][0] - p_c[0],
                    sampled.shoulder_positions[i][1] - p_c[1],
                    sampled.shoulder_positions[i][2] - p_c[2],
                )
                v_rot = v0 * achieved_r_dw
                ach_shoulders.append((p_c[0] + float(v_rot.x), p_c[1] + float(v_rot.y), p_c[2] + float(v_rot.z)))

        if ach_shoulders:
            did_path_a = True
            delta_l1_cm, delta_l2_cm, _ = math_utils.solve_residual_stretch_sequence(
                shoulder_positions=ach_shoulders,
                target_positions=sampled.target_positions,
                l1_list=sampled_l1s,
                l2_list=sampled_l2s,
                desired_angles_rad=solve_res.desired_angles_rad,
                fade_weights=solve_res.fade_weights,
                params=params,
            )
            if pre_auto_stretch:
                for i in range(n):
                    delta_l1_cm[i], delta_l2_cm[i] = _apply_auto_stretch_takeover(
                        delta_l1_cm[i], delta_l2_cm[i], sampled_l1s[i], sampled_l2s[i], i
                    )

    if target.is_single_attr:
        prim = target.primary_attr
        stretch_attrs: Tuple[str, ...] = (prim,)
        out_up_name, out_low_name = prim, ""
    else:
        stretch_attrs = (target.stretch_up_attr.strip(), target.stretch_low_attr.strip())
        out_up_name, out_low_name = stretch_attrs[0], stretch_attrs[1]

    existing_keys = _merge_preferred_frames(
        collect_existing_key_frames(
            target.ik_ctrl,
            tuple(stretch_attrs) + _TRANSLATE_ATTRS + _ROTATE_ATTRS,
            sampled.frames[0],
            sampled.frames[-1],
            exclude_layer=layer_name,
        ),
        params.protected_frames,
        sampled.frames[0],
        sampled.frames[-1],
    )
    clav_existing_keys = (
        _merge_preferred_frames(
            collect_existing_key_frames(
                target.clavicle_ctrl,
                _ROTATE_ATTRS,
                sampled.frames[0],
                sampled.frames[-1],
                exclude_layer=layer_name,
            ),
            params.protected_frames,
            sampled.frames[0],
            sampled.frames[-1],
        )
        if use_clav_write and target.clavicle_ctrl
        else []
    )
    eff_lock_bounds = bool(params.lock_boundary_frames and not params.loop_mode)

    # 4. Atomic Undo-protected write (NEVER touches ik_ctrl translate/rotate/scale!)
    orig_time = cmds.currentTime(q=True)
    clav_fit: Optional[math_utils.SparseCurveFit] = None
    keyed_clav: List[str] = []

    with undo_chunk("IK_Elbow_Smoother_StretchApply"):
        target_layer = _ensure_additive_layer(layer_name)
        # Clear stale IK translate curves if switching mode on same layer
        _zero_node_layer_curves(target_layer, target.ik_ctrl, _TRANSLATE_ATTRS)

        if use_clav_write and target.clavicle_ctrl:
            keyed_clav, clav_fit = _write_fitted_delta_curves(
                layer_name=target_layer,
                node=target.clavicle_ctrl,
                attrs=_ROTATE_ATTRS,
                frames=sampled.frames,
                dense_values_per_attr={
                    "rotateX": clav_rx,
                    "rotateY": clav_ry,
                    "rotateZ": clav_rz,
                },
                key_mode=params.key_mode,
                tolerance=params.sparse_rot_tol,
                preferred_frames=clav_existing_keys,
                prefer_existing=params.prefer_existing_keys,
                lock_boundaries=eff_lock_bounds,
                range_start=sampled.frames[0],
                range_end=sampled.frames[-1],
                loop_mode=params.loop_mode,
            )
            # Two-stage live shoulder re-sample for non-FK / damped clavicles
            did_live_resample = bool(resample_shoulder and keyed_clav)
            if did_live_resample:
                cmds.setAttr(f"{target_layer}.weight", 1.0)
                live_shoulders: List[math_utils.Vec3] = []
                live_l1s: List[float] = []
                live_l2s: List[float] = []
                with preserve_scene_state(layer_to_mute=None, pause_undo=False, fast_eval=True):
                    for i, f in enumerate(sampled.frames):
                        cmds.currentTime(f, edit=True)
                        p_sh_live = get_world_pivot(target.shoulder)
                        live_shoulders.append(p_sh_live)
                        if pre_auto_stretch:
                            p_el_cur = get_world_pivot(target.elbow)
                            p_wr_cur = get_world_pivot(target.wrist)
                            live_l1s.append(math_utils.vec_dist(p_sh_live, p_el_cur))
                            live_l2s.append(math_utils.vec_dist(p_el_cur, p_wr_cur))
                        else:
                            live_l1s.append(sampled_l1s[i])
                            live_l2s.append(sampled_l2s[i])
                delta_l1_cm, delta_l2_cm, _ = math_utils.solve_residual_stretch_sequence(
                    shoulder_positions=live_shoulders,
                    target_positions=sampled.target_positions,
                    l1_list=live_l1s,
                    l2_list=live_l2s,
                    desired_angles_rad=solve_res.desired_angles_rad,
                    fade_weights=solve_res.fade_weights,
                    params=params,
                )
                if pre_auto_stretch:
                    for i in range(n):
                        delta_l1_cm[i], delta_l2_cm[i] = _apply_auto_stretch_takeover(
                            delta_l1_cm[i], delta_l2_cm[i], live_l1s[i], live_l2s[i], i
                        )
        else:
            did_live_resample = False
            _clear_stale_clavicle_curves(
                target_layer,
                target.shoulder,
                target.ik_ctrl,
                explicit_clav=clear_clavicle_ctrl or target.clavicle_ctrl,
            )

        if pre_auto_stretch and not did_live_resample and not did_path_a:
            for i in range(n):
                delta_l1_cm[i], delta_l2_cm[i] = _apply_auto_stretch_takeover(
                    delta_l1_cm[i], delta_l2_cm[i], sampled_l1s[i], sampled_l2s[i], i
                )

        if target.is_single_attr:
            prim = target.primary_attr
            dense_map = {prim: [(dl1 + dl2) / gain_up for dl1, dl2 in zip(delta_l1_cm, delta_l2_cm)]}
            attr_tol = max(1e-4, ((params.sparse_tol_pct / 100.0) * solve_res.rest_arm_length) / max(1e-5, abs(gain_up)))
        else:
            dense_map = {
                stretch_attrs[0]: [dl1 / gain_up for dl1 in delta_l1_cm],
                stretch_attrs[1]: [dl2 / gain_low for dl2 in delta_l2_cm],
            }
            avg_rest_bone = 0.5 * solve_res.rest_arm_length
            avg_gain = 0.5 * (abs(gain_up) + abs(gain_low))
            attr_tol = max(1e-4, ((params.sparse_tol_pct / 100.0) * avg_rest_bone) / max(1e-5, avg_gain))

        _written, fit = _write_fitted_delta_curves(
            layer_name=target_layer,
            node=target.ik_ctrl,
            attrs=stretch_attrs,
            frames=sampled.frames,
            dense_values_per_attr=dense_map,
            key_mode=params.key_mode,
            tolerance=attr_tol,
            preferred_frames=existing_keys,
            prefer_existing=params.prefer_existing_keys,
            lock_boundaries=eff_lock_bounds,
            range_start=sampled.frames[0],
            range_end=sampled.frames[-1],
            loop_mode=params.loop_mode,
        )
        cmds.setAttr(f"{target_layer}.weight", math_utils.clamp(params.layer_weight, 0.0, 1.0))
        cmds.currentTime(orig_time, edit=True)

    return StretchApplySummary(
        layer_name=target_layer,
        frame_start=sampled.frames[0],
        frame_end=sampled.frames[-1],
        solve_result=solve_res,
        stretch_up_attr=out_up_name,
        stretch_low_attr=out_low_name,
        gain_up_cm_per_unit=gain_up,
        gain_low_cm_per_unit=gain_low,
        key_mode=params.key_mode,
        total_frames=n,
        written_key_count=len(fit.key_frames) if fit else 0,
        fit_error_units=fit.max_fit_error if fit else 0.0,
        used_fallback=bool(fit.used_fallback) if fit else False,
        fallback_reason=fit.fallback_reason if fit else "",
        keyed_clavicle_attrs=keyed_clav,
        clavicle_key_count=len(clav_fit.key_frames) if clav_fit else 0,
        used_fallback_clavicle=bool(clav_fit.used_fallback) if clav_fit else False,
        fallback_reason_clavicle=clav_fit.fallback_reason if clav_fit else "",
        pre_auto_stretch_detected=pre_auto_stretch,
    )
