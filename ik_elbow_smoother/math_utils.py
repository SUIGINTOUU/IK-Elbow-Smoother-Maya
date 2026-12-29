# -*- coding: utf-8 -*-
"""Pure-Python math core for IK Elbow Smoother.

Zero third-party dependencies (standard library `math` & `dataclasses` only).
Provides:
- 3D vector and quaternion operations matching Maya's right-handed convention
- Law of Cosines two-bone elbow geometry (distance <-> elbow angle)
- C2-continuous Soft-Knee compression (tanh knee) to prevent 180 deg IK pop
- Smoothstep / Smootherstep blending & boundary fade-in/out ramps
- Zero-phase 1D Gaussian filter (symmetric kernel + reflect padding)
- Closed-form spherical clavicle swing solver to absorb reach without detaching hand
- Full sequence solver & before/after pop/velocity diagnostics
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # (x, y, z, w) matching Maya MQuaternion

EPS = 1e-8


# ---------------------------------------------------------------------------
# Basic 3D vector utilities
# ---------------------------------------------------------------------------

def vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(v: Vec3, s: float) -> Vec3:
    return (v[0] * s, v[1] * s, v[2] * s)


def vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_len_sq(v: Vec3) -> float:
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]


def vec_len(v: Vec3) -> float:
    return math.sqrt(vec_len_sq(v))


def vec_dist(a: Vec3, b: Vec3) -> float:
    return vec_len(vec_sub(a, b))


def vec_norm(v: Vec3) -> Vec3:
    length = vec_len(v)
    if length < EPS:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / length
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def percentile(values: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile in [0.0, 1.0]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = clamp(q, 0.0, 1.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def robust_rest_bone_length(lengths: Sequence[float]) -> float:
    """Estimate un-stretched rigid bone length even when some frames have stretchy IK active.

    - If the arm is rigid (Stretchy=0, max <= 1.015 * min), returns the exact median.
    - If stretchy frames exist (e.g. rig auto-stretches past 100% reach), returns the
      5th percentile so stretched frames never inflate the rest length.
    """
    valid = [x for x in lengths if x > EPS]
    if not valid:
        return 0.0
    lo = min(valid)
    hi = max(valid)
    if hi > lo * 1.015:
        return percentile(valid, 0.05)
    return median(valid)


# ---------------------------------------------------------------------------
# Quaternion utilities (right-handed, matching Maya MQuaternion(x, y, z, w))
# ---------------------------------------------------------------------------

IDENTITY_QUAT: Quat = (0.0, 0.0, 0.0, 1.0)


def quat_from_axis_angle(axis: Vec3, angle_rad: float) -> Quat:
    """Create unit quaternion (x, y, z, w) for right-handed rotation around `axis`."""
    if abs(angle_rad) < 1e-12:
        return IDENTITY_QUAT
    ax = vec_norm(axis)
    if vec_len_sq(ax) < EPS:
        return IDENTITY_QUAT
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    return (ax[0] * s, ax[1] * s, ax[2] * s, c)


def quat_from_two_vectors(u: Vec3, v: Vec3) -> Quat:
    """Shortest-arc quaternion rotating direction `u` onto direction `v`."""
    un = vec_norm(u)
    vn = vec_norm(v)
    if vec_len_sq(un) < EPS or vec_len_sq(vn) < EPS:
        return IDENTITY_QUAT
    d = clamp(vec_dot(un, vn), -1.0, 1.0)
    if d > 1.0 - 1e-10:
        return IDENTITY_QUAT
    if d < -1.0 + 1e-10:
        # 180 deg flip: pick any stable orthogonal axis
        ortho = vec_cross((1.0, 0.0, 0.0), un)
        if vec_len_sq(ortho) < 1e-6:
            ortho = vec_cross((0.0, 1.0, 0.0), un)
        return quat_from_axis_angle(ortho, math.pi)
    axis = vec_cross(un, vn)
    angle = math.acos(d)
    return quat_from_axis_angle(axis, angle)


def quat_rotate_vec(q: Quat, v: Vec3) -> Vec3:
    """Rotate 3D vector `v` by unit quaternion `q` (matches Maya `MVector * q.asMatrix()`)."""
    qx, qy, qz, qw = q
    q_xyz = (qx, qy, qz)
    t = vec_scale(vec_cross(q_xyz, v), 2.0)
    return vec_add(vec_add(v, vec_scale(t, qw)), vec_cross(q_xyz, t))


def quat_angle_deg(q: Quat) -> float:
    """Return rotation magnitude in degrees for unit quaternion `q`."""
    qw = clamp(abs(q[3]), 0.0, 1.0)
    return math.degrees(2.0 * math.acos(qw))


# ---------------------------------------------------------------------------
# Smoothstep, Soft-Knee & Law of Cosines
# ---------------------------------------------------------------------------

def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """C1 cubic Hermite smoothstep interpolation in [0, 1]."""
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0: float, edge1: float, x: float) -> float:
    """C2 quintic smoothstep (zero 1st and 2nd derivatives at endpoints)."""
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def law_of_cosines_elbow_angle(l1: float, l2: float, dist: float) -> float:
    """Compute interior elbow angle in radians via Law of Cosines.

    Returns pi (180 deg) when arm is completely straight (dist >= l1 + l2),
    and 0 when folded back completely (dist <= |l1 - l2|).
    """
    denom = 2.0 * l1 * l2
    if denom < EPS:
        return math.pi
    d_clamped = clamp(dist, abs(l1 - l2), l1 + l2)
    cos_theta = (l1 * l1 + l2 * l2 - d_clamped * d_clamped) / denom
    return math.acos(clamp(cos_theta, -1.0, 1.0))


def distance_from_elbow_angle(l1: float, l2: float, angle_rad: float) -> float:
    """Inverse Law of Cosines: shoulder-to-wrist distance from interior elbow angle."""
    val = l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * math.cos(clamp(angle_rad, 0.0, math.pi))
    return math.sqrt(max(0.0, val))


def soft_knee_compress(
    dist: float,
    max_length: float,
    knee_ratio: float = 0.92,
    cap_ratio: float = 0.985,
) -> float:
    """C2-continuous soft-knee limiter preventing arm distance from hitting 100% straight.

    Below `knee_ratio * max_length`, distance passes through untouched.
    Above the knee, excess reach is compressed monotonically via `h * tanh(u / h)`,
    which guarantees:
    - C0 value continuity at knee
    - C1 slope = 1.0 at knee (no sharp corner)
    - C2 curvature = 0.0 at knee (no acceleration kink)
    - Strictly bounded below `cap_ratio * max_length` even for large over-extension.
    """
    if max_length <= EPS:
        return dist
    r_cap = clamp(cap_ratio, 0.55, 0.999)
    r_knee = clamp(knee_ratio, 0.50, r_cap - 1e-4)

    d_knee = r_knee * max_length
    d_cap = r_cap * max_length
    if dist <= d_knee:
        return dist

    headroom = d_cap - d_knee
    excess = dist - d_knee
    return d_knee + headroom * math.tanh(excess / headroom)


# ---------------------------------------------------------------------------
# Zero-phase Gaussian filter
# ---------------------------------------------------------------------------

def gaussian_kernel_1d(sigma: float) -> List[float]:
    """Build a normalized symmetric 1D Gaussian kernel (zero phase shift)."""
    if sigma <= 1e-5:
        return [1.0]
    radius = max(1, int(math.ceil(3.0 * sigma)))
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    weights = [math.exp(-(k * k) * inv_2s2) for k in range(-radius, radius + 1)]
    total = sum(weights)
    return [w / total for w in weights]


def _reflect_index(idx: int, length: int) -> int:
    """Mirror out-of-bounds index safely into [0, length - 1] (reflect padding)."""
    if length <= 1:
        return 0
    while idx < 0 or idx >= length:
        if idx < 0:
            idx = -idx
        if idx >= length:
            idx = 2 * (length - 1) - idx
    return idx


def _wrap_index(idx: int, length: int, period_drop_last: bool = True) -> int:
    """Wrap array index periodically for seamless loop filtering.

    When `period_drop_last=True` and `length > 2`, assumes Maya-style closed loops
    where frame[0] and frame[-1] share the same pose (period = length - 1).
    """
    if length <= 1:
        return 0
    period = (length - 1) if (period_drop_last and length > 2) else length
    return idx % period


def gaussian_smooth_zero_phase(
    values: Sequence[float],
    sigma: float,
    wrap: bool = False,
    period_drop_last: bool = True,
    range_sigma: float = 0.0,
) -> List[float]:
    """Apply symmetric zero-phase 1D Gaussian (or bilateral edge-preserving) smoothing.

    - `wrap=False`: reflect boundary padding (default, backward-compatible).
    - `wrap=True`: periodic wrap padding for seamless loop cycles.
    - `range_sigma > 0`: lightweight 1D bilateral weight exp(-dv^2 / (2*range_sigma^2))
      so sharp impacts/holds stay crisp while small pumping jitters smooth out.
    """
    n = len(values)
    if n <= 1 or sigma <= 1e-5:
        return list(values)

    kernel = gaussian_kernel_1d(sigma)
    radius = len(kernel) // 2
    use_bilateral = range_sigma > 1e-6
    inv_2r2 = 0.5 / (range_sigma * range_sigma) if use_bilateral else 0.0

    out = [0.0] * n
    for i in range(n):
        v_ctr = values[i]
        acc = 0.0
        w_sum = 0.0
        for offset in range(-radius, radius + 1):
            src_i = (
                _wrap_index(i + offset, n, period_drop_last=period_drop_last)
                if wrap
                else _reflect_index(i + offset, n)
            )
            v_src = values[src_i]
            w = kernel[offset + radius]
            if use_bilateral:
                dv = v_src - v_ctr
                w *= math.exp(-dv * dv * inv_2r2)
            acc += v_src * w
            w_sum += w
        out[i] = (acc / w_sum) if w_sum > EPS else v_ctr

    if wrap and period_drop_last and n > 2:
        out[-1] = out[0]
    return out


def smooth_angles_d2_psor(
    theta_init: Sequence[float],
    theta_lo: Sequence[float],
    theta_hi: Sequence[float],
    lam_list: Sequence[float],
    fidelity_w: Optional[Sequence[float]] = None,
    iters: int = 250,
    omega: float = 1.25,
    wrap: bool = False,
    raw_angles: Optional[Sequence[float]] = None,
    range_sigma: float = 0.0,
) -> List[float]:
    """Symmetric projected SOR solver minimizing curvature (D2) inside [theta_lo, theta_hi].

    Minimizes:
        0.5 * sum(fid[i] * (x[i] - theta_init[i])^2)
      + 0.5 * sum(lam[j] * (x[j-1] - 2*x[j] + x[j+1])^2)
    subject to theta_lo[i] <= x[i] <= theta_hi[i].

    Each iteration runs one forward sweep and one backward sweep so non-loop and
    loop solutions maintain exact zero-phase symmetry.
    """
    n = len(theta_init)
    x = [clamp(theta_init[i], theta_lo[i], theta_hi[i]) for i in range(n)]
    if n < 3:
        return x

    fid = [1.0] * n if fidelity_w is None else [max(0.0, float(v)) for v in fidelity_w]
    lam = [max(0.0, float(v)) for v in lam_list]

    use_bilateral = (
        range_sigma > 1e-6
        and raw_angles is not None
        and len(raw_angles) == n
    )
    if use_bilateral and raw_angles is not None:
        inv_2r2 = 1.0 / (2.0 * range_sigma * range_sigma)
        period_b = (n - 1) if (wrap and n > 2) else n
        for j in range(period_b if wrap else n):
            if wrap:
                jm = (j - 1) % period_b
                jp = (j + 1) % period_b
            else:
                jm = 0 if j == 0 else j - 1
                jp = (n - 1) if j == n - 1 else j + 1
            step = max(abs(raw_angles[jp] - raw_angles[j]), abs(raw_angles[j] - raw_angles[jm]))
            lam[j] *= math.exp(-(step * step) * inv_2r2)

    if not wrap:
        lam[0] = 0.0
        lam[n - 1] = 0.0
        fwd_idx = range(n)
        bwd_idx = range(n - 1, -1, -1)
        for _ in range(max(1, iters)):
            max_delta = 0.0
            for sweep in (fwd_idx, bwd_idx):
                for i in sweep:
                    lo_i, hi_i = theta_lo[i], theta_hi[i]
                    if hi_i - lo_i <= 1e-12:
                        x[i] = lo_i
                        continue
                    li = lam[i]
                    lm1 = lam[i - 1] if i >= 2 else 0.0
                    lp1 = lam[i + 1] if i <= n - 3 else 0.0
                    diag = fid[i] + 4.0 * li + lm1 + lp1
                    if diag <= 1e-12:
                        continue
                    rhs = fid[i] * theta_init[i]
                    if li > 0.0:
                        rhs += 2.0 * li * (x[i - 1] + x[i + 1])
                    if lm1 > 0.0:
                        rhs += lm1 * (2.0 * x[i - 1] - x[i - 2])
                    if lp1 > 0.0:
                        rhs += lp1 * (2.0 * x[i + 1] - x[i + 2])
                    nx = clamp(x[i] + omega * (rhs / diag - x[i]), lo_i, hi_i)
                    d_i = abs(nx - x[i])
                    if d_i > max_delta:
                        max_delta = d_i
                    x[i] = nx
            if max_delta < 1e-13:
                break
    else:
        period = n - 1
        if period < 3:
            return x
        fwd_idx = range(period)
        bwd_idx = range(period - 1, -1, -1)
        for _ in range(max(1, iters)):
            max_delta = 0.0
            for sweep in (fwd_idx, bwd_idx):
                for i in sweep:
                    lo_i, hi_i = theta_lo[i], theta_hi[i]
                    if hi_i - lo_i <= 1e-12:
                        x[i] = lo_i
                        continue
                    im2 = (i - 2) % period
                    im1 = (i - 1) % period
                    ip1 = (i + 1) % period
                    ip2 = (i + 2) % period
                    li = lam[i]
                    lm1 = lam[im1]
                    lp1 = lam[ip1]
                    diag = fid[i] + 4.0 * li + lm1 + lp1
                    if diag <= 1e-12:
                        continue
                    rhs = fid[i] * theta_init[i]
                    rhs += 2.0 * li * (x[im1] + x[ip1])
                    rhs += lm1 * (2.0 * x[im1] - x[im2])
                    rhs += lp1 * (2.0 * x[ip1] - x[ip2])
                    nx = clamp(x[i] + omega * (rhs / diag - x[i]), lo_i, hi_i)
                    d_i = abs(nx - x[i])
                    if d_i > max_delta:
                        max_delta = d_i
                    x[i] = nx
                x[n - 1] = x[0]
            if max_delta < 1e-13:
                break
    return x


def parse_frame_list(text: str) -> Tuple[int, ...]:
    """Parse user-entered frame list like '12, 24-28, -5--1, 45' into sorted unique ints."""
    raw = (text or "").strip()
    if not raw:
        return ()
    tokens = re.split(r"[\s,;，；]+", raw)
    out = set()
    for tok in tokens:
        if not tok:
            continue
        m_rng = re.fullmatch(r"(-?\d+)[-~](-?\d+)", tok)
        if m_rng:
            a, b = int(m_rng.group(1)), int(m_rng.group(2))
            lo, hi = (a, b) if a <= b else (b, a)
            for f in range(lo, hi + 1):
                out.add(f)
        elif re.fullmatch(r"-?\d+", tok):
            out.add(int(tok))
        else:
            raise ValueError(f"保护帧格式无效: {tok!r}（示例: 12, 24-28）")
    return tuple(sorted(out))


def compute_protected_frame_weights(
    num_frames: int,
    frames: Optional[Sequence[int]],
    protected_frames: Sequence[int],
    feather: int = 2,
    wrap: bool = False,
) -> List[float]:
    """Build per-frame [0, 1] mask locking `protected_frames` at 0.0 with C2 feathering."""
    if num_frames <= 0:
        return []
    if not protected_frames:
        return [1.0] * num_frames

    frame_seq = list(frames) if frames is not None else list(range(num_frames))
    prot_set = {int(f) for f in protected_frames}
    prot_indices = [i for i, f in enumerate(frame_seq) if int(f) in prot_set]
    if not prot_indices:
        return [1.0] * num_frames

    period = (num_frames - 1) if (wrap and num_frames > 2) else 0
    span = max(1, int(feather) + 1)
    weights = [1.0] * num_frames
    for i in range(num_frames):
        min_d = span
        for pi in prot_indices:
            d = abs(i - pi)
            if period > 0:
                d = min(d, period - (d % period) if d > 0 else 0)
            if d < min_d:
                min_d = d
                if min_d == 0:
                    break
        if min_d == 0:
            weights[i] = 0.0
        elif min_d < span:
            weights[i] = smootherstep(0.0, float(span), float(min_d))
    return weights


def detect_pole_vector_flips(
    shoulder_positions: Sequence[Vec3],
    elbow_positions: Sequence[Vec3],
    target_positions: Sequence[Vec3],
    flip_angle_thresh_deg: float = 110.0,
    flip_max_elbow_deg: float = 170.0,
) -> List[int]:
    """Detect frame indices where elbow/knee plane normal flips sharply below straightness."""
    n = min(len(shoulder_positions), len(elbow_positions), len(target_positions))
    if n < 2:
        return []

    l1_list = [vec_dist(shoulder_positions[i], elbow_positions[i]) for i in range(n)]
    l2_list = [vec_dist(elbow_positions[i], target_positions[i]) for i in range(n)]
    l_max = robust_rest_bone_length(l1_list) + robust_rest_bone_length(l2_list)
    if l_max <= EPS:
        return []
    min_cross = 1e-4 * l_max * l_max
    cos_thresh = math.cos(math.radians(clamp(flip_angle_thresh_deg, 30.0, 179.0)))

    flips: List[int] = []
    prev_normal: Optional[Vec3] = None
    prev_idx = -1

    for i in range(n):
        sh = shoulder_positions[i]
        el = elbow_positions[i]
        tg = target_positions[i]
        ang_deg = math.degrees(
            law_of_cosines_elbow_angle(vec_dist(sh, el), vec_dist(el, tg), vec_dist(sh, tg))
        )
        if ang_deg >= flip_max_elbow_deg:
            continue
        v1 = vec_sub(el, sh)
        v2 = vec_sub(tg, sh)
        cr = vec_cross(v1, v2)
        cr_len = vec_len(cr)
        if cr_len < min_cross:
            continue
        normal = vec_scale(cr, 1.0 / cr_len)
        if prev_normal is not None and (i - prev_idx) <= 3:
            if vec_dot(prev_normal, normal) < cos_thresh:
                flips.append(i)
        prev_normal = normal
        prev_idx = i

    return flips


def compute_boundary_fade(
    num_frames: int,
    fade_in: int,
    fade_out: int,
    lock_endpoints: bool = True,
) -> List[float]:
    """Compute per-frame [0, 1] boundary envelope using C2 smootherstep ramps.

    When `lock_endpoints=True`, index 0 and index `num_frames - 1` are strictly forced
    to 0.0 even when `fade_in` / `fade_out` is 0, preventing boundary & loop-seam drift.
    """
    if num_frames <= 0:
        return []
    if num_frames == 1:
        return [0.0 if lock_endpoints else 1.0]

    fi = max(0, int(fade_in))
    fo = max(0, int(fade_out))
    # Ensure ramps do not invert on very short ranges
    if fi + fo >= num_frames:
        half = max(0, (num_frames - 1) // 2)
        fi = min(fi, half)
        fo = min(fo, num_frames - 1 - fi)

    weights = [1.0] * num_frames
    if fi > 0:
        for i in range(fi):
            weights[i] *= smootherstep(0.0, float(fi), float(i))
    if fo > 0:
        for k in range(fo):
            idx = num_frames - 1 - k
            weights[idx] *= smootherstep(0.0, float(fo), float(k))

    if lock_endpoints:
        weights[0] = 0.0
        weights[-1] = 0.0
    return weights


# ---------------------------------------------------------------------------
# Clavicle spherical inverse swing solver
# ---------------------------------------------------------------------------

def solve_clavicle_swing(
    clav_pos: Vec3,
    shoulder_pos: Vec3,
    target_pos: Vec3,
    current_dist: float,
    target_dist: float,
    clavicle_share: float = 0.65,
    max_angle_deg: float = 12.0,
) -> Tuple[Quat, float, Vec3]:
    """Solve shortest-arc world rotation for clavicle to absorb shoulder-target distance delta.

    Uses closed-form Law of Cosines on triangle (clav_pos, shoulder_pos, target_pos)
    so the shoulder travels along its rigid sphere around `clav_pos` toward (or gently
    away from) `target_pos`, preserving hand grip as much as possible.

    Returns:
        (world_swing_quat, applied_angle_deg, new_shoulder_pos)
    """
    share = clamp(clavicle_share, 0.0, 1.0)
    max_rad = math.radians(max(0.0, max_angle_deg))
    if share <= 1e-6 or max_rad <= 1e-6:
        return IDENTITY_QUAT, 0.0, shoulder_pos

    delta_d = target_dist - current_dist
    if abs(delta_d) < 1e-7:
        return IDENTITY_QUAT, 0.0, shoulder_pos

    v0 = vec_sub(shoulder_pos, clav_pos)
    u = vec_sub(target_pos, clav_pos)
    r_c = vec_len(v0)
    d_ct = vec_len(u)
    if r_c < 1e-5 or d_ct < 1e-5:
        return IDENTITY_QUAT, 0.0, shoulder_pos

    cross_vu = vec_cross(v0, u)
    sin_phi = vec_len(cross_vu) / (r_c * d_ct)
    # Near-collinear guard: smoothly damp clavicle swing when shoulder already points
    # directly toward or away from target (avoiding axis flip / instability).
    collinear_guard = smoothstep(0.02, 0.12, sin_phi)
    if collinear_guard <= 1e-6:
        return IDENTITY_QUAT, 0.0, shoulder_pos

    axis = vec_norm(cross_vu)
    denom = 2.0 * r_c * d_ct
    cos_phi0 = clamp((r_c * r_c + d_ct * d_ct - current_dist * current_dist) / denom, -1.0, 1.0)
    phi0 = math.acos(cos_phi0)

    # Goal shoulder-to-target distance assigned to the clavicle
    d_goal = max(1e-5, current_dist + share * delta_d)
    # Clamp d_goal to physically reachable spherical distance [|D - R_c|, D + R_c]
    d_min_sphere = abs(d_ct - r_c)
    d_max_sphere = d_ct + r_c
    d_goal_clamped = clamp(d_goal, d_min_sphere, d_max_sphere)

    cos_phi_goal = clamp(
        (r_c * r_c + d_ct * d_ct - d_goal_clamped * d_goal_clamped) / denom,
        -1.0,
        1.0,
    )
    phi_goal = math.acos(cos_phi_goal)

    # Positive delta_phi rotates v0 toward u (shortens shoulder-to-target distance)
    raw_delta_phi = (phi0 - phi_goal) * collinear_guard
    # C-infinity soft angle cap via tanh (no hard clipping jerk)
    clamped_delta_phi = max_rad * math.tanh(raw_delta_phi / max_rad)

    q_world = quat_from_axis_angle(axis, clamped_delta_phi)
    v_new = quat_rotate_vec(q_world, v0)
    new_shoulder_pos = vec_add(clav_pos, v_new)
    return q_world, math.degrees(abs(clamped_delta_phi)), new_shoulder_pos


# ---------------------------------------------------------------------------
# Sequence parameters, diagnostics & full pipeline solver
# ---------------------------------------------------------------------------

@dataclass
class SmoothParams:
    """User-configurable parameters for IK Elbow Smoother."""

    knee_ratio: float = 0.92          # Soft-knee activation ratio (0.50 .. cap_ratio)
    cap_ratio: float = 0.985          # Max allowed arm extension ratio (< 1.0)
    gaussian_sigma: float = 2.5       # Zero-phase Gaussian sigma in frames (0 = off)
    smooth_start_ratio: float = 0.72  # Below this ratio, bent gestures stay untouched
    clavicle_share: float = 0.65      # Fraction of correction absorbed by clavicle
    max_clavicle_angle_deg: float = 12.0  # Soft max clavicle compensation angle (deg)
    fade_in_frames: int = 3           # Boundary smootherstep ramp-in length
    fade_out_frames: int = 3          # Boundary smootherstep ramp-out length
    lock_boundary_frames: bool = True # Strictly keep start & end frame delta == 0.0
    loop_mode: bool = False           # Seamless wrap padding (overrides boundary lock/fade)
    protected_frames: Tuple[int, ...] = ()  # Frames forced to 0.0 delta with +/-2f feather
    edge_preserve_deg: float = 0.0    # Optional bilateral range sigma (deg); 0 = disabled
    write_ik_translate: bool = True   # Allow writing IK wrist translation deltas
    write_clavicle: bool = True       # Allow writing clavicle rotation deltas
    layer_weight: float = 1.0         # Weight applied to Additive AnimLayer [0, 1]
    key_mode: str = "sparse_adaptive" # "sparse_adaptive" | "existing_keys_only" | "every_frame"
    sparse_pos_tol: float = 0.08      # Sparse Hermite tolerance for IK translate (cm)
    sparse_rot_tol: float = 0.25      # Sparse Hermite tolerance for clavicle rotate (deg)
    prefer_existing_keys: bool = True # Snap adaptive sparse keys onto existing keyframes when close


@dataclass
class ArmMetrics:
    """Quantitative diagnostics for an IK arm animation segment."""

    bone_l1: float
    bone_l2: float
    max_arm_length: float
    max_extension_ratio: float
    over_knee_frame_count: int
    near_straight_frame_count: int    # frames with ratio >= 0.985
    max_elbow_angle_deg: float
    max_angular_velocity_deg: float   # max |d(angle)/dt| deg/frame
    rms_angular_accel_deg: float      # RMS |d2(angle)/dt2| deg/frame^2 (pumping / pop score)
    max_angular_accel_deg: float      # peak |d2(angle)/dt2| deg/frame^2 (sharp IK pop spike)
    ratios: List[float] = field(default_factory=list)
    elbow_angles_deg: List[float] = field(default_factory=list)
    pole_flip_indices: List[int] = field(default_factory=list)


@dataclass
class SequenceSolveResult:
    """Output of the pure-math IK elbow smoothing solver."""

    bone_l1: float
    bone_l2: float
    max_arm_length: float
    raw_distances: List[float]
    target_distances: List[float]
    clavicle_world_quats: List[Quat]
    clavicle_angles_deg: List[float]
    predicted_shoulder_positions: List[Vec3]
    ik_world_deltas: List[Vec3]
    predicted_target_positions: List[Vec3]
    max_ik_offset: float
    max_clavicle_angle_deg: float
    before_metrics: ArmMetrics
    after_metrics: ArmMetrics


def compute_arm_metrics(
    bone_l1: float,
    bone_l2: float,
    shoulder_positions: Sequence[Vec3],
    target_positions: Sequence[Vec3],
    knee_ratio: float = 0.92,
    elbow_positions: Optional[Sequence[Vec3]] = None,
    flip_angle_thresh_deg: float = 110.0,
    flip_max_elbow_deg: float = 170.0,
) -> ArmMetrics:
    """Evaluate extension ratios, elbow angles, velocities, and pop-spike acceleration."""
    max_len = bone_l1 + bone_l2
    n = len(shoulder_positions)
    if n == 0 or max_len <= EPS:
        return ArmMetrics(
            bone_l1=bone_l1,
            bone_l2=bone_l2,
            max_arm_length=max_len,
            max_extension_ratio=0.0,
            over_knee_frame_count=0,
            near_straight_frame_count=0,
            max_elbow_angle_deg=0.0,
            max_angular_velocity_deg=0.0,
            rms_angular_accel_deg=0.0,
            max_angular_accel_deg=0.0,
        )

    ratios: List[float] = []
    angles_deg: List[float] = []
    over_knee = 0
    near_straight = 0

    for sh, tg in zip(shoulder_positions, target_positions):
        d = vec_dist(sh, tg)
        r = d / max_len
        ratios.append(r)
        if r > knee_ratio:
            over_knee += 1
        if r >= 0.985:
            near_straight += 1
        angles_deg.append(math.degrees(law_of_cosines_elbow_angle(bone_l1, bone_l2, d)))

    velocities = [abs(angles_deg[i + 1] - angles_deg[i]) for i in range(n - 1)]
    accels = [
        abs(angles_deg[i + 1] - 2.0 * angles_deg[i] + angles_deg[i - 1])
        for i in range(1, n - 1)
    ]

    max_vel = max(velocities) if velocities else 0.0
    max_acc = max(accels) if accels else 0.0
    rms_acc = math.sqrt(sum(a * a for a in accels) / len(accels)) if accels else 0.0

    flips = (
        detect_pole_vector_flips(
            shoulder_positions,
            elbow_positions,
            target_positions,
            flip_angle_thresh_deg=flip_angle_thresh_deg,
            flip_max_elbow_deg=flip_max_elbow_deg,
        )
        if elbow_positions is not None
        else []
    )

    return ArmMetrics(
        bone_l1=bone_l1,
        bone_l2=bone_l2,
        max_arm_length=max_len,
        max_extension_ratio=max(ratios),
        over_knee_frame_count=over_knee,
        near_straight_frame_count=near_straight,
        max_elbow_angle_deg=max(angles_deg),
        max_angular_velocity_deg=max_vel,
        rms_angular_accel_deg=rms_acc,
        max_angular_accel_deg=max_acc,
        ratios=ratios,
        elbow_angles_deg=angles_deg,
        pole_flip_indices=flips,
    )


def compute_ik_residual_delta(
    shoulder_pos: Vec3,
    target_pos: Vec3,
    target_dist: float,
) -> Vec3:
    """Compute world-space IK wrist translation delta so ||(target+delta) - shoulder|| == target_dist."""
    vec = vec_sub(target_pos, shoulder_pos)
    cur_dist = vec_len(vec)
    if cur_dist < EPS:
        return (0.0, 0.0, 0.0)
    diff = target_dist - cur_dist
    if abs(diff) < 1e-9:
        return (0.0, 0.0, 0.0)
    direction = vec_scale(vec, 1.0 / cur_dist)
    return vec_scale(direction, diff)


def solve_elbow_smoothing_sequence(
    shoulder_positions: Sequence[Vec3],
    elbow_positions: Sequence[Vec3],
    wrist_positions: Sequence[Vec3],
    target_positions: Sequence[Vec3],
    params: SmoothParams,
    clavicle_positions: Optional[Sequence[Vec3]] = None,
    frames: Optional[Sequence[int]] = None,
) -> SequenceSolveResult:
    """Run full pure-math IK elbow smoothing pipeline across a sampled frame range.

    Pipeline:
    1. Measure robust rigid bone lengths L1, L2 (median across frames).
    2. Compute raw shoulder-to-IK-target distances d_raw(t).
    3. Soft-knee compress d_raw(t) -> d_knee(t) strictly below cap_ratio * L_max.
    4. Convert d_knee(t) -> elbow angle theta_knee(t) via Law of Cosines, apply zero-phase
       Gaussian smoothing in elbow-angle space (where human eye perceives pop/pumping),
       then convert back -> d_filtered(t).
    5. Blend d_knee(t) and d_filtered(t) using a smooth extension-zone activation mask
       so sharply bent gestures stay untouched while extended pumping is completely smoothed.
    6. Apply C2 smootherstep boundary fade-in/out ramps.
    7. Per frame, absorb distance correction via clavicle spherical swing first (when
       clavicle_positions provided), then assign the exact remaining distance delta to
       the IK wrist controller.
    """
    n = len(shoulder_positions)
    if n == 0:
        raise ValueError("Cannot solve empty animation sequence.")
    if not (len(elbow_positions) == n and len(wrist_positions) == n and len(target_positions) == n):
        raise ValueError("Sampled joint/target position lists must have equal length.")
    if clavicle_positions is not None and len(clavicle_positions) != n:
        raise ValueError("clavicle_positions length must match frame count.")

    # 1. Rigid rest bone lengths (immune to auto-stretch spikes if rig stretches past 100%)
    l1_list = [vec_dist(s, e) for s, e in zip(shoulder_positions, elbow_positions)]
    l2_list = [vec_dist(e, w) for e, w in zip(elbow_positions, wrist_positions)]
    l1 = robust_rest_bone_length(l1_list)
    l2 = robust_rest_bone_length(l2_list)
    max_len = l1 + l2
    min_len = abs(l1 - l2)
    if max_len <= EPS:
        raise ValueError("Arm bone length is zero; verify Shoulder/Elbow/Wrist selection.")

    r_cap = clamp(params.cap_ratio, 0.55, 0.999)
    r_knee = clamp(params.knee_ratio, 0.50, r_cap - 1e-4)
    d_cap = r_cap * max_len
    d_min_safe = min_len + 1e-4 * max_len

    # 2. Raw distances
    raw_distances = [vec_dist(s, t) for s, t in zip(shoulder_positions, target_positions)]
    raw_ratios = [d / max_len for d in raw_distances]

    # 3. C2 Soft-Knee compression
    knee_distances = [
        soft_knee_compress(d, max_len, knee_ratio=r_knee, cap_ratio=r_cap)
        for d in raw_distances
    ]

    # 4. Smooth extension-zone activation weight
    # Use a mildly smoothed ratio envelope so activation itself never chatters
    smooth_start = clamp(params.smooth_start_ratio, 0.0, r_knee)
    if smooth_start <= 1e-5:
        zone_weights = [1.0] * n
    else:
        env_sigma = max(1.0, 0.5 * params.gaussian_sigma)
        ratio_env = gaussian_smooth_zero_phase(
            raw_ratios,
            env_sigma,
            wrap=params.loop_mode,
            period_drop_last=True,
        )
        # Transition smoothly from smooth_start up to r_knee
        edge1 = max(smooth_start + 0.05, r_knee)
        zone_weights = [
            smoothstep(smooth_start, edge1, max(r_raw, r_e))
            for r_raw, r_e in zip(raw_ratios, ratio_env)
        ]

    # 5. Frame-range boundary fade (skipped in loop_mode) & protected-frame feathering
    if params.loop_mode:
        fade_weights = [1.0] * n
    else:
        fade_weights = compute_boundary_fade(
            n,
            params.fade_in_frames,
            params.fade_out_frames,
            lock_endpoints=params.lock_boundary_frames,
        )
    if params.protected_frames:
        prot_weights = compute_protected_frame_weights(
            n,
            frames,
            params.protected_frames,
            feather=2,
            wrap=params.loop_mode,
        )
        fade_weights = [fw * pw for fw, pw in zip(fade_weights, prot_weights)]

    # 6. Curvature-minimizing D2-PSOR smoothing in elbow-angle space inside legal corridor
    range_sig_rad = math.radians(max(0.0, params.edge_preserve_deg))
    raw_angles = [law_of_cosines_elbow_angle(l1, l2, min(d, max_len)) for d in raw_distances]
    knee_angles = [law_of_cosines_elbow_angle(l1, l2, d) for d in knee_distances]
    theta_cap = law_of_cosines_elbow_angle(l1, l2, d_cap)
    theta_min_safe = law_of_cosines_elbow_angle(l1, l2, d_min_safe)

    theta_lo: List[float] = []
    theta_hi: List[float] = []
    theta_init: List[float] = []
    for i in range(n):
        fw = fade_weights[i]
        ra = raw_angles[i]
        if fw <= 1e-6:
            theta_lo.append(ra)
            theta_hi.append(ra)
            theta_init.append(ra)
        elif zone_weights[i] <= 1e-6 and raw_distances[i] <= r_knee * max_len:
            theta_lo.append(ra)
            theta_hi.append(ra)
            theta_init.append(ra)
        else:
            t_hi = min(theta_cap, ra + fw * (theta_cap - ra)) if ra > theta_cap else theta_cap
            lo_i = min(theta_min_safe, t_hi)
            hi_i = max(theta_min_safe, t_hi)
            theta_lo.append(lo_i)
            theta_hi.append(hi_i)
            theta_init.append(clamp(ra + fw * (knee_angles[i] - ra), lo_i, hi_i))

    if params.gaussian_sigma > 1e-5 and n >= 3:
        s_norm = clamp(params.gaussian_sigma / 5.0, 0.0, 1.0)
        lam_base = 12.0 * (s_norm ** 1.8)
        lam_list = [lam_base * zone_weights[i] for i in range(n)]
        fid_list = [1.0 - 0.65 * zone_weights[i] * s_norm for i in range(n)]
        theta_final = smooth_angles_d2_psor(
            theta_init,
            theta_lo,
            theta_hi,
            lam_list,
            fidelity_w=fid_list,
            iters=250,
            omega=1.25,
            wrap=params.loop_mode,
            raw_angles=raw_angles,
            range_sigma=range_sig_rad,
        )
    else:
        theta_final = theta_init

    target_distances: List[float] = []
    for i in range(n):
        fw = fade_weights[i]
        if fw <= 1e-6:
            target_distances.append(raw_distances[i])
        else:
            d_from_theta = clamp(distance_from_elbow_angle(l1, l2, theta_final[i]), d_min_safe, d_cap)
            if raw_distances[i] > max_len and fw < 1.0 - 1e-6:
                target_distances.append(raw_distances[i] + fw * (d_from_theta - raw_distances[i]))
            else:
                target_distances.append(d_from_theta)

    # 7. Per-frame clavicle compensation + optional residual IK wrist delta
    use_clav = (
        params.write_clavicle
        and clavicle_positions is not None
        and params.clavicle_share > 1e-6
        and params.max_clavicle_angle_deg > 1e-6
    )

    clav_quats: List[Quat] = []
    clav_angles: List[float] = []
    pred_shoulders: List[Vec3] = []
    ik_deltas: List[Vec3] = []
    pred_targets: List[Vec3] = []

    max_ik_offset = 0.0
    max_clav_angle = 0.0

    for i in range(n):
        p_sh = shoulder_positions[i]
        p_tg = target_positions[i]
        d_cur = raw_distances[i]
        d_des = target_distances[i]

        if use_clav and clavicle_positions is not None:
            q_clav, ang_deg, p_sh_new = solve_clavicle_swing(
                clav_pos=clavicle_positions[i],
                shoulder_pos=p_sh,
                target_pos=p_tg,
                current_dist=d_cur,
                target_dist=d_des,
                clavicle_share=params.clavicle_share,
                max_angle_deg=params.max_clavicle_angle_deg,
            )
        else:
            q_clav, ang_deg, p_sh_new = IDENTITY_QUAT, 0.0, p_sh

        if params.write_ik_translate:
            delta_ik = compute_ik_residual_delta(p_sh_new, p_tg, d_des)
        else:
            delta_ik = (0.0, 0.0, 0.0)
        p_tg_new = vec_add(p_tg, delta_ik)

        clav_quats.append(q_clav)
        clav_angles.append(ang_deg)
        pred_shoulders.append(p_sh_new)
        ik_deltas.append(delta_ik)
        pred_targets.append(p_tg_new)

        ik_mag = vec_len(delta_ik)
        if ik_mag > max_ik_offset:
            max_ik_offset = ik_mag
        if ang_deg > max_clav_angle:
            max_clav_angle = ang_deg

    # Preview metrics incorporate layer_weight so UI stats accurately reflect chosen blend
    lw = clamp(params.layer_weight, 0.0, 1.0)
    if lw < 1.0 - 1e-6:
        eval_shoulders = [
            vec_add(s0, vec_scale(vec_sub(s1, s0), lw))
            for s0, s1 in zip(shoulder_positions, pred_shoulders)
        ]
        eval_targets = [
            vec_add(t0, vec_scale(vec_sub(t1, t0), lw))
            for t0, t1 in zip(target_positions, pred_targets)
        ]
    else:
        eval_shoulders = pred_shoulders
        eval_targets = pred_targets

    before_metrics = compute_arm_metrics(
        l1, l2, shoulder_positions, target_positions, knee_ratio=r_knee, elbow_positions=elbow_positions
    )
    after_metrics = compute_arm_metrics(l1, l2, eval_shoulders, eval_targets, knee_ratio=r_knee)

    return SequenceSolveResult(
        bone_l1=l1,
        bone_l2=l2,
        max_arm_length=max_len,
        raw_distances=raw_distances,
        target_distances=target_distances,
        clavicle_world_quats=clav_quats,
        clavicle_angles_deg=clav_angles,
        predicted_shoulder_positions=pred_shoulders,
        ik_world_deltas=ik_deltas,
        predicted_target_positions=pred_targets,
        max_ik_offset=max_ik_offset * lw,
        max_clavicle_angle_deg=max_clav_angle * lw,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
    )


# ---------------------------------------------------------------------------
# Sparse keyframes-only Cubic Hermite / Bezier curve fitter (pure Python)
# ---------------------------------------------------------------------------

@dataclass
class SparseCurveFit:
    """Result of sparse keyframe selection + least-squares Hermite tangent fitting."""

    key_indices: List[int]
    key_frames: List[int]
    values_per_channel: List[List[float]]
    in_angles_per_channel: List[List[float]]
    out_angles_per_channel: List[List[float]]
    locks_per_channel: List[List[bool]]
    max_fit_error: float
    total_frame_count: int
    used_fallback: bool = False
    fallback_reason: str = ""  # "" | "too_few" | "too_sparse"


def _solve_tridiagonal(
    lower: List[float],
    diag: List[float],
    upper: List[float],
    rhs: List[float],
) -> List[float]:
    """Solve symmetric positive-definite tridiagonal system in O(n) (Thomas algorithm)."""
    n = len(diag)
    if n == 0:
        return []
    if n == 1:
        return [rhs[0] / diag[0] if abs(diag[0]) > 1e-12 else 0.0]

    c_prime = [0.0] * n
    d_prime = [0.0] * n

    denom0 = diag[0] if abs(diag[0]) > 1e-12 else 1e-12
    c_prime[0] = upper[0] / denom0
    d_prime[0] = rhs[0] / denom0

    for i in range(1, n):
        denom = diag[i] - lower[i] * c_prime[i - 1]
        if abs(denom) < 1e-12:
            denom = 1e-12
        c_prime[i] = upper[i] / denom if i < n - 1 else 0.0
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom

    x = [0.0] * n
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def _eval_hermite_segment(
    y0: float,
    y1: float,
    m0: float,
    m1: float,
    dt: float,
    u: float,
) -> float:
    """Evaluate Maya non-weighted Cubic Hermite spline segment at normalized u in [0, 1]."""
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * y0 + h01 * y1 + dt * (h10 * m0 + h11 * m1)


def _slope_to_maya_angle(slope_per_frame: float) -> float:
    """Convert value-per-frame slope to Maya keyTangent angle in degrees (clamped to +/-85 deg)."""
    return clamp(math.degrees(math.atan(slope_per_frame)), -85.0, 85.0)


def _fit_hermite_tangents_1d(
    dense_vals: Sequence[float],
    key_indices: Sequence[int],
    zero_eps: float = 1e-5,
    clamp_overshoot: bool = True,
) -> Tuple[List[float], List[float], List[bool]]:
    """Compute exact least-squares C1 Hermite tangents for a 1D curve on `key_indices`.

    Flat-zero intervals (where every sample has |v| <= zero_eps) receive strictly 0.0
    tangents so inactive regions stay 100% flat without spline overshoot/ringing.
    Active runs solve a strictly positive-definite tridiagonal least-squares system.
    """
    m = len(key_indices)
    if m == 0:
        return [], [], []
    if m == 1:
        return [0.0], [0.0], [True]

    # Identify flat-zero intervals between consecutive keys
    is_zero_seg = [False] * (m - 1)
    for j in range(m - 1):
        a = key_indices[j]
        b = key_indices[j + 1]
        if all(abs(dense_vals[t]) <= zero_eps for t in range(a, b + 1)):
            is_zero_seg[j] = True

    in_slopes = [0.0] * m
    out_slopes = [0.0] * m

    # Estimate finite-difference reference slopes for mild regularization on 1-frame spans
    fd_slopes = [0.0] * m
    n_dense = len(dense_vals)
    for j, idx in enumerate(key_indices):
        if idx == 0:
            fd_slopes[j] = dense_vals[min(1, n_dense - 1)] - dense_vals[0]
        elif idx == n_dense - 1:
            fd_slopes[j] = dense_vals[n_dense - 1] - dense_vals[max(0, n_dense - 2)]
        else:
            fd_slopes[j] = 0.5 * (dense_vals[idx + 1] - dense_vals[idx - 1])

    # Partition into contiguous non-zero active runs of key indices [run_start .. run_end]
    seg_idx = 0
    while seg_idx < m - 1:
        if is_zero_seg[seg_idx]:
            seg_idx += 1
            continue
        run_start = seg_idx
        while seg_idx < m - 1 and not is_zero_seg[seg_idx]:
            seg_idx += 1
        run_end = seg_idx  # inclusive key index
        run_len = run_end - run_start + 1

        lower = [0.0] * run_len
        diag = [0.0] * run_len
        upper = [0.0] * run_len
        rhs = [0.0] * run_len

        reg = 1e-4
        for local_j in range(run_len):
            gj = run_start + local_j
            diag[local_j] = reg
            rhs[local_j] = reg * fd_slopes[gj]

        for local_j in range(run_len - 1):
            a = key_indices[run_start + local_j]
            b = key_indices[run_start + local_j + 1]
            dt = float(b - a)
            ya = dense_vals[a]
            yb = dense_vals[b]
            for t in range(a + 1, b):
                u = (t - a) / dt
                u2 = u * u
                u3 = u2 * u
                h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                h10 = u3 - 2.0 * u2 + u
                h01 = -2.0 * u3 + 3.0 * u2
                h11 = u3 - u2
                a_coeff = dt * h10
                b_coeff = dt * h11
                target = dense_vals[t] - (h00 * ya + h01 * yb)

                diag[local_j] += a_coeff * a_coeff
                diag[local_j + 1] += b_coeff * b_coeff
                cross = a_coeff * b_coeff
                upper[local_j] += cross
                lower[local_j + 1] += cross
                rhs[local_j] += a_coeff * target
                rhs[local_j + 1] += b_coeff * target

        # If a run starts/ends right at a zero-anchor adjacent to a flat-zero segment,
        # clamp that endpoint slope softly to 0 so transition out of flat-zero is C1 smooth.
        if run_start > 0 and is_zero_seg[run_start - 1] and abs(dense_vals[key_indices[run_start]]) <= zero_eps:
            diag[0] = 1.0
            upper[0] = 0.0
            rhs[0] = 0.0
        if run_end < m - 1 and is_zero_seg[run_end] and abs(dense_vals[key_indices[run_end]]) <= zero_eps:
            diag[run_len - 1] = 1.0
            lower[run_len - 1] = 0.0
            rhs[run_len - 1] = 0.0

        slopes = _solve_tridiagonal(lower, diag, upper, rhs)
        for local_j in range(run_len):
            gj = run_start + local_j
            s = slopes[local_j]
            if local_j > 0:
                in_slopes[gj] = s
            if local_j < run_len - 1:
                out_slopes[gj] = s

        # Set outer endpoints cleanly for smooth Maya tangent handles
        if run_start == 0:
            in_slopes[0] = out_slopes[0]
        if run_end == m - 1:
            out_slopes[m - 1] = in_slopes[m - 1]

    # Safety guards: prevent balloon arches across zero-to-zero spans, sign flips, and overshoot
    all_non_neg = all(v >= -zero_eps for v in dense_vals)
    all_non_pos = all(v <= zero_eps for v in dense_vals)

    # Guard A: Force zero tangents on any interval whose endpoints are both ~0.0
    for j in range(m - 1):
        a = key_indices[j]
        b = key_indices[j + 1]
        if abs(dense_vals[a]) <= zero_eps and abs(dense_vals[b]) <= zero_eps:
            out_slopes[j] = 0.0
            in_slopes[j + 1] = 0.0

    # Guard B: Sign-preserving clamp at zero-valued keys
    for j in range(m):
        if abs(dense_vals[key_indices[j]]) <= zero_eps:
            if all_non_neg:
                in_slopes[j] = min(0.0, in_slopes[j])
                out_slopes[j] = max(0.0, out_slopes[j])
            elif all_non_pos:
                in_slopes[j] = max(0.0, in_slopes[j])
                out_slopes[j] = min(0.0, out_slopes[j])

    # Guard C: Per-interval overshoot & sign-flip bisection damping
    if clamp_overshoot:
        for j in range(m - 1):
            a = key_indices[j]
            b = key_indices[j + 1]
            if b - a <= 1:
                continue
            ya = dense_vals[a]
            yb = dense_vals[b]
            dt = float(b - a)
            sec = (yb - ya) / dt
            seg_slice = dense_vals[a : b + 1]
            seg_lo = min(seg_slice)
            seg_hi = max(seg_slice)
            margin = max(1e-4, 0.05 * (seg_hi - seg_lo))
            allowed_lo = 0.0 if all_non_neg else (seg_lo - margin)
            allowed_hi = 0.0 if all_non_pos else (seg_hi + margin)
            lo_lim = allowed_lo - 1e-5
            hi_lim = allowed_hi + 1e-5

            orig_out = out_slopes[j]
            orig_in = in_slopes[j + 1]

            def _interval_ok(m0: float, m1: float) -> bool:
                for t in range(a + 1, b):
                    pv = _eval_hermite_segment(ya, yb, m0, m1, dt, (t - a) / dt)
                    if pv < lo_lim or pv > hi_lim:
                        return False
                return True

            if not _interval_ok(orig_out, orig_in):
                lo_a = 0.0
                hi_a = 1.0
                for _ in range(12):
                    mid_a = 0.5 * (lo_a + hi_a)
                    m0 = sec + mid_a * (orig_out - sec)
                    m1 = sec + mid_a * (orig_in - sec)
                    if _interval_ok(m0, m1):
                        lo_a = mid_a
                    else:
                        hi_a = mid_a
                out_slopes[j] = sec + lo_a * (orig_out - sec)
                in_slopes[j + 1] = sec + lo_a * (orig_in - sec)

    # Keep outer boundary handles clean
    if abs(dense_vals[key_indices[0]]) > zero_eps:
        in_slopes[0] = out_slopes[0]
    else:
        in_slopes[0] = 0.0
    if abs(dense_vals[key_indices[m - 1]]) > zero_eps:
        out_slopes[m - 1] = in_slopes[m - 1]
    else:
        out_slopes[m - 1] = 0.0

    locks = [abs(in_slopes[j] - out_slopes[j]) < 1e-4 for j in range(m)]
    return in_slopes, out_slopes, locks


def _evaluate_fit_errors(
    channels: Sequence[Sequence[float]],
    key_indices: Sequence[int],
    in_slopes_per_ch: Sequence[Sequence[float]],
    out_slopes_per_ch: Sequence[Sequence[float]],
) -> Tuple[float, List[Tuple[int, float, int]]]:
    """Compute global max L2 error and per-interval (interval_idx, max_err, worst_frame_idx)."""
    num_ch = len(channels)
    m = len(key_indices)
    global_max = 0.0
    interval_stats: List[Tuple[int, float, int]] = []

    for j in range(m - 1):
        a = key_indices[j]
        b = key_indices[j + 1]
        if b - a <= 1:
            continue
        dt = float(b - a)
        seg_max = 0.0
        worst_t = a + 1
        for t in range(a + 1, b):
            u = (t - a) / dt
            sq_err = 0.0
            for ch_i in range(num_ch):
                ch = channels[ch_i]
                pred = _eval_hermite_segment(
                    ch[a],
                    ch[b],
                    out_slopes_per_ch[ch_i][j],
                    in_slopes_per_ch[ch_i][j + 1],
                    dt,
                    u,
                )
                diff = pred - ch[t]
                sq_err += diff * diff
            err = math.sqrt(sq_err)
            if err > seg_max:
                seg_max = err
                worst_t = t
        if seg_max > global_max:
            global_max = seg_max
        interval_stats.append((j, seg_max, worst_t))

    return global_max, interval_stats


def fit_sparse_hermite_vector_curve(
    frames: Sequence[int],
    channels: Sequence[Sequence[float]],
    tolerance: float = 0.08,
    mode: str = "sparse_adaptive",
    preferred_frames: Optional[Sequence[int]] = None,
    prefer_existing: bool = True,
    lock_boundaries: bool = True,
) -> SparseCurveFit:
    """Compress a dense multi-channel delta curve into clean synchronized sparse keyframes.

    Modes:
    - "sparse_adaptive": Adaptive Douglas-Peucker refinement + least-squares cubic Hermite
      tangents. Inactive flat-zero regions receive zero extra keys; active zones keep the
      minimum synchronized key set achieving L2 error <= `tolerance` (snapping to existing
      animator keyframes when `prefer_existing=True`).
    - "existing_keys_only": Places keys ONLY on `preferred_frames` inside `frames` (with
      optimal least-squares Hermite tangents). Falls back to "sparse_adaptive" if fewer
      than 2 existing keyframes exist in the range.
    - "every_frame": Keeps every frame (for mocap / exact frame-by-frame baking).
    """
    n = len(frames)
    num_ch = len(channels)
    if n == 0 or num_ch == 0:
        return SparseCurveFit([], [], [[] for _ in range(num_ch)], [[] for _ in range(num_ch)], [[] for _ in range(num_ch)], [[] for _ in range(num_ch)], 0.0, n)

    tol = max(1e-5, float(tolerance))
    frame_to_idx = {int(f): i for i, f in enumerate(frames)}
    pref_indices = sorted({frame_to_idx[int(round(f))] for f in (preferred_frames or []) if int(round(f)) in frame_to_idx})
    pref_set = set(pref_indices)

    def _build_result(
        indices: List[int],
        used_fallback: bool = False,
        fallback_reason: str = "",
    ) -> SparseCurveFit:
        in_all, out_all, lock_all = [], [], []
        for ch in channels:
            in_s, out_s, lk = _fit_hermite_tangents_1d(ch, indices)
            in_all.append(in_s)
            out_all.append(out_s)
            lock_all.append(lk)
        max_err, _ = _evaluate_fit_errors(channels, indices, in_all, out_all)
        return SparseCurveFit(
            key_indices=list(indices),
            key_frames=[int(frames[i]) for i in indices],
            values_per_channel=[[float(ch[i]) for i in indices] for ch in channels],
            in_angles_per_channel=[[_slope_to_maya_angle(s) for s in in_s] for in_s in in_all],
            out_angles_per_channel=[[_slope_to_maya_angle(s) for s in out_s] for out_s in out_all],
            locks_per_channel=lock_all,
            max_fit_error=max_err,
            total_frame_count=n,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    if n == 1:
        return _build_result([0])

    if mode == "every_frame":
        return _build_result(list(range(n)))

    mags = [
        math.sqrt(sum(channels[c][i] * channels[c][i] for c in range(num_ch)))
        for i in range(n)
    ]
    global_peak = max(mags) if mags else 0.0
    fallback_reason = ""

    if mode == "existing_keys_only":
        if len(pref_indices) >= 2:
            chosen_indices = list(pref_indices)
            # When boundaries are locked to 0.0, insert endpoint anchors only if the
            # first/last existing key is non-zero (prevents Maya flat extrapolation shift).
            if lock_boundaries:
                if (
                    chosen_indices[0] != 0
                    and all(abs(ch[0]) <= 1e-6 for ch in channels)
                    and any(abs(ch[chosen_indices[0]]) > 1e-6 for ch in channels)
                ):
                    chosen_indices.insert(0, 0)
                if (
                    chosen_indices[-1] != n - 1
                    and all(abs(ch[n - 1]) <= 1e-6 for ch in channels)
                    and any(abs(ch[chosen_indices[-1]]) > 1e-6 for ch in channels)
                ):
                    chosen_indices.append(n - 1)
            cand = _build_result(chosen_indices, used_fallback=False, fallback_reason="")
            needs_fallback = False
            if global_peak > 1e-5:
                for j in range(len(chosen_indices) - 1):
                    a = chosen_indices[j]
                    b = chosen_indices[j + 1]
                    if mags[a] <= 1e-5 and mags[b] <= 1e-5:
                        if max(mags[a : b + 1]) > max(tol * 2.0, 0.08 * global_peak):
                            needs_fallback = True
                            break
                if cand.max_fit_error > max(tol * 4.0, 0.40 * global_peak):
                    needs_fallback = True
            if not needs_fallback:
                return cand
            mode = "sparse_adaptive"
            used_fallback = True
            fallback_reason = "too_sparse"
            prefer_existing = True
        else:
            # Fallback if target controller has no existing keyframes (e.g. static pinned hand)
            mode = "sparse_adaptive"
            used_fallback = True
            fallback_reason = "too_few"
    else:
        used_fallback = False

    # --- Sparse Adaptive Mode ---
    if global_peak <= 1e-6:
        return _build_result([0, n - 1], used_fallback=used_fallback, fallback_reason=fallback_reason)

    # Identify active segments (mag > 1e-5) and seed exact zero-boundary anchors + peak
    active = [m > 1e-5 for m in mags]
    seed_set = {0, n - 1}
    protected_anchors = {0, n - 1}

    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        seg_start = i
        while i < n and active[i]:
            i += 1
        seg_end = i - 1
        # Zero anchors immediately flanking the active segment keep inactive spans dead-flat
        left_anchor = max(0, seg_start - 1)
        right_anchor = min(n - 1, seg_end + 1)
        seed_set.add(left_anchor)
        seed_set.add(right_anchor)
        protected_anchors.add(left_anchor)
        protected_anchors.add(right_anchor)
        # Seed the segment's peak magnitude frame and protect it from pruning
        peak_idx = max(range(seg_start, seg_end + 1), key=lambda k: mags[k])
        seed_set.add(peak_idx)
        protected_anchors.add(peak_idx)

    key_indices = sorted(seed_set)

    # Adaptive refinement: split only intervals exceeding L2 tolerance
    for _ in range(n):
        in_all, out_all = [], []
        for ch in channels:
            in_s, out_s, _ = _fit_hermite_tangents_1d(ch, key_indices)
            in_all.append(in_s)
            out_all.append(out_s)

        _, interval_stats = _evaluate_fit_errors(channels, key_indices, in_all, out_all)
        new_pts = []
        for seg_j, seg_err, worst_t in interval_stats:
            if seg_err <= tol:
                continue
            a = key_indices[seg_j]
            b = key_indices[seg_j + 1]
            chosen = worst_t
            if prefer_existing and pref_set:
                # Snap onto an existing animator keyframe within +/-2 frames if it captures >=70% of error
                best_pref = None
                best_pref_err = -1.0
                dt = float(b - a)
                for cand in range(max(a + 1, worst_t - 2), min(b, worst_t + 3)):
                    if cand not in pref_set:
                        continue
                    u = (cand - a) / dt
                    sq_e = 0.0
                    for ch_i in range(num_ch):
                        ch = channels[ch_i]
                        pred = _eval_hermite_segment(
                            ch[a], ch[b], out_all[ch_i][seg_j], in_all[ch_i][seg_j + 1], dt, u
                        )
                        d = pred - ch[cand]
                        sq_e += d * d
                    e_cand = math.sqrt(sq_e)
                    if e_cand >= 0.70 * seg_err and e_cand > best_pref_err:
                        best_pref_err = e_cand
                        best_pref = cand
                if best_pref is not None:
                    chosen = best_pref
            new_pts.append(chosen)

        if not new_pts:
            break
        key_indices = sorted(set(key_indices) | set(new_pts))

    # Redundancy prune pass: drop non-anchor interior keys whose removal stays within 0.95 * tol
    if len(key_indices) > 3:
        pruned = list(key_indices)
        idx_pos = 1
        while idx_pos < len(pruned) - 1:
            k_cand = pruned[idx_pos]
            if k_cand in protected_anchors:
                idx_pos += 1
                continue
            trial = pruned[:idx_pos] + pruned[idx_pos + 1:]
            in_t, out_t = [], []
            for ch in channels:
                in_s, out_s, _ = _fit_hermite_tangents_1d(ch, trial)
                in_t.append(in_s)
                out_t.append(out_s)
            trial_err, _ = _evaluate_fit_errors(channels, trial, in_t, out_t)
            if trial_err <= tol * 0.95:
                pruned = trial
            else:
                idx_pos += 1
        key_indices = pruned

    return _build_result(key_indices, used_fallback=used_fallback, fallback_reason=fallback_reason)


# ---------------------------------------------------------------------------
# Pure Stretch Up / Stretch Low Soft-IK Cushion Solver (Zero IK T/R/S edits!)
# ---------------------------------------------------------------------------

@dataclass
class StretchSmoothParams:
    """3 intuitive animator controls for Stretch Up / Stretch Low Soft-IK smoothing."""

    cushion_strength: float = 55.0      # 0..100%: softness entering/leaving straight elbow
    smooth_strength: float = 50.0       # 0..100%: anti-pumping zero-phase smoothing
    max_stretch_pct: float = 3.5        # 0.5..15%: max allowed micro-stretch percentage
    start_angle_deg: Optional[float] = None  # optional explicit start angle; None = auto-link to cushion
    fade_in_frames: int = 3             # boundary smootherstep fade-in frames
    fade_out_frames: int = 3            # boundary smootherstep fade-out frames
    lock_boundary_frames: bool = True   # strictly keep start & end frame delta == 0.0
    loop_mode: bool = False             # seamless wrap padding (overrides boundary lock/fade)
    protected_frames: Tuple[int, ...] = ()  # frames forced to 0.0 delta with +/-2f feather
    edge_preserve_deg: float = 0.0      # optional bilateral range sigma (deg); 0 = disabled
    stretch_up_ratio: float = 0.5       # upper/thigh share of total micro-stretch [0, 1]
    clavicle_share: float = 0.0         # 0..1 fraction of correction absorbed by clavicle first
    max_clavicle_angle_deg: float = 0.0 # soft max clavicle compensation angle (deg)
    layer_weight: float = 1.0           # Additive AnimLayer overall blend [0, 1]
    key_mode: str = "sparse_adaptive"   # "sparse_adaptive" | "existing_keys_only" | "every_frame"
    sparse_tol_pct: float = 0.12        # sparse Hermite fit tolerance (% of rest bone length)
    sparse_rot_tol: float = 0.25        # sparse Hermite tolerance for clavicle rotate (deg)
    prefer_existing_keys: bool = True   # snap sparse keys to existing keyframes when close


@dataclass
class StretchSolveResult:
    """Output of the pure-math Stretch Up / Stretch Low Soft-IK solver."""

    rest_l1: float
    rest_l2: float
    rest_arm_length: float
    delta_l1_cm: List[float]
    delta_l2_cm: List[float]
    applied_stretch_pct: List[float]
    max_stretch_applied_pct: float
    before_angles_deg: List[float]
    after_angles_deg: List[float]
    before_max_angle_deg: float
    after_max_angle_deg: float
    before_straight_count: int
    after_straight_count: int
    straight_frame_indices: List[int]
    before_max_vel_deg: float
    after_max_vel_deg: float
    before_max_pop_deg: float
    after_max_pop_deg: float
    before_rms_pop_deg: float
    after_rms_pop_deg: float
    clavicle_world_quats: List[Quat] = field(default_factory=list)
    clavicle_angles_deg: List[float] = field(default_factory=list)
    predicted_shoulder_positions: List[Vec3] = field(default_factory=list)
    desired_distances_faded: List[float] = field(default_factory=list)
    max_clavicle_angle_deg: float = 0.0
    pole_flip_indices: List[int] = field(default_factory=list)
    fade_weights: List[float] = field(default_factory=list)
    desired_angles_rad: List[float] = field(default_factory=list)


def format_frame_ranges(frames: Sequence[int], max_groups: int = 6) -> str:
    """Format a sorted frame list cleanly as compact ranges like '60~64, 99~115'."""
    if not frames:
        return "无"
    ordered = sorted(set(int(f) for f in frames))
    groups: List[str] = []
    start = prev = ordered[0]
    for f in ordered[1:]:
        if f == prev + 1:
            prev = f
        else:
            groups.append(f"{start}" if start == prev else f"{start}~{prev}")
            start = prev = f
    groups.append(f"{start}" if start == prev else f"{start}~{prev}")
    if len(groups) > max_groups:
        return ", ".join(groups[:max_groups]) + f" 等共 {len(ordered)} 帧"
    return ", ".join(groups)


def _angle_dynamics(angles_deg: Sequence[float]) -> Tuple[float, float, float]:
    """Return (max_velocity_deg, max_accel_pop_deg, rms_accel_deg)."""
    n = len(angles_deg)
    if n < 2:
        return 0.0, 0.0, 0.0
    vels = [abs(angles_deg[i + 1] - angles_deg[i]) for i in range(n - 1)]
    accs = [
        abs(angles_deg[i + 1] - 2.0 * angles_deg[i] + angles_deg[i - 1])
        for i in range(1, n - 1)
    ]
    max_vel = max(vels) if vels else 0.0
    max_acc = max(accs) if accs else 0.0
    rms_acc = math.sqrt(sum(a * a for a in accs) / len(accs)) if accs else 0.0
    return max_vel, max_acc, rms_acc


def _soft_cap_stretch_frac(raw_frac: float, max_frac: float) -> float:
    """Monotonic C1/C2 soft cap approaching `max_frac` without a flat hard-clip corner."""
    if raw_frac <= 1e-6:
        return 0.0
    cap_knee = 0.85 * max_frac
    if raw_frac <= cap_knee:
        return raw_frac
    cap_headroom = max(1e-6, max_frac - cap_knee)
    return cap_knee + cap_headroom * math.tanh((raw_frac - cap_knee) / cap_headroom)


def _compute_auto_stretch_knee_and_cap(
    c_norm: float,
    max_frac: float,
    alpha_rest: float,
    start_angle_deg: Optional[float] = None,
) -> Tuple[float, float]:
    """Compute monotonic (r_knee, r_cap) coupled to cushion_strength and max_stretch_pct."""
    if c_norm <= 1e-4:
        return 0.995, 0.999
    steady_frac = max_frac * (0.28 + 0.54 * c_norm)
    r_cap = clamp(1.0 / (1.0 + steady_frac), 0.78, 0.997)
    if start_angle_deg is not None:
        start_deg = clamp(start_angle_deg, 100.0, 172.0)
        r_knee = clamp(
            distance_from_elbow_angle(alpha_rest, 1.0 - alpha_rest, math.radians(start_deg)),
            0.65,
            0.994,
        )
        r_cap = clamp(max(r_cap, r_knee + 0.002), 0.78, 0.997)
        return r_knee, r_cap

    auto_start_deg = 152.0 - 34.0 * c_norm
    r_knee_want = clamp(
        distance_from_elbow_angle(alpha_rest, 1.0 - alpha_rest, math.radians(auto_start_deg)),
        0.65,
        r_cap - 0.003,
    )
    r_min_at_1 = 1.0 / (1.0 + 0.94 * max_frac)
    lo_k = min(r_knee_want, r_cap - 0.003)
    hi_k = r_cap - 0.002
    if soft_knee_compress(1.0, 1.0, lo_k, r_cap) >= r_min_at_1:
        r_knee = lo_k
    else:
        for _ in range(18):
            mid = 0.5 * (lo_k + hi_k)
            if soft_knee_compress(1.0, 1.0, mid, r_cap) >= r_min_at_1:
                hi_k = mid
            else:
                lo_k = mid
        r_knee = hi_k
    return r_knee, r_cap


def solve_residual_stretch_sequence(
    shoulder_positions: Sequence[Vec3],
    target_positions: Sequence[Vec3],
    l1_list: Sequence[float],
    l2_list: Sequence[float],
    desired_angles_rad: Sequence[float],
    fade_weights: Sequence[float],
    params: StretchSmoothParams,
) -> Tuple[List[float], List[float], List[float]]:
    """Compute smoothed residual micro-stretch (dl1, dl2, fracs) after clavicle compensation."""
    n = len(shoulder_positions)
    if n == 0:
        return [], [], []

    s_norm = clamp(params.smooth_strength / 100.0, 0.0, 1.0)
    max_frac = clamp(params.max_stretch_pct / 100.0, 0.001, 0.25)
    up_ratio = clamp(params.stretch_up_ratio, 0.0, 1.0)
    range_sig_rad = math.radians(max(0.0, params.edge_preserve_deg))
    explicit_start_rad = (
        math.radians(clamp(params.start_angle_deg, 100.0, 172.0))
        if params.start_angle_deg is not None
        else None
    )

    lsums: List[float] = []
    alphas: List[float] = []
    dists: List[float] = []
    theta_ach_list: List[float] = []
    theta_lo: List[float] = []
    theta_hi: List[float] = []
    theta_init: List[float] = []
    w_res: List[float] = []

    for i in range(n):
        l1 = max(EPS, l1_list[i])
        l2 = max(EPS, l2_list[i])
        lsum = l1 + l2
        a = l1 / lsum
        d_ach = vec_dist(shoulder_positions[i], target_positions[i])
        r_ach = d_ach / lsum
        theta_ach = law_of_cosines_elbow_angle(a, 1.0 - a, r_ach)
        fw = fade_weights[i]
        des_ang = desired_angles_rad[i]

        lsums.append(lsum)
        alphas.append(a)
        dists.append(d_ach)
        theta_ach_list.append(theta_ach)

        if fw <= 1e-6 or (explicit_start_rad is not None and theta_ach < explicit_start_rad):
            theta_lo.append(theta_ach)
            theta_hi.append(theta_ach)
            theta_init.append(theta_ach)
            w_res.append(0.0)
        elif explicit_start_rad is None and des_ang >= theta_ach - 1e-7 and theta_ach < math.radians(135.0):
            theta_lo.append(theta_ach)
            theta_hi.append(theta_ach)
            theta_init.append(theta_ach)
            w_res.append(0.0)
        else:
            r_min_i = r_ach / (1.0 + fw * max_frac)
            t_lo = min(law_of_cosines_elbow_angle(a, 1.0 - a, r_min_i), theta_ach)
            t_hi = max(t_lo, min(theta_ach, des_ang))
            t_init = clamp(min(theta_ach, des_ang), t_lo, t_hi)
            theta_lo.append(t_lo)
            theta_hi.append(t_hi)
            theta_init.append(t_init)
            if (t_hi - t_lo > 1e-6) and (des_ang < theta_ach - 1e-7 or theta_ach >= math.radians(145.0)):
                w_res.append(1.0)
            else:
                w_res.append(0.0)

    if s_norm > 1e-5 and n >= 3:
        lam_base = 6.0 * (s_norm ** 1.8)
        lam_res = [lam_base * w_res[i] for i in range(n)]
        fid_res = [1.0 - 0.55 * w_res[i] * s_norm for i in range(n)]
        theta_res = smooth_angles_d2_psor(
            theta_init,
            theta_lo,
            theta_hi,
            lam_res,
            fidelity_w=fid_res,
            iters=120,
            omega=1.25,
            wrap=params.loop_mode,
            raw_angles=theta_ach_list,
            range_sigma=range_sig_rad,
        )
    else:
        theta_res = theta_init

    delta_l1_cm: List[float] = []
    delta_l2_cm: List[float] = []
    final_fracs: List[float] = []
    for i in range(n):
        fw = fade_weights[i]
        if fw <= 1e-6 or theta_res[i] >= theta_ach_list[i] - 1e-7:
            frac = 0.0
        else:
            r_res = distance_from_elbow_angle(alphas[i], 1.0 - alphas[i], theta_res[i])
            raw_frac = max(0.0, (dists[i] / max(1e-6, lsums[i] * r_res)) - 1.0)
            frac = _soft_cap_stretch_frac(raw_frac, max_frac)
        d_total = lsums[i] * frac
        delta_l1_cm.append(d_total * up_ratio)
        delta_l2_cm.append(d_total * (1.0 - up_ratio))
        final_fracs.append(frac)

    return delta_l1_cm, delta_l2_cm, final_fracs


def solve_stretch_cushion_sequence(
    shoulder_positions: Sequence[Vec3],
    elbow_positions: Sequence[Vec3],
    wrist_positions: Sequence[Vec3],
    target_positions: Sequence[Vec3],
    params: StretchSmoothParams,
    clavicle_positions: Optional[Sequence[Vec3]] = None,
    frames: Optional[Sequence[int]] = None,
    base_manual_lengths: Optional[Sequence[float]] = None,
) -> StretchSolveResult:
    """Solve proportional Stretch Up / Stretch Low deltas (optionally preceded by clavicle swing).

    Never alters IK wrist positions: keeps hand 100% locked in place while adding either:
    - pure invisible soft-capped micro-stretch (when `clavicle_positions` is None or share == 0), OR
    - clavicle spherical swing first + smoothed residual micro-stretch for the leftover deficit.
    """
    n = len(shoulder_positions)
    if n == 0:
        raise ValueError("采样帧序列为空。")
    if not (len(elbow_positions) == n and len(wrist_positions) == n and len(target_positions) == n):
        raise ValueError("采样骨骼与控制器坐标数量不一致。")
    if clavicle_positions is not None and len(clavicle_positions) != n:
        raise ValueError("clavicle_positions length must match frame count.")
    if base_manual_lengths is not None and len(base_manual_lengths) != n:
        raise ValueError("base_manual_lengths length must match frame count.")

    l1_list = [vec_dist(s, e) for s, e in zip(shoulder_positions, elbow_positions)]
    l2_list = [vec_dist(e, w) for e, w in zip(elbow_positions, wrist_positions)]
    rest_l1 = robust_rest_bone_length(l1_list)
    rest_l2 = robust_rest_bone_length(l2_list)
    rest_arm = rest_l1 + rest_l2
    if rest_arm <= EPS:
        raise ValueError("测得手臂骨长为 0，请检查肩/肘/腕骨骼选择。")

    c_norm = clamp(params.cushion_strength / 100.0, 0.0, 1.0)
    s_norm = clamp(params.smooth_strength / 100.0, 0.0, 1.0)
    max_frac = clamp(params.max_stretch_pct / 100.0, 0.001, 0.25)

    alpha_rest = rest_l1 / rest_arm
    r_knee, r_cap = _compute_auto_stretch_knee_and_cap(
        c_norm, max_frac, alpha_rest, params.start_angle_deg
    )

    l_sums: List[float] = []
    l_mans: List[float] = []
    alphas: List[float] = []
    dists: List[float] = []
    raw_ratios: List[float] = []
    eff_ratios: List[float] = []
    raw_angles_rad: List[float] = []
    before_angles: List[float] = []

    for i in range(n):
        l1 = max(EPS, l1_list[i])
        l2 = max(EPS, l2_list[i])
        lsum = l1 + l2
        d = vec_dist(shoulder_positions[i], target_positions[i])
        r_cur = d / lsum
        if base_manual_lengths is not None:
            l_man = max(EPS, base_manual_lengths[i])
        elif lsum > 1.002 * rest_arm and r_cur >= 0.998:
            l_man = rest_arm
        else:
            l_man = lsum
        a = l1 / lsum
        ang_rad = law_of_cosines_elbow_angle(a, 1.0 - a, r_cur)

        l_sums.append(lsum)
        l_mans.append(l_man)
        alphas.append(a)
        dists.append(d)
        raw_ratios.append(r_cur)
        eff_ratios.append(d / l_man)
        raw_angles_rad.append(ang_rad)
        before_angles.append(math.degrees(ang_rad))

    # 1. Unified monotonic C2 Soft-Knee cushion on effective pre-auto-stretch ratio
    if c_norm <= 1e-4:
        knee_ratios = [min(r, 0.999) for r in raw_ratios]
    else:
        knee_ratios = [
            min(soft_knee_compress(re, 1.0, knee_ratio=r_knee, cap_ratio=r_cap), rc)
            for re, rc in zip(eff_ratios, raw_ratios)
        ]
    theta_knee = [
        law_of_cosines_elbow_angle(a, 1.0 - a, rk)
        for a, rk in zip(alphas, knee_ratios)
    ]

    # 2. Boundary fade (skipped in loop_mode) + protected-frame feathering
    if params.loop_mode:
        fade_weights = [1.0] * n
    else:
        fade_weights = compute_boundary_fade(
            n,
            params.fade_in_frames,
            params.fade_out_frames,
            lock_endpoints=params.lock_boundary_frames,
        )
    if params.protected_frames:
        prot_weights = compute_protected_frame_weights(
            n,
            frames,
            params.protected_frames,
            feather=2,
            wrap=params.loop_mode,
        )
        fade_weights = [fw * pw for fw, pw in zip(fade_weights, prot_weights)]

    use_clav = (
        clavicle_positions is not None
        and params.clavicle_share > 1e-6
        and params.max_clavicle_angle_deg > 1e-6
    )

    # 3. Activation zone weights & exact physically legal elbow-angle corridor
    if params.start_angle_deg is not None:
        ramp_lo = clamp(params.start_angle_deg, 100.0, 172.0)
        ramp_hi = min(176.0, ramp_lo + 18.0)
        w_zone = [smootherstep(ramp_lo, ramp_hi, ang) for ang in before_angles]
    else:
        ang_env = gaussian_smooth_zero_phase(
            before_angles, 1.8, wrap=params.loop_mode, period_drop_last=True
        )
        knee_deg = math.degrees(law_of_cosines_elbow_angle(alpha_rest, 1.0 - alpha_rest, r_knee))
        smooth_lo = clamp(knee_deg - 12.0, 108.0, 145.0) if c_norm > 1e-4 else (148.0 - 22.0 * s_norm)
        smooth_hi = min(168.0, smooth_lo + 22.0)
        w_zone = [
            smootherstep(smooth_lo, smooth_hi, max(a0, ae))
            for a0, ae in zip(before_angles, ang_env)
        ]

    max_eff_budget = max_frac

    theta_lo: List[float] = []
    theta_hi: List[float] = []
    theta_init: List[float] = []
    for i in range(n):
        fw = fade_weights[i]
        ra = raw_angles_rad[i]
        allow = fw * max(w_zone[i], 1.0 if (c_norm > 1e-4 and eff_ratios[i] > r_knee) else 0.0)
        if fw <= 1e-6 or allow <= 1e-6:
            theta_lo.append(ra)
            theta_hi.append(ra)
            theta_init.append(ra)
        else:
            r_min_i = raw_ratios[i] / (1.0 + allow * max_eff_budget)
            t_lo = min(law_of_cosines_elbow_angle(alphas[i], 1.0 - alphas[i], r_min_i), ra)
            t_hi = ra + fw * (theta_knee[i] - ra) if (c_norm > 1e-4 and eff_ratios[i] > r_knee) else ra
            lo_i = min(t_lo, t_hi)
            hi_i = max(t_lo, t_hi)
            theta_lo.append(lo_i)
            theta_hi.append(hi_i)
            theta_init.append(clamp(ra + fw * (theta_knee[i] - ra), lo_i, hi_i))

    # 4. Zero-phase symmetric D2-PSOR curvature smoothing inside legal corridor
    range_sig_rad = math.radians(max(0.0, params.edge_preserve_deg))
    if s_norm > 1e-5 and n >= 3:
        lam_base = 12.0 * (s_norm ** 1.8)
        lam_list = [lam_base * w_zone[i] for i in range(n)]
        fid_list = [1.0 - 0.65 * w_zone[i] * s_norm for i in range(n)]
        theta_target = smooth_angles_d2_psor(
            theta_init,
            theta_lo,
            theta_hi,
            lam_list,
            fidelity_w=fid_list,
            iters=160,
            omega=1.25,
            wrap=params.loop_mode,
            raw_angles=raw_angles_rad,
            range_sigma=range_sig_rad,
        )
    else:
        theta_target = theta_init

    desired_dists_faded = [
        distance_from_elbow_angle(alphas[i], 1.0 - alphas[i], theta_target[i]) * l_sums[i]
        for i in range(n)
    ]

    up_ratio = clamp(params.stretch_up_ratio, 0.0, 1.0)
    clav_quats: List[Quat] = []
    clav_angles: List[float] = []
    pred_shoulders: List[Vec3] = []
    pred_l1: List[float] = []
    pred_l2: List[float] = []
    max_clav_angle = 0.0

    if use_clav and clavicle_positions is not None:
        for i in range(n):
            q_clav, ang_deg, p_sh_new = solve_clavicle_swing(
                clav_pos=clavicle_positions[i],
                shoulder_pos=shoulder_positions[i],
                target_pos=target_positions[i],
                current_dist=dists[i],
                target_dist=desired_dists_faded[i],
                clavicle_share=params.clavicle_share,
                max_angle_deg=params.max_clavicle_angle_deg,
            )
            clav_quats.append(q_clav)
            clav_angles.append(ang_deg)
            pred_shoulders.append(p_sh_new)
            if ang_deg > max_clav_angle:
                max_clav_angle = ang_deg

            if l_sums[i] > 1.002 * l_mans[i] and raw_ratios[i] >= 0.998:
                l_ach = max(l_mans[i], vec_dist(p_sh_new, target_positions[i]))
                sc = l_ach / l_sums[i]
                pred_l1.append(l1_list[i] * sc)
                pred_l2.append(l2_list[i] * sc)
            else:
                pred_l1.append(l1_list[i])
                pred_l2.append(l2_list[i])

        delta_l1_cm, delta_l2_cm, final_fracs = solve_residual_stretch_sequence(
            shoulder_positions=pred_shoulders,
            target_positions=target_positions,
            l1_list=pred_l1,
            l2_list=pred_l2,
            desired_angles_rad=theta_target,
            fade_weights=fade_weights,
            params=params,
        )
    else:
        clav_quats = [IDENTITY_QUAT] * n
        clav_angles = [0.0] * n
        pred_shoulders = list(shoulder_positions)
        pred_l1 = list(l1_list)
        pred_l2 = list(l2_list)
        delta_l1_cm = []
        delta_l2_cm = []
        final_fracs = []
        for i in range(n):
            fw = fade_weights[i]
            if fw <= 1e-6 or theta_target[i] >= raw_angles_rad[i] - 1e-7:
                frac = 0.0
            else:
                r_tgt = distance_from_elbow_angle(alphas[i], 1.0 - alphas[i], theta_target[i])
                raw_frac = max(0.0, (dists[i] / max(1e-6, l_sums[i] * r_tgt)) - 1.0)
                frac = _soft_cap_stretch_frac(raw_frac, max_frac)
            d_total = l_sums[i] * frac
            delta_l1_cm.append(d_total * up_ratio)
            delta_l2_cm.append(d_total * (1.0 - up_ratio))
            final_fracs.append(frac)

    lw = clamp(params.layer_weight, 0.0, 1.0)
    after_angles: List[float] = []
    for i in range(n):
        p_sh_eval = (
            vec_add(shoulder_positions[i], vec_scale(vec_sub(pred_shoulders[i], shoulder_positions[i]), lw))
            if lw < 1.0 - 1e-6
            else pred_shoulders[i]
        )
        d_eval = vec_dist(p_sh_eval, target_positions[i])
        base_l1_i = l1_list[i] + lw * (pred_l1[i] - l1_list[i])
        base_l2_i = l2_list[i] + lw * (pred_l2[i] - l2_list[i])
        l1_new = base_l1_i + lw * delta_l1_cm[i]
        l2_new = base_l2_i + lw * delta_l2_cm[i]
        after_angles.append(math.degrees(law_of_cosines_elbow_angle(l1_new, l2_new, d_eval)))

    flips = detect_pole_vector_flips(shoulder_positions, elbow_positions, target_positions)

    straight_thresh = 172.0
    straight_indices = [i for i, ang in enumerate(before_angles) if ang >= straight_thresh]
    after_straight_count = sum(1 for ang in after_angles if ang >= straight_thresh)

    b_vel, b_pop, b_rms = _angle_dynamics(before_angles)
    a_vel, a_pop, a_rms = _angle_dynamics(after_angles)

    applied_pct = [100.0 * f * lw for f in final_fracs]

    return StretchSolveResult(
        rest_l1=rest_l1,
        rest_l2=rest_l2,
        rest_arm_length=rest_arm,
        delta_l1_cm=delta_l1_cm,
        delta_l2_cm=delta_l2_cm,
        applied_stretch_pct=applied_pct,
        max_stretch_applied_pct=max(applied_pct) if applied_pct else 0.0,
        before_angles_deg=before_angles,
        after_angles_deg=after_angles,
        before_max_angle_deg=max(before_angles) if before_angles else 0.0,
        after_max_angle_deg=max(after_angles) if after_angles else 0.0,
        before_straight_count=len(straight_indices),
        after_straight_count=after_straight_count,
        straight_frame_indices=straight_indices,
        before_max_vel_deg=b_vel,
        after_max_vel_deg=a_vel,
        before_max_pop_deg=b_pop,
        after_max_pop_deg=a_pop,
        before_rms_pop_deg=b_rms,
        after_rms_pop_deg=a_rms,
        clavicle_world_quats=clav_quats,
        clavicle_angles_deg=clav_angles,
        predicted_shoulder_positions=pred_shoulders,
        desired_distances_faded=desired_dists_faded,
        max_clavicle_angle_deg=max_clav_angle * lw,
        pole_flip_indices=flips,
        fade_weights=list(fade_weights),
        desired_angles_rad=list(theta_target),
    )
