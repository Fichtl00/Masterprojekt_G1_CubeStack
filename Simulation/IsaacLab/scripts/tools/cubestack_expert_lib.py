"""Gemeinsame Bausteine des Skript-Experten (Expertenphase E1-E4): IK, Greifstrategien, Spiegelung.

Nach dem AppLauncher importieren (pinocchio, numpy). Die Werte stammen aus cubestack_scripted_grasp.py
(E1, Gate-Laeufe) und den Kinematik-Pruefungen pad_search*.py / orient_search*.py / mirror_check2.py.
"""

from __future__ import annotations

import numpy as np

try:  # pinocchio nur fuer IK/Slerp; Konstanten und hand_pose auch ohne (Host-Auswertung)
    import pinocchio as pin
except ImportError:  # pragma: no cover
    pin = None

ARM = {"left": slice(0, 7), "right": slice(7, 14)}
HAND = {"left": slice(14, 21), "right": slice(21, 28)}
PREFIX = "g1_29dof_with_hand_rev_1_0_"
MIRROR = np.diag([1.0, -1.0, 1.0])  # Spiegelung an der x-z-Ebene des Roboters

# Pad-Pinch-Strategien, rechte Hand, Env-Reihenfolge thumb_0..2, index_0..1, middle_0..1.
# close: Schliesspose (Pads gegenueber, Spalt ~4 cm); pre: Vorform-Delta auf close (thumb_0 fest);
# rot: Zusatzdrehung rpy [Grad] auf die Demo-Orientierung; tcp: IK-Punkt zwischen den Pads.
# E1 (Physik B, 20 Versuche, Gier +-20 Grad): pad_middle 20/20 (Schlupf max 0,05 cm),
# pad_index 20/20 (Schlupf max 0,06 cm).
STRATEGIES = {
    "pad_middle": dict(tcp="thumb_middle", close=[-0.349, -0.26, 0.0, 0.307, 0.208, 1.571, 0.0],
                       pre=[0.0, 0.6, 0.0, 0.0, 0.0, -1.2, 0.0], rot=[-30.0, -15.0, 15.0]),
    "pad_index": dict(tcp="thumb_index", close=[-0.947, -0.654, 0.0, 0.873, 0.776, 0.0, 0.0],
                      pre=[0.0, 0.6, 0.0, -0.9, 0.0, 0.0, 0.0], rot=[-60.0, -15.0, 15.0]),
}

# Linke Hand = Spiegelbild der rechten (mirror_check2.py, Restfehler 0): linke Env-Reihenfolge ist
# thumb_0..2, middle_0..1, index_0..1; links[j] = SIGN[j] * rechts[MAP[j]].
HAND_MAP = [0, 1, 2, 5, 6, 3, 4]
HAND_SIGN = np.array([1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])

# Kontaktpunkte der Fingerspitzen im Gliedrahmen (m), rechte Hand aus der E1.1-Diagnose; links gespiegelt (y).
TIP_OFFSET = {
    "right": {"thumb_2": np.array([-0.0033, 0.0363, -0.0110]),
              "index_1": np.array([0.0473, 0.0029, 0.0011]),
              "middle_1": np.array([0.0473, 0.0029, 0.0011])},
}
TIP_OFFSET["left"] = {k: v * np.array([1.0, -1.0, 1.0]) for k, v in TIP_OFFSET["right"].items()}


def hand_pose(right_q, side: str) -> np.ndarray:
    """Handpose (7, rechte Env-Reihenfolge) fuer die gewuenschte Seite (links gespiegelt)."""
    r = np.asarray(right_q, dtype=float)
    if side == "right":
        return r.copy()
    return HAND_SIGN * r[HAND_MAP]


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    return R0 @ pin.exp3(s * pin.log3(R0.T @ R1))


class ArmIK:
    """Gedaempfte Least-Squares-IK fuer ein Handgelenk; Ziel im Becken-Rahmen (= Modell-Ursprung)."""

    def __init__(self, urdf: str, joint_names):
        self.m = pin.buildModelFromUrdf(urdf)
        self.d = self.m.createData()
        jid = lambda n: self.m.getJointId(n)  # noqa: E731
        self.qi = [self.m.joints[jid(n)].idx_q for n in joint_names[:14]]
        self.vi = [self.m.joints[jid(n)].idx_v for n in joint_names[:14]]
        self.qh = [self.m.joints[jid(n)].idx_q for n in joint_names[14:]]
        self.frame = {s: self.m.getFrameId(f"{PREFIX}{s}_wrist_yaw_link") for s in ("left", "right")}
        self.lo = self.m.lowerPositionLimit[self.qi]
        self.hi = self.m.upperPositionLimit[self.qi]

    def tips_in_wrist(self, hand_q: np.ndarray, side: str) -> dict:
        q = pin.neutral(self.m)
        q[self.qh[HAND[side].start - 14:HAND[side].stop - 14]] = hand_q
        pin.framesForwardKinematics(self.m, self.d, q)
        W = self.d.oMf[self.frame[side]]
        return {k: W.actInv(self.d.oMf[self.m.getFrameId(f"{PREFIX}{side}_hand_{k}_link")].act(t))
                for k, t in TIP_OFFSET[side].items()}

    def tcp_in_wrist(self, hand_q: np.ndarray, side: str, mode: str) -> np.ndarray:
        t = self.tips_in_wrist(hand_q, side)
        other = {"thumb_index": t["index_1"], "thumb_middle": t["middle_1"],
                 "thumb_fingers": 0.5 * (t["index_1"] + t["middle_1"])}[mode]
        return 0.5 * (t["thumb_2"] + other)

    def fk(self, arm_q: np.ndarray, side: str) -> pin.SE3:
        q = pin.neutral(self.m)
        q[self.qi] = arm_q
        pin.framesForwardKinematics(self.m, self.d, q)
        return self.d.oMf[self.frame[side]].copy()

    def solve(self, arm_q: np.ndarray, side: str, target: pin.SE3, iters: int = 5, damp: float = 1e-3,
              w_rot: float = 0.5) -> tuple[np.ndarray, float]:
        q = pin.neutral(self.m)
        q[self.qi] = arm_q
        cols = [self.vi[i] for i in range(14)][ARM[side]]
        idx = [self.qi[i] for i in range(14)][ARM[side]]
        err = np.inf
        for _ in range(iters):
            pin.framesForwardKinematics(self.m, self.d, q)
            cur = self.d.oMf[self.frame[side]]
            e = pin.log6(cur.actInv(target)).vector
            e[3:] *= w_rot
            err = float(np.linalg.norm(target.translation - cur.translation))
            J = pin.computeFrameJacobian(self.m, self.d, q, self.frame[side], pin.LOCAL)[:, cols]
            J[3:] *= w_rot
            dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
            q[idx] = np.clip(q[idx] + dq, self.lo[ARM[side]], self.hi[ARM[side]])
        pin.framesForwardKinematics(self.m, self.d, q)
        err = float(np.linalg.norm(target.translation - self.d.oMf[self.frame[side]].translation))
        return q[self.qi].copy(), err


def grid_frame(env) -> np.ndarray:
    """2x2-Raster aus Kopf- und Handgelenkkameras."""
    ob = env.obs_buf["policy"]

    def img(k):
        x = ob[k][0].cpu().numpy()
        if x.shape[0] in (3, 4):
            x = np.transpose(x[:3], (1, 2, 0))
        if x.dtype != np.uint8:
            x = (x * 255 if x.max() <= 1.0 else x).clip(0, 255).astype(np.uint8)
        return x[..., :3]

    top = np.concatenate([img("cam_left_high"), img("cam_right_high")], axis=1)
    bot = np.concatenate([img("cam_left_wrist"), img("cam_right_wrist")], axis=1)
    return np.concatenate([top, bot], axis=0)
