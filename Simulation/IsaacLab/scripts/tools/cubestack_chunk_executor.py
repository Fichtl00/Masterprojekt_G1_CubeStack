# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gemeinsame Action-Chunk-Ausfuehrung fuer die CubeStack-Closed-Loop-Evals (GR00T, UnifoLM-VLA).

Ein Policy-Server liefert pro Anfrage einen Chunk von H Gelenkzielen im Zeittakt seiner
Trainingsdaten (``policy_fps``). Die Eval-Env laeuft mit ``env_fps`` (CubeStack: seit 2026-12-14 30 Hz, vorher 50 Hz). Der
Executor entscheidet, wann neu angefragt wird, und liefert pro Env-Schritt ein Gelenkziel
(28 Werte in Env-Reihenfolge: 0:14 Arme, 14:21 linke Hand, 21:28 rechte Hand):

1. **Zeit-Resampling**: Der Chunk wird von ``policy_fps`` auf ``env_fps`` umgerechnet, Arme linear.
   Fuer die Haende waehlt ``hand_resample`` zwischen ``linear`` und ``hold``. ``hold`` haelt jeden
   Policy-Schritt, bis der naechste beginnt; das flacht kurze Greif-Spitzen nicht ab.
   Ohne Resampling spielt die Sim einen 30-Hz-Chunk 1,67x zu schnell ab.
2. **Ausfuehrungshorizont** ``exec_horizon`` (in Policy-Schritten): nach so vielen Schritten
   wird neu geplant (receding horizon), auch wenn der Chunk laenger ist.
3. **Temporal Ensembling** (ACT, Zhao et al. 2023): alle noch gueltigen Chunks, die den
   aktuellen Zeitpunkt abdecken, werden mit ``w_i = exp(-m * i)`` gemittelt (i=0: aeltester
   Chunk). ``m=None``: aus.
4. **EMA** (``ema_alpha`` < 1) auf das Ergebnis, wie in den bisherigen Sweeps.
5. **Hand-Modus** ``hand_mode``: ``ensemble`` (Default, bisheriges Verhalten) wendet 3./4. auch auf
   die Haende an. ``latest`` nimmt fuer die Haende immer den neuesten Chunk ohne Ensembling/EMA.
   Mittelung zwischen "offen" und "zu" erzeugt sonst halb geschlossene Haende.
6. **Hand-Thresholding** (optional, ``hand_poses``): Pro Hand wird der Schliessgrad
   ``c = <h - open, grasp - open> / |grasp - open|^2`` berechnet. Mit Hysterese (schliessen ab
   ``close_th``, oeffnen unter ``open_th``) geht entweder die Greif- oder die Offen-Pose an die Sim.

``raw_action(step)`` liefert den neuesten Chunk-Wert ohne 3.-6., damit die Eval loggen kann, was
das Modell vorhergesagt hat und was tatsaechlich an die Sim ging.
"""

from __future__ import annotations

import json
import math

import numpy as np

ARMS = slice(0, 14)
HANDS = slice(14, 28)
HAND_SLICES = {"left": slice(14, 21), "right": slice(21, 28)}


def hand_closure(h: np.ndarray, open_pose: np.ndarray, grasp_pose: np.ndarray) -> float:
    """Schliessgrad einer Hand (7 Gelenke): 0 = offen, 1 = Greifpose, Projektion auf die Verbindungslinie."""
    d = grasp_pose - open_pose
    return float(np.dot(h - open_pose, d) / max(np.dot(d, d), 1e-9))


def load_hand_poses(path: str) -> dict:
    """JSON mit {"left": {"open": [7], "grasp": [7]}, "right": {...}} in Env-Reihenfolge (aus cubestack_data_diff.py)."""
    with open(path) as f:
        d = json.load(f)
    return {s: {k: np.asarray(d[s][k], dtype=np.float64) for k in ("open", "grasp")} for s in ("left", "right")}


class ChunkExecutor:
    def __init__(
        self,
        env_fps: float,
        policy_fps: float,
        exec_horizon: int,
        temporal_ensemble_m: float | None = None,
        ema_alpha: float = 1.0,
        hand_mode: str = "ensemble",
        hand_resample: str = "linear",
        hand_poses: dict | None = None,
        hand_close_th: float = 0.6,
        hand_open_th: float = 0.4,
        hand_squeeze_delta: float = 0.0,
    ):
        assert hand_mode in ("ensemble", "latest") and hand_resample in ("linear", "hold")
        self.env_fps = env_fps
        self.policy_fps = policy_fps
        self.exec_horizon = exec_horizon
        self.m = temporal_ensemble_m
        self.ema_alpha = ema_alpha
        self.hand_mode = hand_mode
        self.hand_resample = hand_resample
        self.hand_poses = hand_poses
        self.hand_close_th = hand_close_th
        self.hand_open_th = hand_open_th
        self.hand_squeeze_delta = hand_squeeze_delta
        if hand_poses is not None:
            # Greifziel = Greifpose + delta (rad, Euklidisch) weiter in Schliessrichtung
            self.grasp_target = {}
            for side, p in hand_poses.items():
                d = p["grasp"] - p["open"]
                self.grasp_target[side] = p["grasp"] + hand_squeeze_delta * d / max(np.linalg.norm(d), 1e-9)
        self.replan_every = max(1, int(round(exec_horizon * env_fps / policy_fps)))
        self.reset()

    def reset(self):
        self.chunks: list[tuple[int, np.ndarray]] = []  # (start_step, chunk at env rate)
        self.last_query = None
        self.prev_action = None
        self.hand_closed = {"left": False, "right": False}

    def resample(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float64)
        if math.isclose(self.policy_fps, self.env_fps):
            return chunk
        h = chunk.shape[0]
        n_env = int(math.floor((h - 1) * self.env_fps / self.policy_fps + 1e-9)) + 1
        t_pol = np.arange(h) / self.policy_fps
        t_env = np.arange(n_env) / self.env_fps
        out = np.stack([np.interp(t_env, t_pol, chunk[:, d]) for d in range(chunk.shape[1])], axis=1)
        if self.hand_resample == "hold":
            idx = np.minimum(np.floor(t_env * self.policy_fps + 1e-9).astype(int), h - 1)
            out[:, HANDS] = chunk[idx][:, HANDS]
        return out

    def needs_query(self, step: int) -> bool:
        if self.last_query is None:
            return True
        if step - self.last_query >= self.replan_every:
            return True
        start, chunk = self.chunks[-1]
        return step - start >= len(chunk)

    def add_chunk(self, step: int, chunk: np.ndarray):
        self.chunks.append((step, self.resample(chunk)))
        self.last_query = step
        if self.m is None:
            self.chunks = self.chunks[-1:]

    def raw_action(self, step: int) -> np.ndarray:
        """Neuester Chunk an diesem Schritt (nach Resampling, ohne Ensembling/EMA/Thresholding)."""
        start, chunk = self.chunks[-1]
        return chunk[min(step - start, len(chunk) - 1)].astype(np.float32)

    def action(self, step: int) -> np.ndarray:
        self.chunks = [(s, c) for s, c in self.chunks if step - s < len(c)]
        latest = self.chunks[-1][1][step - self.chunks[-1][0]]
        if self.m is None:
            a = latest.copy()
        else:
            preds = np.stack([c[step - s] for s, c in self.chunks])  # aeltester zuerst
            w = np.exp(-self.m * np.arange(len(preds)))
            a = (w[:, None] * preds).sum(0) / w.sum()
        if self.ema_alpha < 1.0 and self.prev_action is not None:
            a = self.ema_alpha * a + (1.0 - self.ema_alpha) * self.prev_action
        if self.hand_mode == "latest":
            a[HANDS] = latest[HANDS]
        self.prev_action = a.copy()  # EMA-Gedaechtnis ohne Thresholding
        if self.hand_poses is not None:
            for side, sl in HAND_SLICES.items():
                p = self.hand_poses[side]
                c = hand_closure(a[sl], p["open"], p["grasp"])
                if self.hand_closed[side] and c < self.hand_open_th:
                    self.hand_closed[side] = False
                elif not self.hand_closed[side] and c > self.hand_close_th:
                    self.hand_closed[side] = True
                a[sl] = self.grasp_target[side] if self.hand_closed[side] else p["open"]
        return a.astype(np.float32)

    def describe(self) -> dict:
        return {
            "env_fps": self.env_fps,
            "policy_fps": self.policy_fps,
            "exec_horizon": self.exec_horizon,
            "replan_every_env_steps": self.replan_every,
            "temporal_ensemble_m": self.m,
            "ema_alpha": self.ema_alpha,
            "hand_mode": self.hand_mode,
            "hand_resample": self.hand_resample,
            "hand_threshold": None if self.hand_poses is None
            else {"close_th": self.hand_close_th, "open_th": self.hand_open_th, "squeeze_delta": self.hand_squeeze_delta},
        }


def add_executor_args(parser):
    parser.add_argument(
        "--policy_fps",
        type=float,
        default=None,
        help="Zeittakt der Trainingsdaten des Modells (real Unitree: 30, Synth-Teleop: 50). "
        "Default: Env-Takt (kein Resampling, bisheriges Verhalten).",
    )
    parser.add_argument(
        "--temporal_ensemble_m",
        type=float,
        default=None,
        help="ACT-Temporal-Ensembling-Gewicht m (z.B. 0.01); None = aus. Sinnvoll mit kleinem --action_horizon.",
    )
    parser.add_argument("--hand_mode", choices=["ensemble", "latest"], default="ensemble",
                        help="ensemble: TE/EMA auch auf Haende (bisher); latest: Haende immer aus dem neuesten Chunk")
    parser.add_argument("--hand_resample", choices=["linear", "hold"], default="linear",
                        help="Resampling der Hand-Dims: linear (bisher) oder zero-order hold")
    parser.add_argument("--hand_threshold_json", type=str, default=None,
                        help="Offen-/Greifpose je Hand (Env-Reihenfolge) -> binaeres Hand-Thresholding mit Hysterese")
    parser.add_argument("--hand_close_th", type=float, default=0.6)
    parser.add_argument("--hand_open_th", type=float, default=0.4)
    parser.add_argument("--hand_squeeze_delta", type=float, default=0.0,
                        help="Thresholding: Greifziel um delta rad ueber die Greifpose hinaus schliessen")


def build_executor(args, env_fps: float) -> ChunkExecutor:
    return ChunkExecutor(
        env_fps=env_fps,
        policy_fps=args.policy_fps or env_fps,
        exec_horizon=args.action_horizon,
        temporal_ensemble_m=args.temporal_ensemble_m,
        ema_alpha=args.action_smoothing_alpha,
        hand_mode=args.hand_mode,
        hand_resample=args.hand_resample,
        hand_poses=load_hand_poses(args.hand_threshold_json) if args.hand_threshold_json else None,
        hand_close_th=args.hand_close_th,
        hand_open_th=args.hand_open_th,
        hand_squeeze_delta=args.hand_squeeze_delta,
    )


def motion_metrics(q: np.ndarray, actions: np.ndarray, env_fps: float) -> dict:
    """Ruckel-Kennzahlen der Arme (Gelenke 0:14) aus erreichtem Zustand und kommandierten Zielen."""
    out = {}
    if len(q) >= 3:
        arm = q[:, :14]
        vel = np.diff(arm, axis=0) * env_fps
        jerk = np.diff(arm, n=3, axis=0) * env_fps**3 if len(q) >= 4 else np.zeros((1, 14))
        out["arm_vel_rms"] = float(np.sqrt((vel**2).mean()))
        out["arm_jerk_rms"] = float(np.sqrt((jerk**2).mean()))
    if len(actions) >= 2:
        jumps = np.abs(np.diff(actions[:, :14], axis=0)).max(axis=1)
        out["arm_target_jump_max"] = float(jumps.max())
        out["arm_target_jump_p99"] = float(np.percentile(jumps, 99))
    return out
