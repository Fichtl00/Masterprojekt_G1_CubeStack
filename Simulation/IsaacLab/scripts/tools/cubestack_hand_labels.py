# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Varianten der Synth-Hand-Labels (SFT-Plan v3, Schritt 3).

Alle Funktionen arbeiten auf 50-Hz-Zeitreihen der Hand-Kommandos in **Env-Reihenfolge**
(``DEX3_ARM_HAND_JOINT_NAMES_ORDERED``, 14:21 links, 21:28 rechts; hier ``hands`` = (T, 14),
0:7 links, 7:14 rechts). Dieselben Funktionen nutzt das Replay (``replay_demos_in_eval_env.py``)
und die Datensatz-Konvertierung, damit Replay-Test und Trainingsdaten identisch sind.

1. ``squeeze``: Wo der Schliessgrad des Kommandos ueber ``th`` liegt, wird das Ziel um ``delta`` rad
   (Euklidisch, in Richtung Offen -> Greifpose) weiter geschlossen. Mit weichem Ein-/Ausblenden
   ueber den Schliessgrad zwischen ``th`` und ``th + 0.2``.
2. ``grip_template``: Halte-Intervalle aus dem Wuerfelzustand (Wuerfel angehoben bis er wieder
   ruht), die haltende Hand = hoeherer mittlerer Schliessgrad. Im Intervall wird das Kommando
   durch eine Real-Greifvorlage ersetzt (Rampen von ``ramp_s`` rein und raus).
3. ``downsample_hands``: 50 -> 30 Hz fuer die Haende: ``linear`` (bisher), ``hold`` (letzter
   50-Hz-Frame vor der Label-Zeit, keine Mittelung) oder ``maxclose`` (Frame mit dem groessten
   Schliessgrad im Fenster des Labels; erhaelt Greif-Spitzen).
"""

from __future__ import annotations

import json

import numpy as np

SIDES = (("left", slice(0, 7)), ("right", slice(7, 14)))


def load_poses(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    return {s: {k: np.asarray(v, dtype=np.float64) for k, v in d[s].items()} for s in ("left", "right")}


def closure(h: np.ndarray, p: dict) -> np.ndarray:
    """h: (T, 7) oder (7,) -> Schliessgrad, 0 = offen, 1 = Greifpose."""
    d = p["grasp"] - p["open"]
    return (np.asarray(h) - p["open"]) @ d / max(float(d @ d), 1e-9)


def squeeze(hands: np.ndarray, poses: dict, delta: float, th: float = 0.5, limits: np.ndarray | None = None) -> np.ndarray:
    out = hands.copy()
    if delta == 0:
        return out
    for side, sl in SIDES:
        p = poses[side]
        d = p["grasp"] - p["open"]
        u = d / max(np.linalg.norm(d), 1e-9)
        w = np.clip((closure(hands[:, sl], p) - th) / 0.2, 0.0, 1.0)
        out[:, sl] += delta * w[:, None] * u[None, :]
    if limits is not None:
        out = np.clip(out, limits[:, 0], limits[:, 1])
    return out


def hold_intervals(cube_pos: np.ndarray, fps: float, lift_dz: float = 0.01, rest_v: float = 0.02,
                   pre_s: float = 0.3) -> list[tuple[int, int, int]]:
    """cube_pos: (T, n_cubes, 3). Liefert (cube, start, end): ``start`` = Anhebe-Beginn - ``pre_s``,
    ``end`` = erster Frame nach dem hoechsten Punkt, ab dem der Wuerfel ruht (Ablage/Loslassen)."""
    T = cube_pos.shape[0]
    out = []
    for c in range(cube_pos.shape[1]):
        z = cube_pos[:, c, 2]
        settle = max(3, int(0.5 * fps))  # Wuerfel fallen beim Start ca. 2 cm auf den Tisch
        z0 = np.min(z[:settle])
        lifted = settle + np.where(z[settle:] - z0 > lift_dz)[0]
        if len(lifted) == 0:
            continue
        s = int(lifted[0])
        v = np.r_[0.0, np.linalg.norm(np.diff(cube_pos[:, c], axis=0), axis=1) * fps]
        peak = s + int(np.argmax(z[s:]))
        n_rest = max(2, int(0.1 * fps))
        e = T - 1
        for t in range(peak, T - n_rest):
            if (v[t:t + n_rest] < rest_v).all():
                e = t
                break
        out.append((c, max(0, s - int(pre_s * fps)), e))
    return out


def grip_template(hands: np.ndarray, cube_pos: np.ndarray, poses: dict, fps: float, ramp_s: float = 0.2,
                  template_key: str = "template", hand_dist: np.ndarray | None = None, held_d: float = 0.075,
                  pre_s: float = 0.3, squeeze_delta: float | None = None, release: str = "rest",
                  open_s: float = 0.3) -> tuple[np.ndarray, list[dict]]:
    """hand_dist: (T, 2, n_cubes) Abstand Hand <-> Wuerfel (aus einem Replay der Demo, ``--hand_dist_logs``).
    Damit wird die haltende Hand als die naechste gewaehlt und das Intervall auf die Frames gekuerzt, in
    denen sie naeher als ``held_d`` ist; Intervalle ohne nahe Hand (geschoben statt gehalten) entfallen.
    Ohne hand_dist: Hand mit hoeherem mittlerem Schliessgrad (unzuverlaessig, nur Notbehelf).
    squeeze_delta: statt der Vorlage in denselben Intervallen ``delta`` (rad) in Schliessrichtung
    (Einheitsvektor Greif- minus Offenpose) addieren; die Synth-Griffform bleibt erhalten.
    release: ``rest`` = Rampe nach dem Intervall-Ende (alt). ``early_open`` = Intervall endet beim
    Loslass-Beginn der Quelle, Rampe endet dort, danach ``open_s`` Sekunden die Real-Offenpose (das
    Synth-Loslassen oeffnet nur bis Schliessgrad ~0,33). Grund: Mit staerkerem Griff zog die Hand
    abgelegte Wuerfel beim Wegfahren wieder vom Turm (R6i, R6t)."""
    out = hands.copy()
    info = []
    n_ramp = max(1, int(round(ramp_s * fps)))
    T = len(hands)
    for c, s, e in hold_intervals(cube_pos, fps, pre_s=pre_s):
        cl = {side: float(closure(hands[s:e + 1, sl], poses[side]).mean()) for side, sl in SIDES}
        if hand_dist is not None:
            lift0 = min(s + int(pre_s * fps), e)
            md = hand_dist[lift0:e + 1, :, c].mean(0)
            h = int(np.argmin(md))
            side = SIDES[h][0]
            near = lift0 + np.where(hand_dist[lift0:e + 1, h, c] < held_d)[0]
            if len(near) == 0:
                info.append({"cube": int(c), "side": side, "skipped": "keine Hand naeher als held_d", "mean_dist": md.round(3).tolist()})
                continue
            e = int(near[-1])
        else:
            side = max(cl, key=cl.get)
        sl = dict(SIDES)[side]
        tpl = poses[side][template_key]
        if release == "early_open":
            # Ende = Beginn des Loslassens in der Quelle (Schliessgrad faellt unter Halte-Median - 0,05)
            lift0 = min(s + int(pre_s * fps), e)
            c_src = closure(hands[:, sl], poses[side])
            hold = float(np.median(c_src[lift0:e + 1]))
            drop = [t for t in range(lift0 + 5, e + 1) if c_src[t] < hold - 0.05]
            if drop:
                e = drop[0]
        w = np.zeros(T)
        w[s:e + 1] = 1.0
        for k in range(1, n_ramp + 1):
            if s - k >= 0:
                w[s - k] = max(w[s - k], 1 - k / (n_ramp + 1))
            if release == "rest" and e + k < T:
                w[e + k] = max(w[e + k], 1 - k / (n_ramp + 1))
        if release == "early_open":
            for k in range(n_ramp):
                if e - k >= s:
                    w[e - k] = min(w[e - k], k / n_ramp)
            o = np.asarray(poses[side]["open"])  # Real-Offenpose (Schliessgrad 0), wird danach auf die Grenzen begrenzt
            n_open = int(round(open_s * fps))
            for k, t in enumerate(range(e + 1, min(e + 1 + n_open + n_ramp, T))):
                a = 1.0 if k < n_open else 1 - (k - n_open + 1) / (n_ramp + 1)  # danach zurueck zur Quelle
                out[t, sl] = (1 - a) * out[t, sl] + a * o
        if squeeze_delta is None:
            out[:, sl] = (1 - w[:, None]) * out[:, sl] + w[:, None] * tpl[None, :]
        else:
            d = poses[side]["grasp"] - poses[side]["open"]
            out[:, sl] += squeeze_delta * w[:, None] * (d / max(np.linalg.norm(d), 1e-9))[None, :]
        info.append({"cube": int(c), "side": side, "start": int(s), "end": int(e), "mean_closure_before": round(cl[side], 3)})
    return out, info


def label_positions(T: int, r: float, phase: str = "dataset") -> np.ndarray:
    """50-Hz-Positionen der 30-Hz-Labels (wie resample_lerobot_synth_fps.py: Label k = Ziel bei (k+1)*r - 1)."""
    K = int(np.floor((T - 1) / r)) + 1
    pos = np.arange(K) * r if phase == "aligned" else (np.arange(K) + 1) * r - 1
    return np.clip(pos, 0, T - 1)


def downsample_hands(hands: np.ndarray, pos: np.ndarray, r: float, variant: str, poses: dict | None = None) -> np.ndarray:
    T = len(hands)
    if variant == "linear":
        return np.stack([np.interp(pos, np.arange(T), hands[:, d]) for d in range(hands.shape[1])], 1)
    if variant == "hold":
        return hands[np.floor(pos + 1e-6).astype(int)]
    if variant == "maxclose":
        assert poses is not None, "maxclose braucht hand_poses"
        out = np.zeros((len(pos), hands.shape[1]))
        for side, sl in SIDES:
            c = closure(hands[:, sl], poses[side])
            for k, p in enumerate(pos):
                lo = int(np.floor(p - r + 1 + 1e-6))
                hi = int(np.floor(p + 1e-6))
                lo = min(max(lo, 0), hi)
                out[k, sl] = hands[lo + int(np.argmax(c[lo:hi + 1])), sl]
        return out
    raise ValueError(variant)


def add_label_args(parser):
    g = parser.add_argument_group("Hand-Label-Varianten (cubestack_hand_labels.py)")
    g.add_argument("--hand_squeeze_label", type=float, default=0.0, help="Squeeze-Offset delta (rad) fuer die Hand-Labels")
    g.add_argument("--hand_squeeze_th", type=float, default=0.5)
    g.add_argument("--hand_squeeze_mode", choices=["closure", "interval"], default="closure",
                   help="closure: Gewicht ueber Schliessgrad > th (bei Synth-Griffen 0,4-0,5 fast nie aktiv); "
                        "interval: in den Halte-Intervallen wie --hand_grip_template (braucht --hand_dist_logs)")
    g.add_argument("--hand_grip_template", action="store_true", default=False,
                   help="Halte-Intervalle mit der Real-Greifvorlage (hand_poses_json: 'template') ueberschreiben")
    g.add_argument("--hand_template_pre_s", type=float, default=0.3,
                   help="Vorlage/Intervall-Squeeze beginnt so viele Sekunden vor dem Anheben (0 = erst ab dem Anheben)")
    g.add_argument("--hand_release", choices=["rest", "early_open"], default="rest",
                   help="Loslassen bei Vorlage/Intervall-Squeeze: rest (Rampe nach Intervall-Ende) oder early_open "
                        "(Rampe bis zum Intervall-Ende, danach 0,3 s Quell-Pose vor dem Griff)")
    g.add_argument("--hand_dist_logs", default=None,
                   help="Replay-Logs (npz je Demo, aus replay_demos_in_eval_env.py --log_dir) fuer die Seitenwahl im Template")
    g.add_argument("--hand_label_resample", choices=["linear", "hold", "maxclose"], default="linear",
                   help="50->30-Hz-Resampling der Hand-Labels (nur mit --label_fps)")
    g.add_argument("--exec_hand_resample", choices=["linear", "hold"], default="linear",
                   help="30->50-Hz-Ausfuehrung der Hand-Labels wie im Executor (nur mit --label_fps)")


def load_hand_dist(log_dir: str | None, name: str, T: int) -> np.ndarray | None:
    """Hand-Wuerfel-Abstaende (T, 2, 3) aus einem Replay-Log ``<log_dir>/<name>.npz`` (auf T aufgefuellt)."""
    import os

    if not log_dir:
        return None
    p = os.path.join(log_dir, f"{name}.npz")
    if not os.path.exists(p):
        print(f"  WARNUNG: kein Replay-Log {p}, Seitenwahl ueber Schliessgrad")
        return None
    d = np.load(p)["dist"]
    if len(d) < T:
        d = np.concatenate([d, np.repeat(d[-1:], T - len(d), 0)])
    return d[:T]


def transform_hand_labels(hands: np.ndarray, cube_pos: np.ndarray | None, poses: dict | None, fps: float, args,
                          limits: np.ndarray | None = None, hand_dist: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """50-Hz-Transformationen (Template, dann Squeeze). Liefert neue Hand-Kommandos und Info."""
    info = {}
    if args.hand_grip_template:
        assert poses is not None and cube_pos is not None
        hands, info["template_intervals"] = grip_template(hands, cube_pos, poses, fps, hand_dist=hand_dist,
                                                          pre_s=getattr(args, "hand_template_pre_s", 0.3),
                                                          release=getattr(args, "hand_release", "rest"))
    if args.hand_squeeze_label and getattr(args, "hand_squeeze_mode", "closure") == "interval":
        assert poses is not None and cube_pos is not None
        new, info["squeeze_intervals"] = grip_template(hands, cube_pos, poses, fps, hand_dist=hand_dist,
                                                       squeeze_delta=args.hand_squeeze_label,
                                                       pre_s=getattr(args, "hand_template_pre_s", 0.3),
                                                       release=getattr(args, "hand_release", "rest"))
        if limits is not None:
            # Nur veraenderte Frames begrenzen: Die Synth-Offenpose (0 rad) liegt bei Daumen2/Fingerspitzen
            # 0,088 rad ausserhalb der Sim-Grenzen; ein globales Clipping wuerde sie mitveraendern (R6-Befund).
            changed = np.abs(new - hands).max(1, keepdims=True) > 1e-9
            new = np.where(changed, np.clip(new, limits[:, 0], limits[:, 1]), new)
        hands = new
    elif args.hand_squeeze_label:
        assert poses is not None
        hands = squeeze(hands, poses, args.hand_squeeze_label, args.hand_squeeze_th, limits)
    return hands, info
