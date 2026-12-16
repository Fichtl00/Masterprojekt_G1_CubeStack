# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Phasen-Metriken fuer CubeStack (G1 Dex3): wie weit kommt eine Episode?

Phasen (jeweils erster Schritt, an dem sie erreicht wird; -1 = nie). Alle Phasen zaehlen erst nach
``settle_steps`` (die Wuerfel werden ca. 2,3 cm ueber dem Tisch gespawnt und fallen ~5 Schritte;
im ersten Schritt nach dem Reset sind die Koerperpositionen teils noch nicht aktualisiert).

* ``reach`` / ``contact``: Ein Handglied ist naeher als ``reach_d`` / ``contact_d`` an einem
  Wuerfelzentrum -- **aber erst, nachdem sich diese Hand von ihrer Startposition wegbewegt hat**
  (mittlere Handglied-Position > ``moved_d`` vom Stand nach dem Einschwingen). In der Unitree-Startpose
  liegt die rechte Hand schon fast am roten Wuerfel; ohne diese Regel waeren beide Phasen trivial.
* ``grip_closed`` (Review 2026-12-13, an der **Real**-Greifform kalibriert): Das an die Sim gesendete
  Hand-Kommando hat Schliessgrad >= ``grip_closure_th`` (0,7; Real-Griff: Median 0,96, Synth-Demos
  erreichen ihn praktisch nie) **und** Daumen plus mindestens ein Finger (Zeige- oder Mittelfinger)
  derselben Hand beruehren denselben Wuerfel, ``grip_steps`` Schritte ohne Unterbrechung (0,3 s).
  Beruehrung = Kontaktkraft > ``contact_force_n`` aus Isaac-Lab-ContactSensoren an den Handgliedern,
  gefiltert auf die Wuerfel (``cubestack_contacts.py``, nur Messung, Physik unveraendert). Ohne
  Kontaktsensoren wird ``grip_closed`` nicht bewertet (``grip_closed_available = False``).
  ``max_pinch_s``: laengste Phase mit Daumen+Finger-Kontakt unabhaengig vom Schliessgrad (zeigt
  Synth-artige Griffe mit halb offener Hand).
* ``lift``: Ein Wuerfel liegt mehr als ``lift_dz`` ueber seiner Ruhehoehe, die naechste Hand ist im
  Kontaktabstand, ihr Zustands-Schliessgrad >= ``lift_closure_th`` und ein Finger wird vom Wuerfel
  blockiert (max. |Kommando - Zustand| >= ``force_gap``), ``hold_steps`` Schritte ohne Unterbrechung
  (0,2 s). Kalibriert an den Replays R3b (Fingerluecke p25/p50 = 0,029/0,067 rad, Haltephasen
  p10/p50 = 7/41 Schritte, Zustands-Schliessgrad p5 = 0,36). ``lift`` sagt nicht, ob die Hand aktiv
  geschlossen hat -- dafuer ``grip_closed``.
* ``place_2`` / ``place_3``: gelb auf rot / zusaetzlich gruen auf gelb (xy < 3 cm, Hoehenversatz =
  Kantenlaenge ± 1 cm, = Erfolgsbedingung ``cubes_stacked_trihand``).

Kalibrierung der Abstaende (R3b, beim Anheben): Handglied-Ursprung <-> Wuerfelzentrum p5/p50/p95 =
4,0 / 4,9 / 6,1 cm -> ``contact_d`` = 6,5 cm, ``reach_d`` = 8 cm.

Die Env setzt sich im Schritt der Erfolgs-Termination automatisch zurueck: Der Aufrufer muss
``mark_success(step)`` aufrufen. ``recompute(npz)`` wertet gespeicherte Episoden-Logs mit denselben
Regeln neu aus (Kontakt- und Handpositions-Logs nur in Logs ab 2026-12-13 abends).
Spaeter als Reward-/Erfolgsterme pro Stufe fuer RL wiederverwendbar.
"""

from __future__ import annotations

import numpy as np

CUBES = ("cube_red", "cube_yellow", "cube_green")  # Stapelreihenfolge unten -> oben
PHASES = ("reach", "contact", "grip_closed", "lift", "place_2", "place_3")
DEFAULTS = dict(cube_size=0.04, reach_d=0.08, contact_d=0.065, moved_d=0.03, lift_closure_th=0.36, lift_dz=0.02,
                settle_steps=25, force_gap=0.02, hold_steps=10, grip_closure_th=0.7, grip_steps=15, step_dt=0.02)


def _stacked(lower: np.ndarray, upper: np.ndarray, size: float, xy_th=0.03, h_th=0.01) -> bool:
    return bool(np.linalg.norm(upper[:2] - lower[:2]) < xy_th and abs((upper[2] - lower[2]) - size) < h_th)


def _closure(h, p):
    d = p["grasp"] - p["open"]
    return float(np.dot(np.asarray(h) - p["open"], d) / max(float(np.dot(d, d)), 1e-9))


class _Rules:
    """Zustand und Regeln (ohne Env), gemeinsam fuer Live-Tracking und Offline-Neuberechnung."""

    def _init_rules(self, hand_poses, **kw):
        self.hand_poses = hand_poses
        for k, v in DEFAULTS.items():
            setattr(self, k, kw.get(k, v))
        # Schrittzahl-Defaults sind fuer 50 Hz (step_dt 0,02 s) festgelegt; bei anderem Takt (Eval-Env
        # seit 2026-12-14 30 Hz) auf dieselbe Dauer in Sekunden umrechnen, sofern nicht explizit gesetzt.
        for k in ("settle_steps", "hold_steps", "grip_steps"):
            if k not in kw:
                setattr(self, k, max(1, int(round(DEFAULTS[k] * DEFAULTS["step_dt"] / self.step_dt))))

    def _reset_rules(self, z0):
        self.first = {p: -1 for p in PHASES}
        self.z0 = np.asarray(z0, dtype=float).copy()
        self.max_lift = 0.0
        self.n_updates = 0
        self.hold_run = np.zeros(len(CUBES), dtype=int)
        self.max_hold = 0
        self.grip_run = np.zeros((2, len(CUBES)), dtype=int)
        self.pinch_run = np.zeros((2, len(CUBES)), dtype=int)
        self.max_grip = 0
        self.max_pinch = 0
        self.hand0 = None
        self.moved = np.zeros(2, dtype=bool)
        self.contacts_seen = False

    def _flags(self, step, cubes, dist, closure, gap=(np.nan, np.nan), cmd_closure=(np.nan, np.nan),
               contacts=None, hand_pos=None):
        """contacts: (2 Haende, 2 [Daumen, Finger], n_cubes) bool; hand_pos: (2, 3) mittlere Handglied-Position."""
        self.n_updates += 1
        settled = self.n_updates > self.settle_steps
        if not settled:
            self.z0 = np.minimum(self.z0, cubes[:, 2])
        if hand_pos is not None:
            if self.n_updates == self.settle_steps or self.hand0 is None:
                self.hand0 = np.asarray(hand_pos, dtype=float).copy()
            elif settled:
                self.moved |= np.linalg.norm(np.asarray(hand_pos) - self.hand0, axis=1) > self.moved_d
        else:
            self.moved[:] = True  # alte Logs ohne Handpositionen: wie bisher

        near = dist.min(axis=1)  # pro Hand naechster Wuerfel
        flags = {
            "reach": bool(any(self.moved[h] and near[h] < self.reach_d for h in range(2))),
            "contact": bool(any(self.moved[h] and near[h] < self.contact_d for h in range(2))),
        }

        # grip_closed: Kommando-Schliessgrad >= 0,7 + Daumen- und Fingerkontakt am selben Wuerfel, 0,3 s
        grip = False
        if contacts is not None:
            self.contacts_seen = True
            contacts = np.asarray(contacts, dtype=bool)
            for h in range(2):
                for c in range(len(CUBES)):
                    pinch = settled and contacts[h, 0, c] and contacts[h, 1, c]
                    self.pinch_run[h, c] = self.pinch_run[h, c] + 1 if pinch else 0
                    ok = pinch and np.isfinite(cmd_closure[h]) and cmd_closure[h] >= self.grip_closure_th
                    self.grip_run[h, c] = self.grip_run[h, c] + 1 if ok else 0
                    grip |= self.grip_run[h, c] >= self.grip_steps
            self.max_grip = max(self.max_grip, int(self.grip_run.max()))
            self.max_pinch = max(self.max_pinch, int(self.pinch_run.max()))
        flags["grip_closed"] = grip

        dz = cubes[:, 2] - self.z0
        held = []
        for i in range(len(CUBES)):
            h = int(np.argmin(dist[:, i]))
            ok = settled and dz[i] > self.lift_dz and dist[h, i] < self.contact_d
            if ok and self.hand_poses is not None and np.isfinite(closure[h]):
                ok = closure[h] >= self.lift_closure_th
            if ok and np.isfinite(gap[h]):
                ok = gap[h] >= self.force_gap
            self.hold_run[i] = self.hold_run[i] + 1 if ok else 0
            if self.hold_run[i] >= self.hold_steps:
                held.append(i)
            self.max_hold = max(self.max_hold, int(self.hold_run[i]))
        flags["lift"] = bool(held)
        if held:
            self.max_lift = max(self.max_lift, float(dz[held].max()))
        flags["place_2"] = _stacked(cubes[0], cubes[1], self.cube_size)
        flags["place_3"] = flags["place_2"] and _stacked(cubes[1], cubes[2], self.cube_size)
        for p, v in flags.items():
            if v and settled and self.first[p] < 0:
                self.first[p] = step

    def mark_success(self, step: int):
        """Erfolgs-Termination: alle Phasen ausser ``grip_closed`` gelten als erreicht (die Env ist danach
        schon zurueckgesetzt). ``grip_closed`` bewertet die Greifform und wird nicht nachgetragen."""
        for p in PHASES:
            if p != "grip_closed" and self.first[p] < 0:
                self.first[p] = step

    def summary(self) -> dict:
        out = {f"phase_{p}": self.first[p] >= 0 for p in PHASES}
        out.update({f"phase_{p}_step": self.first[p] for p in PHASES})
        out["grip_closed_available"] = bool(self.contacts_seen)
        out["max_lift_m"] = round(self.max_lift, 4)
        out["max_hold_s"] = round(self.max_hold * self.step_dt, 2)
        out["max_grip_closed_s"] = round(self.max_grip * self.step_dt, 2)
        out["max_pinch_s"] = round(self.max_pinch * self.step_dt, 2)
        out["hand_moved"] = self.moved.tolist()
        out["phase_thresholds"] = {k: getattr(self, k) for k in DEFAULTS}
        if getattr(self, "log", None) and self.log.get("dist"):
            out["min_hand_cube_dist_m"] = round(float(np.min(self.log["dist"])), 4)
            clo = np.asarray(self.log.get("closure", []), dtype=float)
            if clo.size and np.isfinite(clo).any():
                out["max_closure"] = [round(float(np.nanmax(clo[:, h])), 3) for h in range(2)]
            cc = np.asarray(self.log.get("cmd_closure", []), dtype=float)
            if cc.size and np.isfinite(cc).any():
                out["max_cmd_closure"] = [round(float(np.nanmax(cc[:, h])), 3) for h in range(2)]
        return out


class PhaseTracker(_Rules):
    def __init__(self, env, hand_poses: dict | None = None, contacts=None, **kw):
        """contacts: optional ``cubestack_contacts.FingerContacts``."""
        self.env = env
        self.scene = env.scene
        self.robot = env.scene["robot"]
        names = self.robot.body_names
        self.hand_ids = {s: [i for i, n in enumerate(names) if n.startswith(f"{s}_hand_")] for s in ("left", "right")}
        assert all(self.hand_ids.values()), f"keine Hand-Links gefunden: {names}"
        kw.setdefault("step_dt", float(getattr(env, "step_dt", 0.02)))
        self._init_rules(hand_poses, **kw)
        self.contacts = contacts
        self.reset()

    def reset(self):
        self._reset_rules(self._cube_pos()[:, 2])
        self.log = {k: [] for k in ("dist", "cube_pos", "closure", "cmd_closure", "finger_gap", "contacts", "hand_pos")}

    def _cube_pos(self) -> np.ndarray:
        origin = self.scene.env_origins[0]
        return np.stack([(self.scene[c].data.root_pos_w[0] - origin).cpu().numpy() for c in CUBES])

    def _hand_points(self, side):
        return (self.robot.data.body_pos_w[0, self.hand_ids[side]] - self.scene.env_origins[0]).cpu().numpy()

    def _hand_cube_dist(self, cubes: np.ndarray) -> np.ndarray:
        """(2 Haende, 3 Wuerfel): minimaler Abstand Handglied <-> Wuerfelzentrum."""
        out = np.zeros((2, len(CUBES)))
        for h, side in enumerate(("left", "right")):
            pts = self._hand_points(side)
            out[h] = np.linalg.norm(pts[:, None, :] - cubes[None, :, :], axis=-1).min(axis=0)
        return out

    def update(self, step: int, q_env: np.ndarray, a_env: np.ndarray | None = None):
        """q_env: (28,) erreichter Gelenkzustand, a_env: (28,) an die Sim kommandiertes Ziel (Env-Reihenfolge)."""
        from cubestack_chunk_executor import HAND_SLICES

        cubes = self._cube_pos()
        dist = self._hand_cube_dist(cubes)
        sides = ("left", "right")
        closure = cmd_closure = gap = (np.nan, np.nan)
        if self.hand_poses is not None:
            closure = tuple(_closure(q_env[HAND_SLICES[s]], self.hand_poses[s]) for s in sides)
            if a_env is not None:
                cmd_closure = tuple(_closure(a_env[HAND_SLICES[s]], self.hand_poses[s]) for s in sides)
        if a_env is not None:
            gap = tuple(float(np.abs(a_env[HAND_SLICES[s]] - q_env[HAND_SLICES[s]]).max()) for s in sides)
        contacts = self.contacts.read() if self.contacts is not None else None
        hand_pos = np.stack([self._hand_points(s).mean(0) for s in sides])
        for k, v in (("dist", dist), ("cube_pos", cubes), ("closure", closure), ("cmd_closure", cmd_closure),
                     ("finger_gap", gap), ("hand_pos", hand_pos)):
            self.log[k].append(v)
        if contacts is not None:
            self.log["contacts"].append(contacts)
        self._flags(step, cubes, dist, closure, gap, cmd_closure, contacts, hand_pos)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.log.items() if len(v)}


class _Offline(_Rules):
    def __init__(self, hand_poses=None, **kw):
        self._init_rules(hand_poses, **kw)


def recompute(npz_path: str, success_step: int | None = None, **thresholds) -> dict:
    """Phasen aus einem Episoden-Log neu berechnen. Nutzt, was im Log steht: ``dist``, ``cube_pos``,
    ``closure``; Greifkraft aus ``q`` + ``a`` (Eval) bzw. ``q`` + ``targets`` (Replay) oder
    ``finger_gap``; ``cmd_closure``, ``contacts``, ``hand_pos`` (neuere Logs). Der letzte Schritt nach
    einer Termination zeigt schon den Reset-Zustand und wird ignoriert."""
    z = np.load(npz_path)
    cube, dist, clo = z["cube_pos"], z["dist"], z["closure"]
    n = len(cube) - 1 if len(cube) > 1 else len(cube)
    a = z["a"] if "a" in z else z["targets"] if "targets" in z else None
    q = z["q"] if "q" in z else None
    gap = np.full((n, 2), np.nan)
    if "finger_gap" in z:
        gap[:] = z["finger_gap"][:n]
    elif a is not None and q is not None:
        m = min(n, len(a), len(q))
        gap[:m] = np.stack([np.abs(a[:m, 14:21] - q[:m, 14:21]).max(1), np.abs(a[:m, 21:28] - q[:m, 21:28]).max(1)], 1)
    cmd = z["cmd_closure"][:n] if "cmd_closure" in z else np.full((n, 2), np.nan)
    con = z["contacts"][:n] if "contacts" in z else None
    hp = z["hand_pos"][:n] if "hand_pos" in z else None
    t = _Offline(hand_poses=True if np.isfinite(clo).any() else None, **thresholds)
    t._reset_rules(cube[0, :, 2])
    t.log = {"dist": list(dist[:n]), "closure": list(clo[:n]), "cmd_closure": list(cmd)}
    for k in range(n):
        t._flags(k + 1, cube[k], dist[k], clo[k], gap[k], cmd[k], None if con is None else con[k],
                 None if hp is None else hp[k])
    if success_step is not None and success_step >= 0:
        t.mark_success(success_step)
    return t.summary()


def phase_rates(episodes: list[dict]) -> dict:
    """Anteil der Episoden, die jede Phase erreichen (fuer die Zusammenfassung)."""
    n = max(len(episodes), 1)
    return {p: round(sum(bool(e.get(f"phase_{p}")) for e in episodes) / n, 3) for p in PHASES}
