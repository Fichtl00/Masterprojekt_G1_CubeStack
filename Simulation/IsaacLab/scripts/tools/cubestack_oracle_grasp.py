# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Oracle-Greifen fuer die Diagnose (SFT-Plan v3, Schritt 4): Das Modell steuert die Arme, eine
Regel steuert die Haende.

* Schliessen: Die Hand schliesst auf ``sim_grasp`` (Median der kommandierten Handziele beim Anheben in
  den erfolgreichen Replays, ``hand_poses.json``), sobald ein noch nicht abgelegter Wuerfel naeher als
  ``close_d`` an einem Handglied ist. Der Plan nennt 3 cm zur Handflaeche; gemessen wird hier der
  Abstand Handglied-Ursprung <-> Wuerfelzentrum, der beim Halten bei 4-6 cm liegt (R3b), daher 5 cm.
* Oeffnen: wenn der gehaltene Wuerfel ueber seinem Ziel steht (xy < ``place_xy``, Hoehe ueber
  Zielhoehe < ``place_dz``). Ziele: rot -> Stack-Band, gelb -> auf rot, gruen -> auf gelb.
  Danach gilt der Wuerfel als abgelegt und loest kein erneutes Schliessen aus.
* Fehlgriff: Ist der Wuerfel ``miss_steps`` Schritte nach dem Schliessen nicht angehoben und die Hand
  weiter als ``miss_d`` entfernt, oeffnet die Hand wieder (sonst schiebt sie mit geschlossener Hand).
  Geschlossen wird erst, wenn die Hand ``close_steps`` Schritte in Folge nah genug ist, und nicht in den
  ersten ``settle_steps`` Schritten (dort sind die Koerperpositionen noch veraltet; O3 v1 schloss deshalb
  schon in Schritt 2-4).
* Sonst: offene Hand = Hand-Startpose der Env (``DATASET_INIT_STATE``).

Hohe Erfolgsrate -> die Arme sind gut genug, das Problem liegt in der Hand-Vorhersage.
Niedrige Erfolgsrate -> auch Anfahren/Ablegen ist zu ungenau.
"""

from __future__ import annotations

import numpy as np

from cubestack_chunk_executor import HAND_SLICES
from cubestack_phase_metrics import CUBES

STACK_BAND_XY = np.array([0.35, 0.0])  # STACK_BAND_POS der JointSpaceV2-Env
TABLE_CUBE_Z = 0.84  # Ruhehoehe eines Wuerfels auf dem Tisch (Zentrum)


class OracleGrasp:
    def __init__(self, phases, hand_poses: dict, open_pose: np.ndarray, close_d: float = 0.05,
                 place_xy: float = 0.025, place_dz: float = 0.015, cube_size: float = 0.04, release_steps: int = 25,
                 close_steps: int = 5, miss_d: float = 0.07, miss_steps: int = 30, settle_steps: int = 25):
        self.ph = phases
        self.grasp = {s: np.asarray(hand_poses[s]["sim_grasp"]) for s in ("left", "right")}
        self.open = {s: np.asarray(open_pose[HAND_SLICES[s]]) for s in ("left", "right")}
        self.close_d, self.place_xy, self.place_dz, self.cube_size = close_d, place_xy, place_dz, cube_size
        self.release_steps = release_steps
        self.close_steps, self.miss_d, self.miss_steps = close_steps, miss_d, miss_steps
        self.settle_steps = settle_steps
        self.reset()

    def reset(self):
        self.held = {"left": None, "right": None}
        self.placed = set()
        self.cooldown = {"left": 0, "right": 0}
        self.near_run = {"left": 0, "right": 0}
        self.held_for = {"left": 0, "right": 0}
        self.events = []

    def _target(self, c: int, cubes: np.ndarray):
        if c == 0:
            return STACK_BAND_XY, TABLE_CUBE_Z
        return cubes[c - 1, :2], cubes[c - 1, 2] + self.cube_size

    def apply(self, step: int, a: np.ndarray) -> np.ndarray:
        cubes = self.ph._cube_pos()
        dist = self.ph._hand_cube_dist(cubes)
        a = a.copy()
        for h, side in enumerate(("left", "right")):
            if self.cooldown[side] > 0:
                self.cooldown[side] -= 1
            c = self.held[side]
            if c is not None:
                self.held_for[side] += 1
                txy, tz = self._target(c, cubes)
                lifted = cubes[c, 2] > TABLE_CUBE_Z + 0.01
                if (self.held_for[side] >= self.miss_steps and not lifted and dist[h, c] > self.miss_d):
                    self.held[side] = None
                    self.cooldown[side] = self.release_steps
                    self.events.append((step, side, "miss", CUBES[c]))
                elif np.linalg.norm(cubes[c, :2] - txy) < self.place_xy and cubes[c, 2] - tz < self.place_dz \
                        and self.held_for[side] >= self.miss_steps:
                    self.held[side] = None
                    self.placed.add(c)
                    self.cooldown[side] = self.release_steps
                    self.events.append((step, side, "open", CUBES[c]))
            elif self.cooldown[side] == 0 and step >= self.settle_steps:
                free = [k for k in range(len(CUBES)) if k not in self.placed and k not in self.held.values()]
                if free:
                    k = min(free, key=lambda k: dist[h, k])
                    self.near_run[side] = self.near_run[side] + 1 if dist[h, k] < self.close_d else 0
                    if self.near_run[side] >= self.close_steps:
                        self.held[side] = k
                        self.held_for[side] = 0
                        self.near_run[side] = 0
                        self.events.append((step, side, "close", CUBES[k]))
            a[HAND_SLICES[side]] = self.grasp[side] if self.held[side] is not None else self.open[side]
        return a
