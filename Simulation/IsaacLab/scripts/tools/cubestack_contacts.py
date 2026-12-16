# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Finger-Wuerfel-Kontakte fuer die Phasenmetrik ``grip_closed`` (nur Messung).

``add_finger_contact_sensors(env_cfg)`` schaltet am Roboter die PhysX-Kontaktberichte ein
(``activate_contact_sensors``, aendert die Dynamik nicht -- geprueft per Replay, siehe
``Dokumentation/Training/experiments.md``) und haengt je Hand einen ``ContactSensor`` an alle
``<side>_hand_*``-Glieder, gefiltert auf die drei Wuerfel. Muss vor ``gym.make`` aufgerufen werden.

``FingerContacts(env).read()`` liefert ein (2 Haende, 2 [Daumen, Finger], 3 Wuerfel)-Array:
True, wenn ein Daumenglied (``thumb``) bzw. ein Zeige-/Mittelfingerglied (``index``/``middle``)
den Wuerfel mit mehr als ``force_n`` Newton beruehrt. Handflaeche zaehlt nicht.
"""

from __future__ import annotations

import numpy as np

SIDES = ("left", "right")
CUBE_PRIMS = ("{ENV_REGEX_NS}/CubeRed", "{ENV_REGEX_NS}/CubeYellow", "{ENV_REGEX_NS}/CubeGreen")


def add_finger_contact_sensors(env_cfg):
    from isaaclab.sensors import ContactSensorCfg

    env_cfg.scene.robot.spawn.activate_contact_sensors = True
    for side in SIDES:
        setattr(env_cfg.scene, f"contact_{side}_hand", ContactSensorCfg(
            # Die Handglieder liegen im G1-Dex3-USD unter Robot/<side>_hand/<side>_hand_*_link
            prim_path="{ENV_REGEX_NS}/Robot/" + side + "_hand/" + side + "_hand_.*_link",
            filter_prim_paths_expr=list(CUBE_PRIMS),
            update_period=0.0,
            history_length=1,
        ))


class FingerContacts:
    def __init__(self, env, force_n: float = 0.05):
        self.sensors = {s: env.scene[f"contact_{s}_hand"] for s in SIDES}
        self.force_n = force_n
        self.groups = {}
        for s, sen in self.sensors.items():
            names = sen.body_names
            self.groups[s] = (
                [i for i, n in enumerate(names) if "thumb" in n],
                [i for i, n in enumerate(names) if "index" in n or "middle" in n],
            )
            assert all(self.groups[s]), f"Daumen-/Fingerglieder nicht gefunden: {names}"

    def read(self) -> np.ndarray:
        out = np.zeros((2, 2, len(CUBE_PRIMS)), dtype=bool)
        for h, s in enumerate(SIDES):
            fm = self.sensors[s].data.force_matrix_w[0]  # (Glieder, Wuerfel, 3)
            f = fm.norm(dim=-1).cpu().numpy() > self.force_n
            for g, ids in enumerate(self.groups[s]):
                out[h, g] = f[ids].any(axis=0)
        return out
