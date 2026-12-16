# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


'''Cube-Stacking Eval-Umgebung mit G1 + Dex3-Hand, direkte Gelenkwinkel-Steuerung
(kein Pink-IK), speziell fuer das Testen des vortrainierten UniFolm-VLA.

V2 ggue. fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace.py: visuelle
Angleichung an ein Referenzfoto der echten Roboterhaende (schwarze Dex3-Hand statt
weisses Nucleus-Standardasset, helleres/staerker ausgeleuchtetes Tischmaterial, +
schwarzes Stapel-Band als Platzier-Landmarke wie im Foto). Hintergrund: das
UniFolm-VLA-Backbone ist eingefroren und wurde ausschliesslich auf echten
Kamerabildern trainiert -- ein Closed-Loop-Testlauf mit dem unveraenderten (weissen,
dunkleren) Sim-Rendering zeigte 0/5 Erfolge trotz korrekt gefixter Reset-Pose/Action-
Offsets (siehe cube_stack_eval_env.md), moeglicher Sim-zu-Real-Bildverteilungs-Gap.
Reine Optik-/Material-Aenderungen, Action-/Beobachtungsformat UNVERAENDERT identisch
zu ...CubeStack_JointSpace.py.

Dritte Variante neben:
- fixed_base_upper_body_ik_g1_env_cfg_CubeStack.py (Dex3 + Pink-IK/6D-Pose, fuer GR00T --
  bleibt UNVERAENDERT, siehe Dokumentation/Simulation/cube_stack_eval_env.md).
- fixed_base_upper_body_ik_g1_env_cfg_CubeStack_ParallelGripper.py (Dex1-Parallelgreifer +
  Gelenkwinkel-Steuerung).

GRUNDLAGE (per LeRobot-Dataset-Metadaten des Nutzers verifiziert, nicht geraten -- siehe
Dokumentation/Simulation/cube_stack_eval_env.md fuer das vollstaendige Metadaten-JSON):
Der UniFolm-VLA-Checkpoint wurde auf einem Datensatz trainiert, dessen
`observation.state`- UND `action`-Feld exakt 28-dim sind, mit expliziter Namensliste:

    14 Arm-Gelenke (7 pro Seite, IN DIESER REIHENFOLGE):
      {Left,Right}ShoulderPitch, {Left,Right}ShoulderRoll, {Left,Right}ShoulderYaw,
      {Left,Right}Elbow, {Left,Right}WristRoll, {Left,Right}WristPitch,
      {Left,Right}WristYaw
    14 Dex3-Fingergelenke (7 pro Hand, ASYMMETRISCHE Reihenfolge links/rechts!):
      links:  Thumb0, Thumb1, Thumb2, Middle0, Middle1, Index0, Index1
      rechts: Thumb0, Thumb1, Thumb2, Index0,  Index1,  Middle0, Middle1

KEINE Taille im Datensatz (nur 28 = 14+14, keine 3 Taille-Gelenke) und KEIN
EE-Pose-Format -- der Datensatz bestaetigt damit die Nutzer-Aussage: dieser
UniFolm-VLA-Checkpoint ist echtes rohes Joint-Space (nicht das generische
`EE_R6_G1`-Pose-Encoding, das an anderer Stelle im unifolm-vla-Repo als Default fuer den
"g1_stack_block"-Datensatznamen registriert ist -- dieser konkrete Checkpoint/Datensatz
verwendet offenbar eine andere/eigene Konfiguration).

WICHTIG -- Reihenfolge ist sicherheitsrelevant, nicht nur kosmetisch: `JointPositionActionCfg`
ordnet das Aktions-/Beobachtungs-Array standardmaessig (`preserve_order=False`) nach der
INTERNEN Gelenkreihenfolge der Artikulation, NICHT nach der Reihenfolge der uebergebenen
`joint_names`-Liste (siehe isaaclab.utils.string.resolve_matching_names). Deshalb hier
`preserve_order=True` gesetzt und `DEX3_ARM_HAND_JOINT_NAMES_ORDERED` als exakte,
literale Gelenknamen-Liste (keine gruppierenden Regexe wie ".*_shoulder_pitch_joint")
in GENAU der oben dokumentierten Datensatz-Reihenfolge definiert. Fuer die
Beobachtungsseite (`observation.state`-Aequivalent) sorgt die eigene Funktion
`get_ordered_joint_pos` (per Namens-Index-Lookup, nicht ueber find_joints) fuer dieselbe
garantierte Reihenfolge.

Kein Hand-Tracking-/Motion-Controller-Teleop verdrahtet (wie bei der
ParallelGripper-Variante): ohne Pink-IK gibt es keinen eingebauten Retargeter, der
Hand-Tracking-Posen auf rohe Gelenkwinkel abbildet. Diese Env ist fuer skriptgesteuerte
Policy-Evaluation gedacht, nicht fuer Teleoperation.

Kamera-/Szenen-Setup 1:1 von fixed_base_upper_body_ik_g1_env_cfg_CubeStack.py uebernommen
(gleicher Roboter G1_29DOF_CFG/Dex3-USD, dort bereits per Teleop erfolgreich getestet).
Kamera-Namen (cam_left_high/cam_right_high/cam_left_wrist/cam_right_wrist) stimmen 1:1
mit den `observation.images.*`-Keys des Trainings-Datensatzes ueberein -- keine Anpassung
noetig.

Vorbereitet, NOCH NICHT ausgefuehrt/getestet.
'''

import os
import sys

import numpy as np
import torch

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomanipulation.pick_place import mdp as locomanip_mdp
from isaaclab_tasks.manager_based.manipulation.pick_place import mdp as manip_mdp

from isaaclab_assets.robots.unitree import G1_29DOF_CFG

from . import g1_dex3_cubestack_visuals as visuals

##
# Action/Observation-Gelenkreihenfolge -- EXAKT wie im LeRobot-Trainingsdatensatz des
# UniFolm-VLA-Checkpoints (observation.state/action, beide 28-dim, siehe Docstring oben).
# Literale Gelenknamen (keine gruppierenden Regexe) + preserve_order=True in ActionsCfg,
# damit die Reihenfolge garantiert der Datensatz-Reihenfolge entspricht und nicht der
# internen Artikulations-Gelenkreihenfolge (Isaac Lab Default ohne preserve_order).
##

DEX3_ARM_HAND_JOINT_NAMES_ORDERED: list[str] = [
    # Arme (14) -- {Left,Right}ShoulderPitch/Roll/Yaw, Elbow, WristRoll/Pitch/Yaw
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    # Dex3-Finger (14) -- ACHTUNG asymmetrisch: links Thumb->Middle->Index,
    # rechts Thumb->Index->Middle (exakt wie im Datensatz-Schema, nicht vereinheitlichen!)
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
]


def get_ordered_joint_pos(env, joint_names_ordered: list[str]) -> torch.Tensor:
    """Gibt robot.joint_pos in EXAKT der uebergebenen Reihenfolge zurueck (per
    Namens-Index-Lookup) -- im Gegensatz zu ``find_joints()``/``get_robot_joint_state()``,
    die ohne ``preserve_order=True`` nach der internen Artikulations-Gelenkreihenfolge
    sortieren, nicht nach der Reihenfolge der uebergebenen Liste."""
    robot = env.scene["robot"]
    joint_ids = [robot.data.joint_names.index(name) for name in joint_names_ordered]
    return robot.data.joint_pos[:, joint_ids]

##
# Konstanten - Wuerfel (identisch zur Pink-IK-CubeStack-Variante, siehe dortigen Kommentar)
##

# V2: Tisch-/Wuerfel-/Band-Geometrie sowie Roboter-Pose 1:1 aus
# fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py uebernommen (Nutzer-Hinweis: an der
# tatsaechlichen Teleop-Aufnahme-Env orientieren, dort wurden auch die realen Trainingsdaten
# aufgezeichnet -- Layout entspricht dem Referenzfoto). WICHTIG: 1_cube_stack.py spawnt den
# Roboter OHNE die 90-Grad-Rotation von G1_29DOF_CFG (pos=(0,0,0.85), rot=identity statt
# pos=(0,0,0.75), rot 90 Grad um Z) -- die alten JointSpace-eigenen Tisch-/Wuerfelwerte
# (PACKING_TABLE_POS/CUBE_TABLE_HEIGHT-basiert) waren auf DIESE andere Konvention
# ausgerichtet und daher mit den 1_cube_stack-Koordinaten nicht mischbar. Robot-Pose-
# Override siehe SceneCfg.__post_init__ unten.
CUBE_SIZE: float = 0.04
# Wuerfel-Physik identisch zur Aufnahme-Env 1_cube_stack (dort sind die Demos entstanden).
# Bis 2026-12-13 hier 0.1 kg und Reibung 1.0/0.8 -- doppelt so schwer, ein Drittel der Reibung:
# selbst ein perfektes Demo-Replay liess die Wuerfel aus der Dex3-Hand rutschen.
CUBE_MASS: float = 0.05
CUBE_STATIC_FRICTION: float = 3.0
CUBE_DYNAMIC_FRICTION: float = 2.5
# Tisch wie im realen Aufbau: roboternahe Kante bei x=0.20 (im realen Kopfkamerabild direkt
# unter den Haenden sichtbar, davor Boden), ferne Kante bei x=1.3 kurz vor der Wand, 1.4 m breit,
# Oberflaeche z=0.82. Wuerfel liegen in allen Teleop-Demos bei x=0.29..0.46 -> weiterhin auf dem
# Tisch. (Bis 2026-12-13: Kante bei x=0.1, 0.8 m tief, Mitte x=0.5.)
TABLE_SIZE: tuple[float, float, float] = (1.1, 1.4, 0.87)
TABLE_POS: tuple[float, float, float] = (0.75, 0.0, 0.385)  # Tischoberflaeche bei z=0.82

CUBE_RED_INIT_POS: list[float] = [0.34, -0.15, 0.865]
CUBE_GREEN_INIT_POS: list[float] = [0.36, 0.0, 0.865]
CUBE_YELLOW_INIT_POS: list[float] = [0.34, 0.15, 0.865]

TASK_DESCRIPTION: str = "Stack the red cube on the yellow cube, then stack the green cube on top."

##
# V2-Ergaenzung: Stapel-Band
##

# Stapel-Band -- 1:1 aus fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py uebernommen
# (identische Konvention/Rotation wie dort, siehe Kommentar oben zur Roboter-Pose).
STACK_BAND_SIZE: tuple[float, float, float] = (0.06, 0.02, 0.003)
STACK_BAND_POS: tuple[float, float, float] = (0.35, 0.0, 0.8215)
STACK_BAND_ROT: tuple[float, float, float, float] = (0.70710678, 0.0, 0.0, 0.70710678)

##
# Kamera-Hilfsfunktionen (siehe fixed_base_upper_body_ik_g1_env_cfg_CubeStack.py fuer
# Details/Herkunft -- unveraendert uebernommen, gleicher Roboter/gleiche Kameramontage)
##

_cameras_enabled_cache: bool | None = None


def _cameras_enabled() -> bool:
    global _cameras_enabled_cache
    if _cameras_enabled_cache is None:
        _cameras_enabled_cache = "--enable_cameras" in sys.argv or os.environ.get(
            "ENABLE_CAMERAS", "0"
        ) == "1"
    return _cameras_enabled_cache


def _get_sensor_rgb(env, sensor_names):
    import numpy as _np

    if not _cameras_enabled():
        return _np.zeros((3, 480, 640), dtype=_np.uint8)

    scene_keys = list(env.scene.keys())

    for name in sensor_names:
        if name in scene_keys and hasattr(env.scene[name], "data"):
            try:
                img = env.scene[name].data.output["rgb"][0]
            except Exception:
                continue
            try:
                arr = img.cpu().numpy() if hasattr(img, "cpu") else img
            except Exception:
                continue
            if isinstance(arr, _np.ndarray) and arr.ndim == 3 and arr.shape[2] == 3:
                return _np.transpose(arr, (2, 0, 1))

    if hasattr(env.scene, "sensors") and env.scene.sensors:
        for sensor in env.scene.sensors.values():
            try:
                img = sensor.data.output["rgb"][0]
            except Exception:
                continue
            try:
                arr = img.cpu().numpy() if hasattr(img, "cpu") else img
            except Exception:
                continue
            if isinstance(arr, _np.ndarray) and arr.ndim == 3 and arr.shape[2] == 3:
                return _np.transpose(arr, (2, 0, 1))

    import numpy as _np
    return _np.zeros((3, 480, 640), dtype=_np.uint8)


def get_cam_left_high(env):
    img = _get_sensor_rgb(env, ("cam_left_high", "front_camera", "PerspectiveCamera_robot", "d435_link"))
    n = getattr(env, "num_envs", 1)
    t = torch.from_numpy(img).float() / 255.0
    return t.unsqueeze(0).repeat(n, 1, 1, 1)


def get_cam_right_high(env):
    img = _get_sensor_rgb(env, ("cam_right_high", "right_front_camera", "PerspectiveCamera_robot", "d435_link"))
    n = getattr(env, "num_envs", 1)
    t = torch.from_numpy(img).float() / 255.0
    return t.unsqueeze(0).repeat(n, 1, 1, 1)


def get_cam_left_wrist(env):
    img = _get_sensor_rgb(env, ("cam_left_wrist", "left_wrist_camera"))
    n = getattr(env, "num_envs", 1)
    t = torch.from_numpy(img).float() / 255.0
    return t.unsqueeze(0).repeat(n, 1, 1, 1)


def get_cam_right_wrist(env):
    img = _get_sensor_rgb(env, ("cam_right_wrist", "right_wrist_camera"))
    n = getattr(env, "num_envs", 1)
    t = torch.from_numpy(img).float() / 255.0
    return t.unsqueeze(0).repeat(n, 1, 1, 1)


##
# Reset-/Erfolgs-Funktionen (identisch zur Pink-IK-CubeStack-Variante)
##

# Breitere Wuerfel-Randomisierung (Experten-Demos, E-Phase). Wahl per Umgebungsvariable
# CUBESTACK_CUBE_DR: "default" (bisher, +-3 cm um die Init-Positionen; Haupt-Eval unveraendert)
# oder "wide". Bei "default" liegt Gruen (0.36, 0.0) praktisch auf dem Stapel-Band (0.35, 0.0).
# "wide": Rejection-Sampling im erreichbaren Arbeitsbereich (IK-Pruefung reach_check2.py, Hand
# nach vorn/unten geneigt, Huefte fest, Gier +-20 Grad: x 0.28..0.36 bei |y| 0.08..0.22 fuer beide
# Pad-Pinch-Griffe erreichbar, bei |y| <= 0.12 erst ab x 0.30; x >= 0.40 nicht). Rot rechts (y<0), Gelb links (y>0), Gruen zufaellig
# auf einer der beiden Seiten; Mindestabstand zur Stapelposition und untereinander, Gier gleichverteilt.
CUBE_DR_WIDE = dict(
    x_range=(0.30, 0.36),       # bis 2026-12-14 Mittag 0.28: Gate E3 A, 3/100 Fehlschlaege bei x ~0.28 (Rot nicht gehoben)
    y_abs_range=(0.08, 0.22),   # |y| (eigene Tischseite)
    min_dist_stack=0.09,        # Wuerfelmitte zu STACK_BAND_POS (xy)
    min_dist_cubes=0.075,       # Wuerfelmitten paarweise (xy)
    yaw_deg=20.0,
)


def _reset_cubes_wide(env, env_ids: torch.Tensor) -> None:
    import math
    cfg = CUBE_DR_WIDE
    device = env.device
    stack = torch.tensor(STACK_BAND_POS[:2], device=device)
    names = ("cube_red", "cube_yellow", "cube_green")
    pos = {nm: torch.zeros(len(env_ids), 2, device=device) for nm in names}
    for k in range(len(env_ids)):
        for _ in range(1000):
            xy = {}
            for nm in names:
                x = float(torch.empty(1).uniform_(*cfg["x_range"]))
                sgn = {"cube_red": -1.0, "cube_yellow": 1.0}.get(nm, float(torch.randint(0, 2, (1,))) * 2 - 1)
                y = float(torch.empty(1).uniform_(*cfg["y_abs_range"])) * sgn
                xy[nm] = torch.tensor([x, y], device=device)
            ok = all(torch.linalg.norm(v - stack) >= cfg["min_dist_stack"] for v in xy.values())
            ok = ok and all(torch.linalg.norm(xy[a] - xy[b]) >= cfg["min_dist_cubes"]
                            for i, a in enumerate(names) for b in names[i + 1:])
            if ok:
                break
        for nm in names:
            pos[nm][k] = xy[nm]
    for nm in names:
        cube = env.scene[nm]
        state = cube.data.default_root_state[env_ids].clone()
        state[:, 0:2] = pos[nm]
        state[:, 2] = CUBE_RED_INIT_POS[2]
        yaw = torch.empty(len(env_ids), device=device).uniform_(-1.0, 1.0) * math.radians(cfg["yaw_deg"])
        state[:, 3] = torch.cos(yaw / 2)
        state[:, 4:6] = 0.0
        state[:, 6] = torch.sin(yaw / 2)
        state[:, 7:13] = 0.0
        state[:, 0:3] += env.scene.env_origins[env_ids]
        cube.write_root_state_to_sim(state, env_ids)


def reset_cubes_disjoint(env, env_ids: torch.Tensor) -> None:
    if os.environ.get("CUBESTACK_CUBE_DR", "default") == "wide":
        return _reset_cubes_wide(env, env_ids)
    device = env.device
    N = len(env_ids)

    for name, init_pos in (
        ("cube_red", CUBE_RED_INIT_POS),
        ("cube_yellow", CUBE_YELLOW_INIT_POS),
        ("cube_green", CUBE_GREEN_INIT_POS),
    ):
        cube = env.scene[name]
        state = cube.data.default_root_state[env_ids].clone()

        offset_xy = torch.empty(N, 2, device=device).uniform_(-0.03, 0.03)
        state[:, 0] = init_pos[0] + offset_xy[:, 0]
        state[:, 1] = init_pos[1] + offset_xy[:, 1]
        state[:, 2] = init_pos[2]
        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
        state[:, 7:13] = 0.0

        cube.write_root_state_to_sim(state, env_ids)


def cubes_stacked_trihand(
    env,
    cube_bottom_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    cube_middle_cfg: SceneEntityCfg = SceneEntityCfg("cube_yellow"),
    cube_top_cfg: SceneEntityCfg = SceneEntityCfg("cube_green"),
    xy_threshold: float = 0.03,
    height_threshold: float = 0.01,
    height_diff: float = CUBE_SIZE,
) -> torch.Tensor:
    """Bool-Tensor (N,): rot-gelb UND gelb-gruen jeweils xy-ausgerichtet und um genau
    eine Wuerfelhoehe versetzt gestapelt (ohne Greifer-Offen-Check, siehe Pink-IK-Variante
    fuer die Begruendung)."""
    bottom = env.scene[cube_bottom_cfg.name]
    middle = env.scene[cube_middle_cfg.name]
    top = env.scene[cube_top_cfg.name]

    def _stacked(lower, upper) -> torch.Tensor:
        pos_diff = upper.data.root_pos_w - lower.data.root_pos_w
        xy_dist = torch.linalg.vector_norm(pos_diff[:, :2], dim=1)
        height_dist = pos_diff[:, 2]
        return torch.logical_and(xy_dist < xy_threshold, (height_dist - height_diff).abs() < height_threshold)

    return torch.logical_and(_stacked(bottom, middle), _stacked(middle, top))


##
# Scene definition
##

@configclass
class FixedBaseUpperBodyIKG1SceneCfg(InteractiveSceneCfg):
    """Scene configuration fuer die Cube-Stacking-Eval-Umgebung mit G1 (Dex3, Joint-Space)."""

    # V2: einfache Box statt Nucleus-packing_table.usd -- das Original-Asset bringt einen
    # sichtbare Kiste im Hintergrund mit (im Referenzfoto nicht vorhanden). TABLE_SIZE/
    # TABLE_POS 1:1 aus 1_cube_stack.py uebernommen. Helles Material wie im Referenzfoto.
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=RigidObjectCfg.InitialStateCfg(pos=TABLE_POS),
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=visuals.table_material(),
        ),
    )

    # Rueckwand hinter dem Tisch (im Realaufbau eine schlichte hellgraue Wand).
    backdrop = visuals.backdrop_cfg(TABLE_POS, TABLE_SIZE)

    # V2: Stapel-Band als Platzier-Landmarke, wie im Referenzfoto -- rein visuell, kein
    # Hindernis (siehe fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py, identisches
    # Vorbild/Farbe).
    stack_band = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/StackBand",
        spawn=sim_utils.CuboidCfg(
            size=STACK_BAND_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=visuals.stack_band_material(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=STACK_BAND_POS, rot=STACK_BAND_ROT),
    )

    cube_red = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CubeRed",
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_RED_INIT_POS, rot=[1.0, 0.0, 0.0, 0.0]),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=CUBE_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.01, rest_offset=0.0
            ),
            visual_material=visuals.cube_material("red"),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=CUBE_STATIC_FRICTION,
                dynamic_friction=CUBE_DYNAMIC_FRICTION,
                restitution=0.0,
            ),
        ),
    )

    cube_yellow = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CubeYellow",
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_YELLOW_INIT_POS, rot=[1.0, 0.0, 0.0, 0.0]),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=CUBE_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.01, rest_offset=0.0
            ),
            visual_material=visuals.cube_material("yellow"),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=CUBE_STATIC_FRICTION,
                dynamic_friction=CUBE_DYNAMIC_FRICTION,
                restitution=0.0,
            ),
        ),
    )

    cube_green = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CubeGreen",
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_GREEN_INIT_POS, rot=[1.0, 0.0, 0.0, 0.0]),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=CUBE_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.01, rest_offset=0.0
            ),
            visual_material=visuals.cube_material("green"),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=CUBE_STATIC_FRICTION,
                dynamic_friction=CUBE_DYNAMIC_FRICTION,
                restitution=0.0,
            ),
        ),
    )

    # Unitree G1 Humanoid mit Dex3-Hand - fixed base
    # V2: schwarzes Hand-Asset statt Nucleus-Standard (weiss), siehe __post_init__.
    robot: ArticulationCfg = G1_29DOF_CFG

    ground = visuals.ground_cfg()
    floor = visuals.floor_cfg()

    # Licht, Materialien und alle vier Policy-Kameras kommen aus g1_dex3_cubestack_visuals
    # (gemeinsam mit Teleop-/Re-Render-Env 1_cube_stack und den uebrigen CubeStack-Envs).
    light = visuals.dome_light_cfg()
    ceiling_light = visuals.ceiling_light_cfg(table_center_xy=TABLE_POS[:2])

    cam_left_high = visuals.head_camera_cfg("left")
    cam_right_high = visuals.head_camera_cfg("right")
    cam_left_wrist = visuals.wrist_camera_cfg("left")
    cam_right_wrist = visuals.wrist_camera_cfg("right")

    # Top-Down-Kamera -- NUR zur Visualisierung/Video-Aufzeichnung (z.B.
    # cubestack_jointspace_unifolm_vla_bridge.py), bewusst NICHT Teil von ObservationsCfg,
    # damit sich das 4-Kamera-Beobachtungsschema fuer die Policy nicht aendert. Blickt von
    # oben (Weltrichtung -Z) auf den Arbeitsbereich (Tisch + Wuerfel + Roboterarme).
    cam_top_down = CameraCfg(
        prim_path="/World/envs/env_.*/CamTopDown",
        update_period=1.0 / 30.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=8.0, clipping_range=(0.1, 10.0)),
        offset=CameraCfg.OffsetCfg(
            pos=(-0.1, 0.35, 2.0),
            rot=(0.0, 1.0, 0.0, 0.0),  # 180 Grad um X: blickt von oben nach unten (-Z)
            convention="ros",
        ),
    )

    def __post_init__(self):
        """Post initialization."""
        self.robot.spawn.articulation_props.fix_root_link = True

        # V2: schwarzes Hand-Asset (lokal gespiegelt + eingefaerbt) statt Nucleus-Standard.
        self.robot.spawn.usd_path = visuals.G1_DEX3_BLACKHANDS_USD_PATH

        # V2: Roboter-Pose 1:1 aus fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py
        # (der tatsaechlichen Teleop-Aufnahme-Env) uebernommen -- G1_29DOF_CFG spawnt
        # default mit einer 90-Grad-Rotation um Z (pos=(0,0,0.75)), waehrend die Aufnahme-Env
        # ohne Rotation bei pos=(0,0,0.85) spawnt. Tisch-/Wuerfel-/Bandkoordinaten oben sind
        # auf DIESE Konvention ausgerichtet, daher hier mitziehen.
        self.robot.init_state.pos = (0.0, 0.0, 0.85)
        self.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)

        # Aktuatoren (Dynamik). CUBESTACK_ACTUATORS waehlt:
        #   "teleop" (Default seit 2026-12-13): exakt die Arm-/Hand-Aktuatoren der Aufnahme-Env
        #       1_cube_stack (G1_DEX3_CFG_1_CUBE_STACK: Arme 750/10, Haende 60/4, Armature).
        #       Die Synth-Demos sind dort aufgenommen und ihre Joint-Space-Actions sind der dort
        #       ERREICHTE Folgezustand q[t+1] -- nur mit demselben Regler reproduziert ein
        #       Gelenkziel dieselbe Bewegung. Siehe Dokumentation/Training/closed_loop_stabilitaet.md.
        #   "soft": bisherige V2-Testwerte (Arme 100/0.3, Haende 100/4.47), inkl. der
        #       GROOT_ARM_DAMPING/GROOT_VEL_LIMIT_SCALE-Overrides der Stabilitaets-Sweeps v3/v4.
        actuator_mode = os.environ.get("CUBESTACK_ACTUATORS", "teleop")
        if actuator_mode == "teleop":
            import copy

            from isaaclab_tasks.manager_based.locomanipulation.pick_place.g1_dex3_cfg_1_cube_stack import (
                G1_DEX3_CFG_1_CUBE_STACK,
            )

            actuators = {k: v for k, v in self.robot.actuators.items() if k not in ("arms", "hands")}
            actuators.update(copy.deepcopy(G1_DEX3_CFG_1_CUBE_STACK.actuators))
            self.robot.actuators = actuators
            # Solver-Iterationen wie in der Aufnahme-Env (G1_29DOF_CFG: Velocity-Iterationen 4 statt 1).
            teleop_props = G1_DEX3_CFG_1_CUBE_STACK.spawn.articulation_props
            self.robot.spawn.articulation_props.solver_position_iteration_count = teleop_props.solver_position_iteration_count
            self.robot.spawn.articulation_props.solver_velocity_iteration_count = teleop_props.solver_velocity_iteration_count
            if "GROOT_VEL_LIMIT_SCALE" in os.environ:
                for key in ("left_arm", "right_arm", "left_hand", "right_hand"):
                    self.robot.actuators[key].velocity_limit = None
                    self.robot.actuators[key].velocity_limit_sim = 100.0 * float(os.environ["GROOT_VEL_LIMIT_SCALE"])
        elif actuator_mode == "soft":
            # Greifkraft/Reibung der Hand erhoehen (identisch zur Pink-IK-CubeStack-Variante),
            # damit die Wuerfel sicher gehalten werden koennen.
            hands_actuator = self.robot.actuators["hands"]
            hands_actuator.stiffness = 100.0  # standard = 20.0 (5x)
            hands_actuator.damping = 4.47     # standard = 2.0 (~sqrt(5)x)

            # V2-Testlauf (Nutzer-Hinweis): Arm-Gains deutlich weicher als G1_29DOF_CFG-Default
            # (3000/10.0) -- Hypothese: die sehr hohe Standard-Stiffness laesst die Arme bei
            # kleinen/verrauschten absoluten Zielwertaenderungen des Modells rucken/wackeln statt
            # sich fluessig zu bewegen (passt zum beobachteten "Wackeln ohne Griffversuch"). Erster
            # Test mit 300/1.0 (10x/10x weicher) zeigte kein eindeutig besseres Verhalten -- jetzt
            # nochmal deutlich weiter abgesenkt (GR00T-Vergleich aller 4 Modelle: rein synth
            # abs/rel, Co-Training abs/rel).
            arms_actuator = self.robot.actuators["arms"]
            arms_actuator.stiffness = 100.0  # standard = 3000.0 (30x weicher)
            arms_actuator.damping = 0.3      # standard = 10.0 (~33x weicher)

            # Versuchsreihe (Inferenz-Stabilitaet): Arm-Damping bei fixer Stiffness=100 ueber
            # GROOT_ARM_DAMPING direkt ueberschreibbar. Hintergrund: beim gemeinsamen Absenken von
            # Stiffness UND Damping um ~Faktor 30 (3000/10 -> 100/0.3) sinkt das Daempfungsverhaeltnis
            # zeta ~ damping/sqrt(stiffness) um Faktor sqrt(30)~5.5 -- das System ist jetzt relativ
            # STAERKER unterdaempft als vorher, nicht nur "weicher". Das erklaert Springen/
            # Nachschwingen an Chunk-Grenzen. Default 0.3 = aktueller Wert (unveraendert).
            arm_damping_override = os.environ.get("GROOT_ARM_DAMPING")
            if arm_damping_override is not None:
                arms_actuator.damping = float(arm_damping_override)

            # Versuchsreihe (Inferenz-Stabilitaet): max. Joint-Geschwindigkeit von Arm+Hand ueber
            # GROOT_VEL_LIMIT_SCALE (Anteil des G1_29DOF_CFG-Standards von 100 rad/s) absenkbar.
            # WICHTIG (Fund): ImplicitActuatorCfg.velocity_limit wird von Isaac Lab fuer implizite
            # Aktuatoren NICHT an PhysX weitergereicht (siehe actuators/actuator_pd.py, Zeile ~79-91 --
            # "it was not getting used by implicit actuators... we continue to not use it"). Nur
            # velocity_limit_sim wirkt tatsaechlich in der Simulation. Der gesamte erste
            # Geschwindigkeits-Sweep lief dadurch die ganze Zeit MIT unbegrenzter Gelenkgeschwindigkeit
            # (G1_29DOF_CFG setzt velocity_limit_sim ebenfalls nirgends). Jetzt korrekt ueber
            # velocity_limit_sim gesetzt, IMMER (auch bei Scale 1.0 -- vorher war das effektiv "inf").
            # G1_29DOF_CFG setzt auf "arms"/"hands" zusaetzlich das (ignorierte, aber trotzdem
            # validierte) alte 'velocity_limit'=100 Feld. Wird velocity_limit_sim auf einen
            # ABWEICHENDEN Wert gesetzt, waehrend 'velocity_limit' bestehen bleibt, wirft Isaac Lab
            # beim Env-Aufbau einen ValueError ("has set both ... and they have different values").
            # Deshalb 'velocity_limit' hier explizit loeschen, bevor velocity_limit_sim gesetzt wird.
            vel_limit_scale = float(os.environ.get("GROOT_VEL_LIMIT_SCALE", "1.0"))
            arms_actuator.velocity_limit = None
            hands_actuator.velocity_limit = None
            arms_actuator.velocity_limit_sim = 100.0 * vel_limit_scale
            hands_actuator.velocity_limit_sim = 100.0 * vel_limit_scale
        else:
            raise ValueError(f"CUBESTACK_ACTUATORS={actuator_mode!r}, erwartet 'teleop' oder 'soft'")

        # FUND (Closed-Loop-Eval mit echtem UnifoLM-VLA-Checkpoint): G1_29DOF_CFG setzt in
        # seiner init_state.joint_pos NUR Bein-Gelenke -- Arm/Hand-Gelenke bleiben beim USD-
        # Default (effektiv 0.0), eine deutlich angehobene, unnatuerliche Arm-Pose (nicht die
        # Pose, in der der reale Trainingsdatensatz beginnt). Der Checkpoint wurde aber exakt
        # auf Trajektorien trainiert, die bei der echten Datensatz-Startpose (Frame 0,
        # DATASET_INIT_STATE in g1_dex3_cfg_1_cube_stack.py) beginnen -- eine Reset-Pose so
        # weit ausserhalb der Trainingsverteilung fuehrt dazu, dass die Policy nie in einen
        # ihr bekannten Zustand zurueckfindet (beobachtet: Arme bleiben ueber alle 500 Steps
        # nahezu unveraendert angehoben, 0/5 Erfolge). Fix: dieselbe Startpose wie die
        # Pink-IK-Variante uebernehmen (DEX3_ARM_HAND_JOINT_NAMES_ORDERED hat dieselbe
        # Gelenk-Reihenfolge wie ALL_JOINTS_ORDERED, siehe Docstring oben -- 1:1 zippable).
        from isaaclab_tasks.manager_based.locomanipulation.pick_place.g1_dex3_cfg_1_cube_stack import (
            DATASET_INIT_STATE,
        )

        self.robot.init_state.joint_pos.update(
            dict(zip(DEX3_ARM_HAND_JOINT_NAMES_ORDERED, DATASET_INIT_STATE))
        )


@configclass
class ActionsCfg:
    """Action specifications for the MDP -- direkte Gelenkwinkel-Steuerung (kein Pink-IK,
    siehe Docstring am Dateianfang)."""

    # FUND (Closed-Loop-Eval): use_default_offset=True liefert target = default_joint_pos +
    # action. dataset_statistics.json zeigt aber, dass "action" und "proprio" (state) nahezu
    # identische Mittelwerte pro Dimension haben (z.B. Dim 0: action=-0.386, proprio=-0.388) --
    # das Modell sagt also ABSOLUTE Gelenkwinkel-Ziele voraus, keine Deltas. Mit
    # use_default_offset=True wuerde default_joint_pos (jetzt korrekt = DATASET_INIT_STATE,
    # siehe SceneCfg.__post_init__ unten) ein zweites Mal aufaddiert -- das Ziel waere
    # systematisch verschoben statt korrekt. Deshalb hier False: target = scale * action.
    upper_body_joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=DEX3_ARM_HAND_JOINT_NAMES_ORDERED,
        preserve_order=True,  # sonst Artikulations-Reihenfolge statt Datensatz-Reihenfolge
        scale=1.0,
        use_default_offset=False,
    )


@configclass
class EventCfg:
    """Event-Terms fuer die MDP."""

    reset_cubes = EventTerm(
        func=reset_cubes_disjoint,
        mode="reset",
    )

    # FUND (Closed-Loop-Eval): Articulation.reset() schreibt NIE Gelenkzustand in die
    # Simulation (nur Aktuator-/Wrench-Reset) -- ohne dieses EventTerm bleibt der Roboter bei
    # jedem Episoden-Reset in der rohen USD-Spawn-Pose (Arme ~0 rad, deutlich angehoben,
    # ausserhalb der Trainingsverteilung des Checkpoints), TROTZ korrektem
    # `init_state.joint_pos`/`default_joint_pos` (der nur als Nachschlagewert existiert, aber
    # ohne explizites Event nie in die Physik geschrieben wird). position_range/velocity_range
    # = (0.0, 0.0) macht daraus einen rein deterministischen Reset auf DATASET_INIT_STATE.
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    increase_gripper_friction = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=r"(left|right)_hand_(palm|thumb_[0-2]|index_[01]|middle_[01])_link"
            ),
            "static_friction_range": (1.5, 1.5),
            "dynamic_friction_range": (1.2, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
            "make_consistent": True,
        },
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group with state values."""

        actions = ObsTerm(func=manip_mdp.last_action)

        # 28-dim, EXAKT in Datensatz-Reihenfolge (siehe Docstring/DEX3_ARM_HAND_JOINT_NAMES_ORDERED
        # oben) -- entspricht 1:1 dem "observation.state"-Feld des UniFolm-VLA-Trainingsdatensatzes.
        arm_hand_joint_pos_ordered = ObsTerm(
            func=get_ordered_joint_pos,
            params={"joint_names_ordered": DEX3_ARM_HAND_JOINT_NAMES_ORDERED},
        )

        robot_root_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_root_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("robot")})

        cube_red_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_red")})
        cube_red_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("cube_red")})
        cube_yellow_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_yellow")})
        cube_yellow_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("cube_yellow")})
        cube_green_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_green")})
        cube_green_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("cube_green")})

        robot_links_state = ObsTerm(func=manip_mdp.get_all_robot_link_state)

        left_eef_pos = ObsTerm(func=manip_mdp.get_eef_pos, params={"link_name": "left_wrist_yaw_link"})
        left_eef_quat = ObsTerm(func=manip_mdp.get_eef_quat, params={"link_name": "left_wrist_yaw_link"})
        right_eef_pos = ObsTerm(func=manip_mdp.get_eef_pos, params={"link_name": "right_wrist_yaw_link"})
        right_eef_quat = ObsTerm(func=manip_mdp.get_eef_quat, params={"link_name": "right_wrist_yaw_link"})

        # (hand_joint_state entfaellt hier -- bereits vollstaendig in
        # arm_hand_joint_pos_ordered enthalten, in der korrekten Datensatz-Reihenfolge)
        head_joint_state = ObsTerm(func=manip_mdp.get_robot_joint_state, params={"joint_names": []})

        cam_left_high = ObsTerm(func=get_cam_left_high)
        cam_right_high = ObsTerm(func=get_cam_right_high)
        cam_left_wrist = ObsTerm(func=get_cam_left_wrist)
        cam_right_wrist = ObsTerm(func=get_cam_right_wrist)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=locomanip_mdp.time_out, time_out=True)

    cube_dropping = DoneTerm(
        func=base_mdp.root_height_below_minimum,
        params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg("cube_red")},
    )

    success = DoneTerm(func=cubes_stacked_trihand)


@configclass
class FixedBaseUpperBodyIKG1EnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the G1 Dex3 cube-stacking eval environment with direct
    joint-space control (no Pink IK), used to evaluate the pretrained UniFolm-VLA policy."""

    scene: FixedBaseUpperBodyIKG1SceneCfg = FixedBaseUpperBodyIKG1SceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True
    )

    terminations: TerminationsCfg = TerminationsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()

    commands = None
    rewards = None
    curriculum = None

    # Kein XR-Anker/teleop_devices: ohne Pink-IK gibt es keinen eingebauten Retargeter,
    # der Hand-Tracking-Posen auf rohe Gelenkwinkel abbildet (siehe Docstring oben). Diese
    # Env ist fuer skriptgesteuerte UniFolm-VLA-Evaluation gedacht, nicht Teleoperation.

    def __post_init__(self):
        """Post initialization."""
        # Regeltakt 30 Hz = Takt der realen Unitree-Demos (G1_Dex3_BlockStacking_Dataset_v21) und der
        # Policy-Chunks: Physik 210 Hz (dt 4,76 ms), Dezimierung 7, ein Render je Regelschritt.
        # Bis 2026-12-14: 50 Hz (dt 1/200, Dezimierung 4, render_interval 2); aeltere Eval-Ergebnisse
        # sind mit diesem Takt entstanden. CUBESTACK_CONTROL_HZ=50 stellt ihn wieder her.
        if os.environ.get("CUBESTACK_CONTROL_HZ", "30") == "50":
            self.decimation = 4
            self.sim.dt = 1 / 200
            self.sim.render_interval = 2
        else:
            self.decimation = 7
            self.sim.dt = 1 / 210
            self.sim.render_interval = 7
        self.episode_length_s = 20.0
