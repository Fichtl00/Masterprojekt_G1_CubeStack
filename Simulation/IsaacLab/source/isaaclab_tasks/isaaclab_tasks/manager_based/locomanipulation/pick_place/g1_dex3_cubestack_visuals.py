# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gemeinsame Kameras, Materialien und Beleuchtung aller Dex3-CubeStack-Envs.

Eine Quelle fuer alles, was das Kamerabild bestimmt, damit Teleop-Aufnahme (``1_cube_stack``),
Re-Rendering der HDF5-Demos und Closed-Loop-Eval (``CubeStack``, ``CubeStack-JointSpace``,
``CubeStack-JointSpaceV2``) dieselben Bilder sehen. Referenz ist der reale Aufbau aus
``unitreerobotics/G1_Dex3_BlockStacking_Dataset``; Herleitung und Messwerte siehe
``Dokumentation/Simulation/camera_calibration.md``.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg

##
# Roboter-Asset
##

# Nucleus-g1.usd mit schwarz eingefaerbten Dex3-Haenden (wie der reale Roboter), siehe
# scripts/tools/mirror_and_recolor_g1.py (diffuse 0.02). Kinematik identisch zum Nucleus-Original.
G1_DEX3_BLACKHANDS_USD_PATH: str = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../../../../isaaclab_assets/custom_assets/G1_Dex3_BlackHands_usd/g1.usd",
    )
)

##
# Kameras
##

CAMERA_HEIGHT = 480
CAMERA_WIDTH = 640
CAMERA_UPDATE_PERIOD = 1.0 / 30.0

# Kopf-Stereokamera im d435_link (Link-Frame: x vorwaerts, y links, z hoch).
# Brennweite 12 mm bestaetigt (Hand-Silhouetten-Vergleich gegen reale Frames: hoehere Brennweite
# oder tiefere Kamera verschlechtern die Deckung). KORRIGIERT: der Stereo-Versatz lag bisher auf
# x (+-3 cm vor/zurueck statt links/rechts); jetzt +-3 cm entlang y.
HEAD_CAM_FOCAL_LENGTH = 12.0
HEAD_CAM_CLIPPING_RANGE = (0.1, 1.0e5)
HEAD_CAM_OFFSETS = {
    "left": ((0.0, 0.03, 0.0), (0.5, -0.5, 0.5, -0.5)),
    "right": ((0.0, -0.03, 0.0), (0.5, -0.5, 0.5, -0.5)),
}

# Handgelenkskameras, montiert am {side}_wrist_yaw_link (ROS-Konvention: +Z Blickrichtung).
# Unitrees Referenzwerte (camera_configs.py, pos=(-0.04012, -/+0.07441, 0.15711)) beziehen sich
# auf ``{side}_hand_camera_base_link``, den es im Isaac-G1-USD nicht gibt; am wrist_yaw_link lag
# die Kamera damit ~16 cm ueber und hinter der Hand. Die Werte unten sind per IoU der
# Hand-Silhouette gegen 6 reale Dataset-Frames optimiert (calibrate_cameras_to_real.py) und
# links/rechts spiegelsymmetrisch gemittelt: IoU 0.77/0.79 statt 0.32/0.33.
# Near-Clip 1 cm: das Handgehaeuse liegt nur wenige cm vor der Linse und wurde mit 0.1 m
# komplett weggeschnitten.
WRIST_CAM_FOCAL_LENGTH = 17.25  # ~63 Grad horizontales Sichtfeld
WRIST_CAM_HORIZONTAL_APERTURE = 20.955
WRIST_CAM_CLIPPING_RANGE = (0.01, 1.0e5)
WRIST_CAM_OFFSETS = {
    "left": ((0.0024, -0.035, 0.0788), (-0.08252, 0.8414, -0.11874, 0.52071)),
    "right": ((0.0024, 0.035, 0.0788), (0.08252, 0.8414, 0.11874, 0.52071)),
}


def head_camera_cfg(side: str) -> CameraCfg:
    pos, rot = HEAD_CAM_OFFSETS[side]
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/torso_link/d435_link/cam_{side}_high",
        update_period=CAMERA_UPDATE_PERIOD,
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=HEAD_CAM_FOCAL_LENGTH, clipping_range=HEAD_CAM_CLIPPING_RANGE),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"),
    )


def wrist_camera_cfg(side: str) -> CameraCfg:
    pos, rot = WRIST_CAM_OFFSETS[side]
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{side}_wrist_yaw_link/cam_{side}_wrist",
        update_period=CAMERA_UPDATE_PERIOD,
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=WRIST_CAM_FOCAL_LENGTH,
            horizontal_aperture=WRIST_CAM_HORIZONTAL_APERTURE,
            clipping_range=WRIST_CAM_CLIPPING_RANGE,
        ),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"),
    )


##
# Materialien (Licht siehe unten)
#
# Abgestimmt auf die Bildstatistik der realen Kopfkamera (Median ~141, helle Tischflaeche ~180
# leicht warm, schwarze Haende ~5 in 8-bit sRGB); vorher rendert die Sim mit 218/242/40 deutlich
# ueberbelichtet. Farben linear.
##


def table_material() -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(diffuse_color=(0.70, 0.69, 0.66), roughness=0.6)


def backdrop_material() -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.43), roughness=0.9)


def stack_band_material() -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(diffuse_color=(0.02, 0.02, 0.02), roughness=0.5)


CUBE_COLORS = {
    "red": (0.78, 0.03, 0.02),
    "yellow": (0.85, 0.50, 0.02),
    "green": (0.14, 0.55, 0.22),
}


def cube_material(color: str) -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(diffuse_color=CUBE_COLORS[color], roughness=0.65, metallic=0.0)


##
# Boden und Licht
##


def backdrop_cfg(table_pos: tuple[float, float, float], table_size: tuple[float, float, float]) -> AssetBaseCfg:
    """Hellgraue Wand hinter der fernen Tischkante (Roboter blickt in +X)."""
    return AssetBaseCfg(
        prim_path="/World/envs/env_.*/Backdrop",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(table_pos[0] + table_size[0] / 2 + 0.05, 0.0, 1.5)),
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 4.0, 3.5),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=backdrop_material(),
        ),
    )


def ground_cfg() -> AssetBaseCfg:
    """Physik-Boden (Isaac-Grid-Plane); optisch von ``floor_cfg`` ueberdeckt."""
    return AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())


def floor_cfg() -> AssetBaseCfg:
    """Grauer, matter Laborboden ohne Simulationsraster (rein visuell, keine Kollision)."""
    return AssetBaseCfg(
        prim_path="/World/Floor",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.001)),
        spawn=sim_utils.CuboidCfg(
            size=(20.0, 20.0, 0.002),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.29, 0.28), roughness=0.9),
        ),
    )


def dome_light_cfg() -> AssetBaseCfg:
    """Diffuses Raumlicht (Aufhellung der Schattenseiten)."""
    return AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.95, 0.94, 0.92), intensity=300.0),
    )


def ceiling_light_cfg(table_center_xy: tuple[float, float]) -> AssetBaseCfg:
    """Flaechige Deckenleuchte ueber dem Tisch: weiche Schatten unter Haenden und Wuerfeln."""
    return AssetBaseCfg(
        prim_path="/World/ceiling_light",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(table_center_xy[0], table_center_xy[1], 2.6)),
        spawn=sim_utils.DiskLightCfg(color=(1.0, 0.96, 0.90), intensity=3500.0, radius=0.4),
    )
