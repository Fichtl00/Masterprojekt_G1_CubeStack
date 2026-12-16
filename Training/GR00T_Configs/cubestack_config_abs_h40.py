"""[H40-Variante: Action-Chunk 40 statt 16 (Run X1h40), sonst identisch zu cubestack_config_abs.py]
Modality config for Fichtl00/Cube_Stacking_synth_groot_abs (G1 Dex3, fixed-base,
Joint-Space action -- Pink-IK arm-pose actions were converted to achieved next-state
joint angles, hand joints remapped to the GR00T LEAPP unitree_g1 registry convention,
see chat history / Dokumentation).

Single camera (cam_left_high, head/high camera) per user request -- start simple, add
wrist cameras later if useful.

Action representation: ABSOLUTE for both arms and hands (raw joint angles, matching the
dataset's actual "action" column values as-is). See cubestack_config_rel.py for the
arms-relative variant -- same underlying dataset, only this ModalityConfig differs
(GR00T's own launch_finetune.py always sets model.use_relative_action=True and converts
ABSOLUTE->RELATIVE per action group at load time based on ActionConfig.rep; the dataset
itself must stay absolute, do NOT pre-bake deltas into the LeRobot data).
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


cubestack_config_abs = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "cam_left_high",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, 40)),
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
        ],
        action_configs=[
            # arm joint angles (achieved next-state, NOT Pink-IK EEF pose)
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # hand joint targets (Dex3/trihand finger joints)
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.action.task_description"],
    ),
}

register_modality_config(cubestack_config_abs, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
