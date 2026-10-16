"""Same dataset and setup as cubestack_config_abs.py, but the ARM action groups
(left_arm/right_arm) use ActionRepresentation.RELATIVE instead of ABSOLUTE -- GR00T
converts these to deltas from the current observation's state internally at data-loading
time (state_action_processor.py::_convert_to_relative_action), using the last frame of
the state window as the reference. Do NOT use a pre-relativized dataset for this -- the
underlying LeRobot data (Cube_Stacking_synth_groot_abs) must stay absolute regardless of
which of these two configs is used.

Hand action groups stay ABSOLUTE in both configs (no relative-position request was made
for hands, and Dex3 finger joints don't have an obvious "delta" semantics issue the way
arm reach trajectories do).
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


cubestack_config_rel = {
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
        delta_indices=list(range(0, 16)),
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
        ],
        action_configs=[
            # arm joint angles -- RELATIVE (delta from current state), GR00T-internal conversion
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # hand joint targets -- stay ABSOLUTE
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

register_modality_config(cubestack_config_rel, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
