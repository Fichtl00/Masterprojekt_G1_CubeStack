# Custom Scripts: Env-Anpassungen / Closed-Loop-Eval

Kopien der wichtigsten selbst geschriebenen/angepassten Dateien, zur schnellen Übersicht ohne tief in den vollen Isaac-Lab-Checkout einsteigen zu müssen. **Lauffähig sind sie nur an ihrem Original-Ort** in `Simulation/IsaacLab/`:

| Datei | Original-Pfad in `Simulation/IsaacLab/` |
|---|---|
| `fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py` | `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/` |
| `g1_dex3_cfg_1_cube_stack.py` | `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/` |
| `fixed_base_upper_body_ik_g1_env_cfg_CubeStack.py` | `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/` |
| `eval_cubestack_unifolm_vla.py` | `scripts/tools/` |
| `cubestack_jointspace_unifolm_vla_bridge.py` | `scripts/tools/` |
| `fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py` | `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/` |
| `eval_cubestack_groot.py` (GR00T-N1.7-ZMQ-Client, Closed-Loop-Eval) | `scripts/tools/` |

GR00T-Modality-Configs (abs/rel): [`../../Training/GR00T_Configs/`](../../Training/GR00T_Configs/).

Details zur Teleop-Umgebung: [`../../Dokumentation/Simulation/1_cube_stack_teleop_env.md`](../../Dokumentation/Simulation/1_cube_stack_teleop_env.md).
Details zur Closed-Loop-Eval-Architektur: [`../../Dokumentation/Training/groot_vs_unifolm_vla_vergleich.md`](../../Dokumentation/Training/groot_vs_unifolm_vla_vergleich.md).
