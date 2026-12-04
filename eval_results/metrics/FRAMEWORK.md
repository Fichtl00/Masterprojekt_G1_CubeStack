> Archivierte Anleitung für das externe Framework v0.3. Für dieses Repository gilt [README.md](README.md).

# Group 2 VLA Evaluation Framework

This package is for **Group 2 only**: Unitree G1 + UnifoLM + Isaac Lab. It is designed so that the same evaluator can later be used with another VLA model by replacing only the policy adapter.

## 1. What the framework measures

The primary metric is **task success rate**, but a single binary value is not enough to explain failures. Each episode also records:

- partial task completion;
- block alignment error in XY;
- vertical spacing error;
- block tilt and residual velocity;
- stable hold duration;
- episode duration and time to success;
- action smoothness and jerk;
- inference mean, median, p95, and p99 latency;
- control-deadline miss rate;
- CPU, RAM, and optional GPU memory;
- failure reason and robustness scenario.

The outputs are written to `episodes.jsonl`, `episodes.csv`, `steps.jsonl`, `summary.json`, and `report.md`.

Optionally, the same results can be logged to a local **MLflow dashboard**. Each checkpoint is one MLflow run; aggregate metrics become comparison columns and per-episode metrics become plots.

## 2. Architecture

```text
Existing Unitree simulation                    Existing UnifoLM client
-----------------------------------            ---------------------------
Isaac Lab ground-truth state                   images + robot state
controller.step()                              model.predict_action(...)
        |                                               |
        v                                               v
UnitreeIsaacEvaluationHook                    inference telemetry SHM
        |                                               |
        +------------------- read -----------------------+
        |
        v
Metric engine -> episode files -> Markdown report
```

The evaluator does **not** replace Fabian's controller or model client. It observes the simulation and adds evaluation telemetry.

## 3. Install

Place this folder next to the project repository or copy it into the repository root.

```bash
cd Group2_VLA_Evaluation_Framework
python -m pip install -e .
```

Optional GPU-memory monitoring:

```bash
python -m pip install -e '.[gpu]'
```

## 4. Test the framework without Isaac Lab

### Run externally without changing Fabian's code (recommended)

Fabian's simulator already publishes scene ground truth to `isaac_sim_state`, commands to
`dds_robot_cmd`, and accepts resets through `isaac_reset_pose_cmd`. The evaluator attaches
to these existing channels as a separate process; it does not edit or import Fabian's files.

Start Fabian's simulation and VLA client normally. In a third terminal run:

```bash
python scripts/run_external_unitree_benchmark.py --preflight
python scripts/run_external_unitree_benchmark.py --episodes 30 --output outputs/unifolm_base
```

Or run the evaluator in its own container (Fabian's container stays unchanged):

```bash
bash scripts/run_external_docker.sh --preflight
bash scripts/run_external_docker.sh --episodes 30 --output outputs/unifolm_base
```

### Graphical MLflow evaluation

The checkpoint is still loaded by the existing VLA client. `--checkpoint` is the label used in the dashboard:

```bash
bash scripts/run_external_docker.sh \
  --episodes 30 \
  --output outputs/checkpoint_10000 \
  --checkpoint checkpoint_10000 \
  --mlflow
```

Start the graphical interface in another terminal:

```bash
bash scripts/start_mlflow_ui.sh
```

Open `http://localhost:5000` on the same computer. For a remote server, open
`http://SERVER-IP:5000` (only expose this port on a trusted network). The UI shows
checkpoint comparison tables, success-rate metrics, episode-success curves, duration,
partial score, latency and placement-error curves. It also provides the generated CSV,
JSON and Markdown report as artifacts.

`--ipc=host` is required because the evaluator only reads the shared-memory channels
already created by Fabian's simulator.

Preflight must report `ready: true` and all three blocks. Ground-truth success, placement,
stability, actions, resources, failures, resets, CSV/JSON and report generation then work
without a source-code change. Exact model-internal inference time cannot be observed from
another process; external mode records command-update interval as an explicitly labelled
proxy. Task and motion metrics remain based on Isaac Lab ground truth.

The external runner also auto-detects the separate hand command channels
`isaac_gripper_cmd`, `isaac_dex3_cmd`, and `isaac_inspire_cmd`, so Dex1, Dex3 and Inspire
experiments do not require source changes.

```bash
python scripts/run_mock_benchmark.py --episodes 3 --output outputs/mock
```

Expected files:

```text
outputs/mock/
├── episodes.csv
├── episodes.jsonl
├── report.md
├── steps.jsonl
└── summary.json
```

## 5. Integrate with Fabian's UnifoLM client

Add a small timing wrapper around the existing `model.predict_action(...)` call. The exact example is in:

```text
examples/patch_vla_dds_client_example.py
```

Conceptually:

```python
telemetry = JsonTelemetryChannel(name="group2_vla_telemetry", create=True)

with InferenceTimer(telemetry, model_name="UnifoLM-Group2", instruction=instruction) as timer:
    normalized_actions = model.predict_action(model_input)
    timer.add(action_chunk_size=int(normalized_actions.shape[0]))
```

This publishes only timing and model metadata. Robot commands continue through the original `dds_robot_cmd` shared memory.

## 6. Integrate with `sim_main.py`

Create the hook after the Isaac Lab environment has been reset:

```python
from group2_eval.config import EvaluationConfig
from group2_eval.integrations import UnitreeIsaacEvaluationHook
from group2_eval.types import Scenario

config = EvaluationConfig.load(
    "/path/to/Group2_VLA_Evaluation_Framework/configs/unitree_block_stacking.yaml"
)

scenarios = [
    Scenario(name="baseline", seed=1000, parameters={
        "instruction": "stack the red, yellow, and green blocks"
    })
]

evaluation_hook = UnitreeIsaacEvaluationHook(
    env=env,
    config=config,
    scenarios=scenarios,
)
```

After each existing `controller.step()` call:

```python
decision = evaluation_hook.after_step()

if decision.done:
    print(
        f"[evaluation] success={decision.success}, "
        f"reason={decision.reason}"
    )

    # Use the reset mechanism already present in Fabian's simulation.
    env_cfg.event_manager.trigger("reset_all_self", env)

    if not evaluation_hook.on_environment_reset():
        print("[evaluation] all episodes completed")
        controller.stop()
```

A complete insertion example is provided in:

```text
examples/patch_sim_main_example.py
```

## 7. Dex1 versus Dex3 configuration

The current parent-repository quickstart uses `Isaac-Stack-RgyBlock-G129-Dex1-Joint`. Therefore `configs/unitree_block_stacking.yaml` and `configs/unitree_block_stacking_current_dex1.yaml` target Dex1. A separate `configs/unitree_block_stacking_dex3.yaml` is included for the Dex3 task. Do not combine Dex1 and Dex3 results in one model comparison unless the checkpoint, hand action mapping, dataset, and simulator embodiment are all explicitly compatible.

## 8. Recommended first experiment

Do not begin with many perturbations. First establish one reproducible baseline:

- model: one fixed UnifoLM checkpoint;
- task: `Isaac-Stack-RgyBlock-G129-Dex1-Joint` for the current repository quickstart;
- instruction: one fixed sentence;
- 20 episodes;
- seeds: 1000–1019;
- identical initial-state generator for every checkpoint;
- maximum 400 control steps;
- success hold interval: 20 steps;
- no camera noise or artificial latency.

Then add one factor at a time:

1. object-pose randomization;
2. camera brightness/noise;
3. instruction paraphrases;
4. inference-latency injection;
5. sensor-state noise.

## 9. Generate the final report

```bash
python scripts/generate_report.py \
  outputs/group2_unifolm_block_stacking/episodes.jsonl
```

Compare two checkpoints using exactly matching scenario names and seeds:

```bash
python scripts/compare_models.py \
  outputs/baseline/episodes.jsonl \
  outputs/finetuned/episodes.jsonl \
  --metric success
```

The comparison reports a paired bootstrap confidence interval for the candidate-minus-baseline difference.

## 10. LIBERO usage

LIBERO is useful in two different ways.

### Recommended for this project: LIBERO-style protocol

The Unitree G1 task should remain in Isaac Lab because LIBERO normally uses a different robot embodiment and action space. Apply the useful LIBERO principles instead:

- fixed task suites;
- fixed initial states;
- repeated rollouts;
- task-level binary success;
- success-rate aggregation;
- controlled distribution shifts;
- identical seeds for paired model comparison.

This is the scientifically defensible primary evaluation for the Group 2 Unitree model.

### Optional: actual LIBERO simulation

Run actual LIBERO only with a checkpoint whose observation and action dimensions are compatible with LIBERO. Create an official `OffScreenRenderEnv`, wrap it with `LiberoEnvironmentAdapter`, and expose a factory function. Then run:

```bash
python scripts/run_libero_benchmark.py \
  --factory examples.libero_factory_example:create_bundle
```

The example factory contains the environment setup and indicates where the UnifoLM-LIBERO checkpoint must be loaded.

## 11. Important interpretation rules

- Training loss is not the main deployment metric.
- A block being inside a coordinate box is not sufficient evidence of stacking.
- Success must remain stable for a hold period.
- Latency must be compared with the control-loop deadline.
- Every model must use the same seeds, task initial states, camera configuration, instruction, horizon, and success thresholds.
- Report confidence intervals, not only a single percentage.
- Separate fixed-base upper-body manipulation from whole-body manipulation in the report.
