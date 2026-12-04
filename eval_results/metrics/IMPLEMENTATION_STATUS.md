# Implementation status: external zero-change evaluation (v0.3)

## Completed

- Separate evaluator process/container; no modification to Fabian's repository.
- Reads exact Isaac Lab scene ground truth from the existing `isaac_sim_state` SHM.
- Auto-detects body, Dex1, Dex3 and Inspire command SHMs.
- Uses the existing `isaac_reset_pose_cmd` channel for episode resets.
- Preflight verifies state, objects, command channels and reset availability.
- Stable block-stacking success detector with placement, tilt, velocity and hold-time checks.
- Episode automation, failure reasons, action smoothness, CPU/RAM/GPU monitoring.
- CSV, JSONL, summary JSON, Markdown report and 95% confidence interval.
- Model/checkpoint comparison tools and LIBERO-compatible protocol remain included.
- Eight automated tests pass.
- Optional MLflow dashboard: each checkpoint evaluation becomes one run with
  aggregate metrics, per-episode curves, parameters and downloadable artifacts.
- `scripts/start_mlflow_ui.sh` starts the local graphical interface.

## What version 0.3 contains

Version 0.3 is the complete evaluator. It replaces version 0.2 and is not a
separate visualization package. Without `--mlflow` it behaves like version 0.2;
with `--mlflow` it additionally stores the same results in the graphical MLflow UI.

The VLA client loads and executes the real checkpoint. The evaluator does not load
or change model weights. `--checkpoint checkpoint_10000` records the checkpoint label
so that runs can be identified and compared correctly.

## Required process order

Use four terminals on the same host:

1. Start Isaac Sim.
2. Start the existing VLA client with the checkpoint that should be evaluated.
3. Start the external evaluator.
4. Start the MLflow UI with `bash scripts/start_mlflow_ui.sh`.

MLflow may be started before, during, or after an evaluation. Open
`http://localhost:5000` locally or `http://SERVER-IP:5000` from a trusted network.

## First connectivity check

Run once before the first evaluation, and repeat it after restarts or connection errors:

```bash
bash scripts/run_external_docker.sh --preflight
```

Continue only when the result contains `"ready": true` and all expected blocks.
Preflight records no evaluation result; it only checks the simulator connection,
shared memory, scene objects, command channels, and reset channel.

## Start one checkpoint evaluation

```bash
bash scripts/run_external_docker.sh \
  --episodes 30 \
  --output outputs/checkpoint_10000 \
  --checkpoint checkpoint_10000 \
  --mlflow
```

For another checkpoint, restart the VLA client with that checkpoint and use a new
checkpoint label and output directory.

## Outputs

Every evaluation still creates the independent raw result files:

```text
outputs/checkpoint_10000/
├── episodes.csv
├── episodes.jsonl
├── steps.jsonl
├── summary.json
└── report.md
```

With `--mlflow`, dashboard data is additionally stored in `outputs/mlruns/`.
MLflow shows checkpoint comparison tables and plots for success, duration, partial
score, command-update interval/latency proxy, and placement error. It does not replace
the CSV, JSON, or Markdown files.

Stop only the MLflow UI with `Ctrl+C` in its terminal. Stored results remain available.

## Scientific limitation

Exact time spent inside `model.predict_action()` belongs to Fabian's separate process and is
not externally observable. The zero-change runner therefore reports the command-update
interval as a clearly labelled proxy. This value must not be presented as exact neural-network
inference latency. All task-success and physical-quality metrics use simulator ground truth.

## Verification performed

- Existing dependency-light mock evaluation completed successfully.
- All eight existing automated tests passed.
- MLflow integration test confirmed checkpoint parameters, aggregate metrics,
  per-episode plot data, and report-artifact logging.
- Shell scripts passed syntax validation.
