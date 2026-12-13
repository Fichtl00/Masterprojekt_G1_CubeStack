# Group 2 — Model Evaluation and Metrics Plan

**Project:** Unitree G1 VLA Block Stacking  
**Group:** Group 2 — UnifoLM  
**Responsibility:** Saeed — metrics, model evaluation, result analysis, and reporting  
**Primary environment:** Unitree Isaac Lab simulation  
**Current repository task:** G1-29DOF Dex1 block stacking  
**Alternative task:** G1-29DOF Dex3 block stacking, only with compatible model/action mapping  
**Primary model:** Group 2 UnifoLM checkpoint  

---

## 1. Purpose

The goal is not only to answer **“Did the robot stack the blocks?”**. The evaluation must also answer:

1. How often does the model succeed?
2. How accurately are the blocks placed?
3. Is the resulting stack physically stable?
4. How smooth is the robot motion?
5. Is inference fast enough for the control loop?
6. How much compute and memory does the model need?
7. How strongly does performance degrade under changed initial conditions, camera noise, instruction changes, or latency?
8. Is the fine-tuned model better than the baseline under the **same** test conditions?

The delivered framework separates model execution from evaluation so that the same metrics can be applied to UnifoLM, GR00T, another VLA, ACT, a diffusion policy, or a classical controller.

---

## 2. Current Group 2 system

The current implementation uses two running processes:

1. **Isaac Lab simulation**
   - provides head and wrist camera streams;
   - publishes robot state;
   - receives joint commands;
   - contains the G1 block-stacking task.

2. **UnifoLM inference client**
   - reads images and robot state from shared memory;
   - prepares the model observation;
   - runs `predict_action`;
   - writes the selected action to the command shared memory.

The evaluation framework is added as a passive observer:

```text
Isaac Lab ground truth ──────────────┐
                                     ├──> Evaluation engine ──> results/report
UnifoLM inference timing telemetry ──┘
```

This is safer than rewriting the complete model or simulation pipeline.

---

## 3. Why the existing reward is not sufficient

The current simulation reward gives hierarchical values such as 0.3, 0.6, and 1.0 when blocks are inside predefined coordinate windows. That is useful as a training or debugging signal, but it is not sufficient as the final scientific success definition.

A block may fall inside the coordinate window while:

- being tilted;
- moving or sliding;
- not being centered on the lower block;
- being separated by an incorrect vertical distance;
- being supported by the robot hand rather than the stack;
- becoming unstable immediately after the reward is computed.

The new detector therefore requires a **geometric and temporal success condition**.

---

## 4. Primary success definition

Assume the desired order is:

```text
green block  — top
yellow block — middle
red block    — bottom
```

For each adjacent pair, calculate the horizontal center error:

\[
e_{xy,i} = \sqrt{(x_{i+1}-x_i)^2 + (y_{i+1}-y_i)^2}
\]

and the vertical spacing error:

\[
e_{z,i} = \left| (z_{i+1}-z_i) - h_b \right|
\]

where \(h_b\) is the block height.

A step is a stable success candidate when all conditions are true:

- all blocks remain inside the valid workspace;
- bottom block lies near the target location;
- every adjacent XY error is below the tolerance;
- every vertical spacing error is below the tolerance;
- every block tilt is below the permitted angle;
- block linear velocity is below the threshold;
- block angular velocity is below the threshold.

Final success is declared only when this remains true for a fixed number of consecutive control steps:

\[
Success = \bigwedge_{k=t-N_h+1}^{t} StableCandidate(k)
\]

where \(N_h\) is the hold interval.

### Default thresholds

| Parameter | Initial value | Meaning |
|---|---:|---|
| XY tolerance | 25 mm | Adjacent block-center alignment |
| Z tolerance | 15 mm | Error relative to one block height |
| Maximum tilt | 12° | Approximate upright condition |
| Maximum linear speed | 0.025 m/s | Prevent moving/sliding success |
| Maximum angular speed | 0.35 rad/s | Prevent rotating/wobbling success |
| Hold interval | 20 steps | Stable persistence before success |
| Maximum episode length | 400 steps | Common evaluation horizon |

These values should be validated against the actual block dimensions and simulation frequency before final experiments.

---

## 5. Metric hierarchy

Not every metric should receive equal importance. The recommended hierarchy is:

### Tier 1 — Main result

#### 5.1 Task success rate

\[
SR = \frac{N_{success}}{N_{episodes}}
\]

Always report:

- number of successful episodes;
- total number of episodes;
- success rate;
- 95% Wilson confidence interval.

Example:

```text
16/20 successful, SR = 80.0%, 95% CI = 58.4%–91.9%
```

The confidence interval is essential because 20 episodes still contain considerable statistical uncertainty.

### Tier 2 — Task quality

#### 5.2 Partial completion score

The framework uses three stages:

1. bottom block reaches target region;
2. middle block is correctly placed on bottom block;
3. top block is correctly placed on middle block.

\[
PartialScore = \frac{N_{completed\ stages}}{3}
\]

Possible values are 0, 1/3, 2/3, and 1.

This explains whether failures occur before grasping, during the first placement, or during the final placement.

#### 5.3 Final placement accuracy

Report at the final episode step:

- mean adjacent XY error;
- maximum adjacent XY error;
- mean vertical spacing error;
- maximum vertical spacing error;
- bottom-block target-position error.

Final errors are more useful for task quality than averaging the placement error over the complete trajectory.

#### 5.4 Stability

Report:

- maximum block tilt;
- maximum residual linear velocity;
- maximum residual angular velocity;
- stack-wobble standard deviation during the stable candidate window;
- number of consecutive stable steps;
- drop or workspace-exit failure.

### Tier 3 — Motion quality

#### 5.5 Action change RMS

\[
RMS_{\Delta a} = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T-1}\|a_{t+1}-a_t\|^2}
\]

A lower value generally indicates less command variation, but it should not be interpreted without success rate.

#### 5.6 Action jerk RMS

A discrete approximation is calculated from the second difference of the action trajectory. High jerk can indicate oscillation, unstable action chunking, or poor temporal consistency.

#### 5.7 Joint path length

\[
L_q = \sum_{t=1}^{T-1}\|q_{t+1}-q_t\|_2
\]

This measures how much joint motion was required. It is useful for comparing successful policies, not for replacing the success metric.

### Tier 4 — Runtime performance

#### 5.8 Inference latency

For each model call, record:

- mean;
- median;
- p95;
- p99;
- effective inference frequency.

#### 5.9 Deadline miss rate

For a control rate \(f_c\), the deadline is:

\[
D = \frac{1}{f_c}
\]

The miss rate is:

\[
DMR = \frac{\#\{t_i > D\}}{N_{inference}}
\]

At 20 Hz, the nominal deadline is 50 ms. If the policy uses action chunks and does not infer every control step, the report must state the actual replanning interval.

#### 5.10 Resource use

Record:

- mean CPU usage;
- peak process RAM;
- peak GPU memory;
- optional energy consumption when a valid energy sensor or GPU power integration is available.

Do not estimate energy from memory use alone.

### Tier 5 — Robustness and generalization

Evaluate each model under the same controlled scenarios:

| Scenario | Purpose |
|---|---|
| Baseline | Reproducible reference condition |
| Object-pose shift | Sensitivity to initial geometry |
| Camera noise | Visual robustness |
| Brightness/lighting change | Domain-shift robustness |
| Sensor-state noise | Proprioceptive robustness |
| Added inference latency | Control robustness |
| Instruction paraphrase | Language robustness |

For each scenario, report success rate and degradation relative to baseline:

\[
Degradation_s = SR_{baseline} - SR_s
\]

---

## 6. Recommended experimental protocol

### Phase A — Framework validation

Use the mock environment and confirm that:

- success requires the hold interval;
- alignment errors prevent success;
- moving blocks prevent success;
- result files and the report are generated.

Command:

```bash
python scripts/run_mock_benchmark.py --episodes 3 --output outputs/mock
```

### Phase B — One-model baseline

Use one fixed UnifoLM checkpoint:

- 20 episodes;
- seeds 1000–1019;
- one fixed instruction;
- no perturbation;
- fixed success thresholds;
- identical simulation version and task configuration.

This establishes whether the complete inference and control path works.

### Phase C — Checkpoint selection

Evaluate the selected training checkpoints under exactly the same seeds. For example:

```text
checkpoint_epoch_05
checkpoint_epoch_10
checkpoint_epoch_15
checkpoint_epoch_20
checkpoint_best_validation_loss
```

Select the model based primarily on execution success, not training loss.

### Phase D — Baseline versus fine-tuned model

Use paired evaluation:

```text
same task
same seed
same initial state
same instruction
same horizon
same camera setup
same metric thresholds
```

The framework compares matched scenario/seed pairs using a paired bootstrap difference.

### Phase E — Robustness

Change one factor at a time. Do not combine pose shift, camera noise, and latency in the first robustness experiment because the cause of failure would become unclear.

---

## 7. LIBERO: correct use in this project

LIBERO is a benchmark for language-conditioned manipulation and knowledge transfer. Its useful evaluation principles include:

- standardized task suites;
- fixed task initial states;
- repeated rollouts;
- sparse binary task success;
- controlled object, spatial, and goal distribution shifts;
- task-level and suite-level aggregation.

### 7.1 Recommended approach

Use a **LIBERO-style evaluation protocol** in the Unitree Isaac Lab block-stacking task.

This keeps:

- the Unitree G1 embodiment;
- the G1 camera setup;
- the G1 action interface;
- the exact hand configuration used by the checkpoint;
- the actual Group 2 task.

It also adopts LIBERO's strengths: fixed initial states, repeated trials, suite-based testing, and success-rate reporting.

### 7.2 Actual LIBERO evaluation

Actual LIBERO normally uses a different robot, simulation, observation schema, and action representation. A Unitree G1 checkpoint cannot be evaluated there merely by changing the environment name.

Actual LIBERO should be used only when the checkpoint is explicitly compatible with the LIBERO action and observation spaces, such as a dedicated UnifoLM-LIBERO checkpoint.

The included adapter supports this optional path:

```bash
python scripts/run_libero_benchmark.py \
  --factory examples.libero_factory_example:create_bundle
```

The example creates the official task suite, retrieves fixed initial states, creates an `OffScreenRenderEnv`, and wraps it with the common metric runner.

### 7.3 LIBERO lifelong-learning metrics

The original LIBERO paper uses success-rate-based metrics including forward transfer, negative backward transfer, and area under the success-rate curve. These are relevant only when the project studies a sequence of tasks or catastrophic forgetting.

For the current single downstream block-stacking comparison, the immediate priorities are:

1. task success rate;
2. task quality;
3. runtime performance;
4. robustness;
5. paired baseline-versus-fine-tuned comparison.

Forward and backward transfer should be added only if Group 2 evaluates several sequentially learned tasks.

---

## 8. Failure taxonomy

Every unsuccessful rollout should receive one primary failure label:

| Failure label | Interpretation |
|---|---|
| `max_steps` | Task not completed within horizon |
| `object_out_of_workspace:<name>` | Block dropped or pushed outside valid region |
| `missing_object:<name>` | State extraction/configuration problem |
| `grasp_failure` | Hand never secures intended block, when detectable |
| `wrong_block_order` | Stack geometry is correct but sequence is wrong |
| `unstable_stack` | Temporary placement does not remain stable |
| `placement_xy_error` | Horizontal alignment remains above threshold |
| `placement_z_error` | Vertical spacing remains incorrect |
| `excessive_tilt` | One or more blocks are not upright |
| `inference_error` | Model call or action conversion failed |
| `action_dimension_mismatch` | Model action does not match controller interface |
| `camera_missing` | Required image stream absent |

The current framework automatically produces workspace, timeout, missing-object, and stable-success reasons. Additional model-specific reasons can be passed through adapter metadata.

---

## 9. Output files

### `episodes.jsonl`

One complete machine-readable result per episode.

### `episodes.csv`

Spreadsheet-compatible table for statistical analysis and plotting.

### `steps.jsonl`

Per-step diagnostic information including object positions, action, stack status, timing, and resources.

### `summary.json`

Aggregated overall and per-scenario statistics.

### `report.md`

Automatically generated human-readable result summary.

---

## 10. Final result table template

| Model | Scenario | Episodes | Success rate | 95% CI | Final XY error | Final Z error | Time to success | p95 latency | Deadline misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base UnifoLM | Baseline | 20 | — | — | — | — | — | — | — |
| Fine-tuned UnifoLM | Baseline | 20 | — | — | — | — | — | — | — |
| Fine-tuned UnifoLM | Pose shift | 20 | — | — | — | — | — | — | — |
| Fine-tuned UnifoLM | Camera noise | 20 | — | — | — | — | — | — | — |
| Fine-tuned UnifoLM | Latency | 20 | — | — | — | — | — | — | — |

---

## 11. What should be reported in the project presentation

A clear presentation should contain:

1. **Evaluation question**  
   Can the fine-tuned Group 2 policy reliably stack the blocks in Isaac Lab?

2. **Experimental controls**  
   Same seeds, same initial states, same instruction, same simulation, same horizon.

3. **Primary metric**  
   Stable task success rate with 95% confidence interval.

4. **Secondary metrics**  
   Placement error, stability, time to success, action smoothness, latency, and resources.

5. **Robustness result**  
   Success degradation under one controlled change at a time.

6. **Failure analysis**  
   Distribution of timeout, drop, alignment, instability, inference, and interface failures.

7. **Limitations**  
   Fixed-base manipulation is not whole-body manipulation; simulation success is not automatically real-robot success; actual LIBERO uses a different embodiment.

---

## 12. Recommended immediate next steps

1. Select the Dex1 configuration for the current repository quickstart, or Dex3 only when the checkpoint and hand-action mapping are compatible.
2. Copy the framework into or next to `Unitree_VLA_stack`.
3. Install it in both the simulation and VLA Python environments.
4. Add the inference timer around `predict_action`.
5. Add the passive hook after `controller.step()`.
6. Run three baseline episodes and inspect `steps.jsonl` manually.
7. Confirm block names, quaternion order, block height, target location, and simulation control frequency.
8. Run 20 baseline episodes.
9. Freeze the evaluation configuration before comparing checkpoints.
10. Evaluate the baseline and fine-tuned checkpoint with the same seeds.
11. Generate `report.md` and use its table as the basis of the project report.

---

## References

- Group 2 orchestration repository: `https://github.com/Fichtl00/Unitree_VLA_stack`
- Unitree Isaac Lab fork: `https://github.com/Fichtl00/unitree_sim_isaaclab`
- Group 2 UnifoLM adapter: `https://github.com/Fichtl00/unifolm-vla-inference-dds-shm-adapter`
- Official LIBERO repository: `https://github.com/Lifelong-Robot-Learning/LIBERO`
- LIBERO paper: *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023 Datasets and Benchmarks.
