# Isaac-GR00T: verwendete Version

Alle GR00T-N1.7-Trainings- und Inferenzläufe dieses Projekts liefen auf einem lokalen Checkout von
[NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T):

- **Commit:** `3df8b3825d67f755e69141446f4315f281b9b7e6` (2026-05-07, „Add SONIC embodiment - Testing improvements/fixes“)
- **Basismodell:** `nvidia/GR00T-N1.7-3B`
- **Lokale Änderung:** eine Zeile in `gr00t/experiment/experiment.py`, damit der Trainer zusätzlich zu bzw.
  statt wandb nach TensorBoard loggt (`report_to`). Keine Änderung an Modell, Daten-Pipeline oder Loss.
  Patch: [`experiment_py_tensorboard.patch`](experiment_py_tensorboard.patch)
- **Eigene Dateien im Checkout:** `examples/CubeStack/cubestack_config_{abs,rel,abs_h40}.py` (Kopien hier im Ordner).

Wiederherstellen:

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T.git && cd Isaac-GR00T
git checkout 3df8b3825d67f755e69141446f4315f281b9b7e6
git apply <Repo>/Training/GR00T_Configs/experiment_py_tensorboard.patch
mkdir -p examples/CubeStack && cp <Repo>/Training/GR00T_Configs/cubestack_config_*.py examples/CubeStack/
```
