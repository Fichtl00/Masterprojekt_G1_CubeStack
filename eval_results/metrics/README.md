# Metriken und Evaluation für G1 CubeStack

[Ergebnisbericht](results/report.md) · [Vergleichsmatrix (CSV)](results/matrix.csv)

**Ergebnis im ausgewerteten Stand:** 0 erfolgreiche Stapelversuche in 215 protokollierten Episodeneinträgen. Die 44 JSON-Dateien enthalten je fünf Episoden. Zwei UnifoLM-Dateien (Final-Checkpoint und Final-Default) sind bytegleich. Die Gesamtzahl berücksichtigt deren fünf Einträge einmal.

## Auswertung starten

Im Projektstamm beginnen. Python ab 3.10 genügt für die Auswertung vorhandener Logs. Die Installation benötigt zunächst die angegebenen Python-Pakete.

```bash
cd eval_results/metrics
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m group2_eval.repository_results
python -m pytest -q
```

Der Befehl erzeugt `results/matrix.csv` und `results/report.md` neu. Einen neuen Lauf als `results.json` oder `eval_results_<name>.json` in einem eigenen Unterordner von `eval_results/` speichern und den Befehl wiederholen. Die Quelldateien bleiben erhalten. Zum Nachvollziehen einer Zeile den Pfad in der Spalte `source` öffnen.

## Was bedeutet die Matrix?

Eine Zeile beschreibt einen aufgezeichneten Lauf. Die Spalten enthalten Aufgabe, Action-Horizon, Glättung, Hand-Multiplikator, Dämpfung und Geschwindigkeitsfaktor, soweit sie aus dem JSON oder den entsprechenden Settings im benachbarten README auslesbar sind. Leere Felder bedeuten „nicht erfasst“. Der Quellpfad identifiziert Modell, Versuchsreihe und Konfiguration. Gleiche Dateiinhalte sind in `identical_to` markiert.

| Metrik | Berechnung und Interpretation |
|---|---|
| Erfolg | Anzahl der Episoden mit dem vom nativen Evaluator gespeicherten Wert `success=true`. |
| Erfolgsrate | Erfolge / Episoden × 100. Bei 0/5 reicht das 95-%-Wilson-Intervall pro Lauf von 0 bis rund 43,45 %. |
| Ø Schritte | Arithmetisches Mittel von `num_steps` über alle Episoden des Laufs. |
| Ø Laufzeit | Mittel von `duration_s` in Sekunden realer Laufzeit. Dazu gehören die im Episodenloop ausgeführten Operationen. Die Kennzahl misst keine isolierte Inferenzlatenz. |

Die Auswertung prüft Episodenzahl, eindeutige Episoden-IDs, boolesche Erfolgswerte, Schritte, Zeiten und Konsistenz mit der nativen Erfolgsstatistik. Da alle Läufe null Erfolge melden, lässt sich anhand der Erfolgsrate kein bester Checkpoint bestimmen. Kürzere Episoden belegen für sich keine bessere Policy. Aussagen über Teilstapel, Greiffehler, Energie oder Präzision erfordern zusätzliche Zustands- bzw. Messdaten. Die Gesamtzahl beschreibt archivierte Einträge über verschiedene Konfigurationen. Unabhängige Versuche oder identische Startbedingungen sind durch diese Dateien allein nicht belegt.

## Neue Simulation und frühere Evaluator-Version

Die vorliegenden Rollouts stammen aus den [Projekt-Evaluatoren](../../Simulation/README.md) (`Simulation/IsaacLab/scripts/tools/eval_cubestack_*.py`). Für neue GR00T- oder UnifoLM-Läufe die dortigen Skripte und passenden Modellserver verwenden. Die obige Offline-Auswertung benötigt weder GPU noch Checkpoint. Datengrundlage dieses Berichts ist der Ordner `eval_results/` im Commit `23e71440ec04f1f0de2526143a5e7d57a6bd5f7d`.

Das frühere modulare Framework v0.3 liegt mit seinen Tests bei. Einen lokalen Funktionstest mit künstlicher Umgebung aus diesem Ordner starten:

```bash
python -m scripts.run_mock_benchmark --episodes 3 --output outputs/mock
```

Mock-Ergebnisse gehören ausschließlich zum Funktionstest. Der optionale externe Unitree-Adapter setzt die SHM-Kanäle der früheren Simulationsintegration voraus. Für die nativen CubeStack-Logs wird dieser Adapter nicht benötigt. Details zur früheren Integration, LIBERO und optionalem MLflow stehen in [FRAMEWORK.md](FRAMEWORK.md).
