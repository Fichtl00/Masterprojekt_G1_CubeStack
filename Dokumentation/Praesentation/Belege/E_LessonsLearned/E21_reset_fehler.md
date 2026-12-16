# 21. Zeitleiste „Reset-Fehler“

Stand: 15.12.2026, 23:50. Abbildungen und Tabellen erzeugt mit `Belege/_scripts/E_21_reset.py`.
`scratchpad/` = `$WORK_LOGS/` (Sicherung der Arbeitslogs, nicht im Repo) (flüchtig, Logs dort
vor dem Aufräumen sichern).

## Kurzfassung für die Folie

- **Fehler:** Zwischen zwei Eval-Episoden wurde die Szene nicht wirklich zurückgesetzt. Nach `env.reset()` zeigte die
  Beobachtung die Startpose, im ersten Physikschritt lief der Arm aber zurück in Richtung Endpose der vorigen Episode.
  Episode 1 war jeweils korrekt.
- **Entdeckt:** 15.12.2026 durch einen Nutzerhinweis nach dem Lauf X1_short (Videos: kein Szenen-Reset zwischen den Episoden).
- **Gemessen:** ab Episode 2 bis 1,07 rad Arm-Abweichung im ersten Schritt (X1_short), bei Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) 0,15–0,48 rad.
- **Fix:** `hard_reset()` in `Simulation/IsaacLab/scripts/tools/eval_cubestack_groot.py`: Würfel parken, Startpose als
  Gelenkziel halten, bis die Arme < 0,02 rad abweichen, dann Würfel neu streuen und 10 Schritte setzen lassen.
  Verifiziert: 11 Halteschritte, Restabweichung 0,008 rad, in allen 64 Resets seit dem Fix.
- **Folge:** Alle Mehr-Episoden-Evals vor dem Fix sind ab Episode 2 kein sauberer Modellvergleich. Sauber sind
  X1_short2, X1_s20 und Expert-Mix bis 90k (X1c).

![Zeitleiste](E21_reset_zeitleiste.png)

## Zeitleiste

| Datum | Ereignis | Beleg |
|---|---|---|
| 30.08.2026 | UnifoLM-Eval-Skript: jede Episode beginnt mit `env.reset()`, ohne Kontrolle nach dem ersten Physikschritt | git `200be24`, `Simulation/IsaacLab/scripts/tools/eval_cubestack_unifolm_vla.py` (`run_episode`) |
| 13.09.2026 | Event `reset_robot_joints` ergänzt; vorher schrieb der Reset gar keinen Gelenkzustand (Fehler „Reset-Pose falsch“, siehe E23 Nr. 6) | git `8c12797`; `Dokumentation/Simulation/cube_stack_eval_env.md` |
| Sept.–Okt. 2026 | 222 Eval-Episoden (GR00T 170, UnifoLM 52) mit je 2–5 Episoden pro Lauf. Gleicher Reset-Aufruf, aber **keine Gelenklogs**: Betroffenheit nicht nachmessbar | `eval_results/metrics/results/report.md`, `matrix.csv`; `Dokumentation/Praesentation/trainingsmethodik_belege.md` Abschnitt 1 |
| 16.10.2026 | GR00T-Eval-Skript im Repo, gleicher Reset (`env.reset()` je Episode) | git `d259863`, `eval_cubestack_groot.py` |
| 13.12.2026 | Reset-Prüfung `reset_max_dev_rad` eingeführt (Regel: ≈ 0,075 rad). Sie misst **vor** dem ersten Physikschritt und lieferte deshalb immer 0,0753 rad: Der Fehler blieb unsichtbar | `Dokumentation/Training/experiments.md` (Regeln); `eval_results/experiments/*/results.json` (`reset_max_dev_rad` = 0.0753 in allen Episoden) |
| 13.12.2026 | Ab jetzt Gelenklogs je Episode (`episode_logs/episode_XXX.npz`) | `Dokumentation/Training/status.md` (13.12., Schritt 1) |
| 13.–14.12.2026 | 13 Policy-Evals von Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) (E1, E2, E3, E3z, E2r, O3, O3v2, TE): ab Episode 2 betroffen | `E21_reset_messwerte.csv` |
| 15.12.2026, ~12:50 | X1_short (3 Episoden à 20 s): Episode 2/3 starten 0,89/1,07 rad neben der Startpose | `eval_results/experiments/X1_short_wide_A/episode_logs/`; `scratchpad/eval_v6_X1_short_wide_A.log` (Ende 12:49, „WARNUNG … 0.075 rad“ = alte Prüfung) |
| 15.12.2026, vor 13:01 | Nutzerhinweis, Diagnose und Fix `hard_reset()` (Docstring „Befund 15.12.“) | `eval_cubestack_groot.py` Zeilen 290–319; `scratchpad/x1_short_eval.sh` (zuletzt geändert 13:01; der nächste Lauf X1_short2 nutzt bereits `hard_reset`) |
| 15.12.2026, 13:13 | Verifiziert mit X1_short2: „Reset: 11 Halteschritte bis Startpose (Abw. 0.008 rad)“; `reset_max_dev_rad` jetzt 0,0077 | `scratchpad/eval_v6_X1_short2_wide_A.log`; `eval_results/experiments/X1_short2_wide_A/results.json` |
| bis 15.12.2026, 23:43 | 64 Resets in allen Eval-Logs seit dem Fix, alle 11 Halteschritte / 0,008 rad | `scratchpad/eval_v6_X1_short2_wide_A.log`, `eval_v6_X1_s20_wide_B.log`, `eval_v6_X1c_*_wide_B.log` |

**Seit wann der Fehler genau besteht, ist nicht dokumentiert.** Belegt ist nur: Der Reset-Aufruf ist seit dem
30.08. (UnifoLM) bzw. 16.10. (GR00T) derselbe, und nachgemessen ist der Fehler ab dem 13.12. (erste Gelenklogs).
Die Ursache im Detail (warum der Arm nach dem Reset zur alten Pose zieht) beschreibt der Code nur als Befund, nicht
als Mechanismus: **nicht dokumentiert**.

## Messwerte (geprüft und korrigiert)

Methode (`E_21_reset.py`): In jeder Episode die größte Abweichung der 14 Armgelenke von der Startpose
(`DATASET_INIT_STATE`, bei E3z die Nullpose) im ersten geloggten Schritt. Die Logs speichern den Zustand **nach**
`env.step`, daher wirkt dort schon die erste Policy-Aktion. Deshalb weicht auch Episode 1 ab; der Fehler zeigt sich im
Unterschied zwischen Episode 1 und den Episoden 2 ff.

| Gruppe | Episode 1 | Episoden 2 ff., 1. Schritt | Episoden 2 ff., max. Schritt 1–10 | Quelle |
|---|---|---|---|---|
| 13 Läufe Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) (vor Fix) | 0,11–0,24 rad | 0,15–0,48 rad (Median je Lauf 0,22–0,39) | 0,56–0,75 rad | `E21_reset_messwerte.csv` |
| X1_short (vor Fix) | 0,08 rad | 0,89 / 1,07 rad | 1,35 / 1,47 rad | `E21_reset_messwerte_episoden.csv` |
| X1_short2, X1_s20, Expert-Mix 40k–80k (nach Fix) | 0,04–0,15 rad | 0,03–0,17 rad | 0,19–0,54 rad | `E21_reset_messwerte.csv` |

**Korrektur der bisherigen Angabe** („0,16–0,59 rad in Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3), X1_short bis 1,37 rad“,
`Dokumentation/Praesentation/trainingsmethodik_belege.md` Abschnitt 1; Code-Kommentar in `hard_reset`: „bis 1,3 rad“):
Die Methode dahinter ist nicht dokumentiert, die Zahlen lassen sich nicht exakt nachrechnen. Vorschlag für die Folie:

- „Ab Episode 2 startete der Arm bis zu 1,1 rad neben der Startpose (X1_short), bei Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) 0,15–0,48 rad;
  nach dem Fix 0,008 rad.“

Die Abweichung von 0,15–0,48 rad bei Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) ist kleiner als bei X1_short. Ein Teil davon stammt von der ersten
Policy-Aktion (Episode 1: 0,11–0,24 rad). Bei X1_short ist der Effekt eindeutig, bei den Run-0-Läufen deutlich, aber
schwächer.

![Messwerte](E21_reset_messwerte.png)

## Betroffene Läufe

| Gruppe | Dateien | Episoden | davon ab Episode 2 | Status | Quelle |
|---|---|---|---|---|---|
| Sept./Okt. 2026 (Bericht 0/222) | 45 | 222 | 177 | wahrscheinlich betroffen, keine Gelenklogs | `eval_results/metrics/results/matrix.csv` |
| Multitask-Megamix `validation_v5_executor` (13.12.) | 5 | 25 | 20 | wahrscheinlich betroffen, keine Gelenklogs | `eval_results/groot_cubestack/validation_v5_executor/*/results.json` |
| experiments 13.–15.12. vor Fix (13 Läufe Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) + X1_short) | 14 | 125 | 111 | betroffen, nachgemessen | `eval_results/experiments/<Lauf>/episode_logs/` |
| ab 15.12. ~13 Uhr mit `hard_reset` (X1_short2, X1_s20, Expert-Mix 40k–80k) | 7 | 59 | 0 | nicht betroffen | `eval_results/experiments/<Lauf>/logs/`, Eval-Logs |

Rohdaten: `E21_reset_betroffene_laeufe.csv`.

**Nicht betroffen:** Replays (`replay_demos_in_eval_env.py` setzt Startzustand und Gelenkziel explizit per `reset_to`
und `set_joint_position_target`) und der Skript-Experte (`cubestack_scripted_expert.py` hält nach `env.reset()` 25
Schritte die Startpose; Startpose ≤ 0,008 rad laut `Dokumentation/Training/status.md`, Gate E4).

**Noch offen:** `eval_cubestack_unifolm_vla.py` nutzt weiter nur `env.reset()`. Neue UnifoLM-Evals hätten denselben
Fehler.

## Lesson Learned (Folientext)

- Eine Prüfung muss dort messen, wo der Fehler entsteht: `reset_max_dev_rad` prüfte die Beobachtung vor dem ersten
  Physikschritt und war deshalb immer grün.
- Videos jeder Episode ansehen, nicht nur Erfolgsraten: Entdeckt hat den Fehler ein Blick auf die Videos.
- Seit dem Fix wird die Startpose im Physikschritt geprüft (11 Halteschritte, 0,008 rad, geloggt je Episode).

## Dateien

- `E21_reset_zeitleiste.png` / `.csv` – Zeitleiste
- `E21_reset_messwerte.png` / `.csv` – Abweichung je Lauf (Episode 1 gegen Episoden 2 ff.)
- `E21_reset_messwerte_episoden.csv` – Rohwerte je Episode (1. Schritt, max. Schritt 1–5 und 1–10, Endpose der
  Vorepisode, `reset_max_dev_rad`, Quelle)
- `E21_reset_betroffene_laeufe.csv` – betroffene Läufe und Episoden
- Skript: `Belege/_scripts/E_21_reset.py`
