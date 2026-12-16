# E1.1 Kontaktdiagnose Skript-Experte (rechte Hand, roter Würfel)

Je ein Versuch (`cubestack_scripted_grasp.py --contact_diag`, Würfelpose wie Versuch 0 aller
Experten-Läufe), Physik A und B. Logs: `../E1d_contact_A/`, `../E1d_contact_B/`. Auswertung
`e1d_analyze.py` → `kontakte.json`, Plot `e1d_plot.py` → `E1d_contact_plot.png`.

## Kontaktparameter (zur Laufzeit gelesen, nichts geändert)

| | Physik A | Physik B |
|---|---|---|
| Würfel statisch/dynamisch | 3,0 / 2,5 | 1,0 / 1,0 |
| Fingerglieder (palm, thumb_0–2, index_0–1, middle_0–1), Startup-Event | 1,5 / 1,2 | 1,0 / 1,0 |
| übrige Roboterglieder | 0,5 / 0,5 | 0,5 / 0,5 |
| Kombinationsmodus Würfel | `max` | `max` |
| **wirksame Reibung Finger–Würfel** | **3,0 / 2,5** | **1,0 / 1,0** |
| Würfelmasse | 0,05 kg | 0,1 kg |

- Würfel: `contact_offset` 0,01 m, `rest_offset` 0. Kante 4 cm.
- Roboter: Solver 8 Positions- und 1 Geschwindigkeitsiteration.
- Simulation: Physik-dt 5 ms, Decimation 4 (Env 50 Hz).
- Hand-Aktuatoren: Steifigkeit 60, Dämpfung 4, Effort-Limit 60.

Der Kombinationsmodus `max` setzt sich gegen den Standard `average` der Fingermaterialien durch.
Die wirksame Reibung ist also der Würfelwert.

## Befund

1. **Der Mittelfinger stößt beim Absenken auf den Tisch.** Erster Kontakt 0,32–0,34 s nach
   Beginn des Absenkens, `middle_1` gegen den Tisch mit bis zu 62 N (A) bzw. 59 N (B). Das blockiert
   das Handgelenk (1,9 cm über dem Ziel, siehe X2_smoke). Der Handteller berührt weder Würfel noch
   Tisch.
2. **Der Daumen drückt von oben auf die obere Würfelkante** (`thumb_2`, Kontakt 1,7–2,0 cm über der
   Würfelmitte, Ecke −x/+y). Kraft ≈ 100–125 N, Normale überwiegend senkrecht (z-Anteil 0,63–0,98).
3. **Der Zeigefinger berührt den Würfel nie.** `index_1` bleibt mehrere cm über und neben dem
   Würfel.
4. **Physik A:** Nach dem Abheben vom Tisch rutscht `middle_1` an die +x-Seitenfläche, 1,0–1,2 cm
   unter der Mitte. Der Würfel hängt diagonal zwischen dem Daumen oben und dem Mittelfinger unten an
   der Gegenseite. Dafür braucht der Mittelfinger Reibung/Normalkraft im Median 1,03, bis zu 2,57.
   Das geht nur mit μ 3,0.
5. **Physik B:** Der Daumen kippt den Würfel nach unten weg. Der Mittelfinger hat nur 8 Schritte
   Würfelkontakt, Reibung/Normalkraft 0,98–1,00, also Gleiten bei μ 1,0. Nach dem Hubbeginn gibt es
   keinen Kontakt mehr.

**Schluss:** Kraft fehlt nicht; der Würfel wiegt 0,5–1 N, die Kontaktkräfte liegen bei 90–125 N.
**Die Geometrie ist falsch:**
- Kontakte auf der Oberkante statt auf gegenüberliegenden Seitenflächen;
- der Daumen drückt den Würfel nach unten;
- der Zeigefinger ist ungenutzt;
- der Mittelfinger kollidiert mit dem Tisch.

Für E1.2 folgt daraus:
- Vorform, damit die Finger beim Absenken über dem Tisch bleiben;
- Seitengriff mit dem Daumen gegenüber Zeige- und Mittelfinger auf halber Würfelhöhe;
- Handgelenk so orientiert, dass die Schließrichtung waagerecht durch die Würfelmitte geht.
