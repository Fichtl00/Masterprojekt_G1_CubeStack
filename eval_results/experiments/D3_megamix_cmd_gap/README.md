# D3: Command-Zustand-Lücke je Megamix-Task

Datensatz `lerobot_groot_megamix_handcmd_30hz`, je Task 10 zufällige Episoden (Seed 0). Lücke = max_j |action[t] - state[t+1]|.

| Task | Episoden | Hand: Frames mit Lücke > 0,1 rad | Arm: Frames mit Lücke > 0,1 rad | Hand-Lücke p99 (rad) | validity |
|---|---|---|---|---|---|
| Pick up the cubes and stack them. | 16 | 14% | 0% | 0.11 | ['1'] |
| stack three block | 301 | 67% | 0% | 0.30 | ['1'] |
| camera packaging | 502 | 68% | 0% | 0.43 | ['1'] |
| object placement | 210 | 63% | 2% | 0.67 | ['1'] |
| pour water | 311 | 74% | 0% | 1.01 | ['1'] |
| toasted bread | 418 | 37% | 5% | 0.33 | ['1'] |
| Put the apple into the plate. | 201 | 100% | 5% | 1.42 | ['1'] |
| Put the bottle into the plate. | 202 | 100% | 36% | 1.40 | ['1'] |
| Put the charger into the plate. | 200 | 100% | 51% | 1.05 | ['1'] |
| Put the gum into the plate. | 199 | 84% | 48% | 0.56 | ['1'] |
| Put the snack into the plate. | 200 | 100% | 27% | 1.49 | ['1'] |
| Put the tissue paper into the plate. | 205 | 100% | 58% | 1.46 | ['1'] |
| Put the doll into the plate. | 203 | 100% | 8% | 1.39 | ['1'] |

## Ursache der großen Lücke bei den Plate-Tasks (Rohdaten `unitreerobotics/G1_Dex3_*`, je 12 Episoden)

Gleiche Gelenknamen und Reihenfolge in allen Datensätzen. Ein Handgelenk gilt als eingefroren, wenn sein Zustand in > 50 % der Episoden konstant ist (std < 0,001 rad), während das Kommando sich bewegt (std > 0,05 rad).

| Datensatz | Episoden | beste Verzögerung Arm (Frames) | Arm-MAE bei dieser Verzögerung (rad) | Hand-Gelenke mit eingefrorenem Zustand (Kommando bewegt sich) |
|---|---|---|---|---|
| BlockStacking | 301 | 2 | 0.006000000052154064 | – |
| CameraPackaging | 201 | 2 | 0.006000000052154064 | – |
| GraspSquare | 301 | 2 | 0.006000000052154064 | – |
| ObjectPlacement | 210 | 2 | 0.007000000216066837 | – |
| PickApple | 201 | 4 | 0.013000000268220901 | – |
| PickBottle | 202 | 4 | 0.017999999225139618 | kRightHandThumb0 |
| PickCharger | 200 | 5 | 0.02800000086426735 | kRightHandThumb0 |
| PickDoll | 203 | 5 | 0.02800000086426735 | kLeftHandThumb0 |
| PickGum | 199 | 4 | 0.017000000923871994 | – |
| PickSnack | 200 | 4 | 0.020999999716877937 | kRightHandThumb0 |
| PickTissue | 205 | 5 | 0.03099999949336052 | – |
| Pouring | 311 | 2 | 0.007000000216066837 | – |
| ToastedBread | 418 | 3 | 0.008999999612569809 | – |
