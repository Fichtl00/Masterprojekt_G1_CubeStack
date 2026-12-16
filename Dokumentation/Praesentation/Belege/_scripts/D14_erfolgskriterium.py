"""Punkt 14: Skizze des Erfolgskriteriums (Seitenansicht + Draufsicht) mit Werten aus dem Code.
Quelle: Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/
fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py (Zeilen werden beim Lauf geprueft und in die CSV geschrieben).
Neu erzeugen: python <Belege>/_scripts/D14_erfolgskriterium.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

CFG = f"{ROOT}/Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py"
src = open(CFG).read().splitlines()


def line_of(pat):
    for i, l in enumerate(src, 1):
        if re.search(pat, l):
            return i, l.strip()
    raise SystemExit(f"Muster nicht gefunden: {pat}")


items = [
    ("Wuerfelkante CUBE_SIZE", r"^CUBE_SIZE: float = ", "0,04 m"),
    ("Funktion cubes_stacked_trihand", r"^def cubes_stacked_trihand", "Rot unten, Gelb Mitte, Gruen oben"),
    ("xy_threshold (seitlicher Versatz je Paar)", r"xy_threshold: float = 0.03", "< 3 cm (Abstand der Mittelpunkte in x-y)"),
    ("height_threshold (Hoehentoleranz)", r"height_threshold: float = 0.01", "|dz - 4 cm| < 1 cm, also 3 bis 5 cm"),
    ("height_diff (Soll-Hoehenversatz)", r"height_diff: float = CUBE_SIZE", "4 cm"),
    ("Pruefung xy", r"xy_dist < xy_threshold", "streng kleiner"),
    ("UND beider Paare", r"return torch.logical_and\(_stacked\(bottom, middle\), _stacked\(middle, top\)\)", "Rot-Gelb UND Gelb-Gruen"),
    ("Kein Greifer-Offen-Check", r"ohne Greifer-Offen-Check", "Greifer muss NICHT offen sein"),
    ("Termination success", r"success = DoneTerm\(func=cubes_stacked_trihand\)", "Episode endet im ersten Schritt, in dem das Kriterium gilt (keine Haltedauer)"),
    ("Abbruch Wuerfel gefallen", r"\"minimum_height\": 0.5", "Rot unter 0,5 m Hoehe -> Abbruch (kein Erfolg)"),
]
rows = []
for name, pat, meaning in items:
    n, txt = line_of(pat)
    rows.append([name, meaning, f"{rel(CFG)}:{n}", txt])
rows.append(["Position des Stapels", "nicht geprueft: das Stapel-Band ist nicht Teil des Kriteriums", "(keine Zeile; Funktion nutzt nur Relativpositionen)", ""])
write_csv(f"{OUT}/D14_erfolgskriterium.csv", rows, ["Parameter", "Bedeutung", "Beleg_Datei:Zeile", "Code"])
ln = {r[0]: r[2].split(":")[-1] for r in rows}

fig, (a1, a2) = new_fig(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
for a in (a1, a2):
    a.grid(False); a.set_aspect("equal")
    for s in a.spines.values(): s.set_visible(False)
# Seitenansicht (cm)
a1.add_patch(Rectangle((-8, -0.6), 16, 0.6, color="#d8d8d8"))
a1.text(7.8, -1.6, "Tisch / Stapel-Band", ha="right", fontsize=8, color=TXT2)
cols = [("Rot", RED, 0.0), ("Gelb", "#f2c200", 0.9), ("Grün", GREEN, -0.7)]
for k, (nm, c, dx) in enumerate(cols):
    a1.add_patch(Rectangle((dx - 2, 4 * k), 4, 4, facecolor=c, edgecolor="#333333", lw=1, alpha=0.9))
    a1.plot([3.8], [4 * k + 2], "o", color="#333333", ms=3)
    a1.text(dx, 4 * k + 2, nm, ha="center", va="center", fontsize=10, color="white" if nm != "Gelb" else TXT, fontweight="bold")
for k in range(2):
    x0 = 3.8
    a1.add_patch(FancyArrowPatch((x0, 4 * k + 2), (x0, 4 * k + 6), arrowstyle="<->", mutation_scale=10, color=TXT))
    a1.add_patch(Rectangle((x0 - 0.35, 4 * k + 5), 0.7, 2, color=BLUE, alpha=0.25))
    a1.text(x0 + 0.6, 4 * k + 4, "Δz = 4 cm ± 1 cm\n(3–5 cm erlaubt)", va="center", fontsize=8.5, color=TXT)
a1.text(-7.8, 11.5, "Gemessen wird\nzwischen den\nMittelpunkten\n(blau: erlaubte\nHöhe der\noberen Mitte)", fontsize=8, color=TXT2, va="top")
a1.set_xlim(-8, 10); a1.set_ylim(-2.5, 13)
a1.set_xticks([]); a1.set_yticks([])
a1.set_title("Seitenansicht", fontsize=10.5, color=TXT)
# Draufsicht
a2.add_patch(Circle((0, 0), 3, facecolor=BLUE, alpha=0.12, edgecolor=BLUE, ls="--"))
a2.add_patch(Rectangle((-2, -2), 4, 4, facecolor=RED, alpha=0.35, edgecolor="#333333"))
a2.add_patch(Rectangle((-2 + 0.9, -2 + 0.5), 4, 4, facecolor="#f2c200", alpha=0.45, edgecolor="#333333"))
a2.plot([0], [0], "o", color=RED); a2.plot([0.9], [0.5], "o", color="#b08d00")
a2.add_patch(FancyArrowPatch((0, 0), (3 * 0.707, -3 * 0.707), arrowstyle="->", mutation_scale=10, color=BLUE))
a2.text(2.3, -2.8, "r < 3 cm", color=BLUE, fontsize=9)
a2.text(0, 4.4, "Mitte des oberen Würfels muss im Kreis\num die Mitte des unteren liegen", ha="center", fontsize=8.5, color=TXT2)
a2.set_xlim(-5, 5); a2.set_ylim(-4.5, 5.8); a2.set_xticks([]); a2.set_yticks([])
a2.set_title("Draufsicht (je Paar)", fontsize=10.5, color=TXT)
fig.text(0.5, 0.035,
         f"Kein Greifer-Offen-Check (Z. {ln['Kein Greifer-Offen-Check']}) · keine Haltedauer, Episode endet sofort (Z. {ln['Termination success']}) · "
         f"Lage des Stapels auf dem Band wird nicht geprüft", ha="center", fontsize=8.5, color=RED)
finish(fig, "Erfolgskriterium: drei Würfel gestapelt (Rot unten, Gelb, Grün oben)",
       f"cubes_stacked_trihand, JointSpace_v2-Env Z. {ln['Funktion cubes_stacked_trihand']}–378: xy < 0,03 m (Z. {ln['xy_threshold (seitlicher Versatz je Paar)']}), "
       f"|Δz − 0,04| < 0,01 m (Z. {ln['height_threshold (Hoehentoleranz)']}–{ln['height_diff (Soll-Hoehenversatz)']})",
       f"{OUT}/D14_erfolgskriterium.png")
