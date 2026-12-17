#!/bin/bash
# Erzeugt die GIF-Vorschauen für die Root-README (Dokumentation/media/readme/).
# GitHub spielt mp4 aus dem Repo nicht inline ab, GIFs schon. Jede Vorschau verlinkt in der README auf das volle Video.
# Aufruf: DATA_ROOT=<LeRobot-Datensätze> tools/make_readme_gifs.sh
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$HOME/IsaacLab/Datasets}"
OUT="$REPO/Dokumentation/media/readme"; mkdir -p "$OUT"
E="$REPO/eval_results"

# gif <ausgabe> <speedup> <breite> <eingabe...>  (mehrere Eingaben werden nebeneinander gesetzt, gleiche Höhe)
gif(){
  local name=$1 speed=$2 width=$3; shift 3
  local n=$# inputs=() chain="" i=0
  for f in "$@"; do inputs+=(-i "$f"); chain+="[$i:v]scale=-2:240,setsar=1[v$i];"; i=$((i+1)); done
  if [ "$n" -gt 1 ]; then for j in $(seq 0 $((n-1))); do chain+="[v$j]"; done; chain+="hstack=inputs=$n[s];"; else chain+="[v0]null[s];"; fi
  chain+="[s]setpts=PTS/$speed,fps=8,scale=$width:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
  ffmpeg -v error -y "${inputs[@]}" -filter_complex "$chain" -loop 0 "$OUT/$name.gif"
  printf "%-28s %6.1f MB\n" "$name.gif" "$(echo "$(stat -c %s "$OUT/$name.gif")/1000000" | bc -l)"
}

# --- Trainingsdaten (Kopfkamera + beide Handgelenkskameras, wie im Datensatz) ---
cams(){ local ds=$1 ep=$2; for c in cam_left_high cam_left_wrist cam_right_wrist; do
  echo "$DATA_ROOT/$ds/videos/chunk-000/observation.images.$c/episode_$(printf %06d "$ep").mp4"; done; }
gif data_real 3 720 $(cams lerobot_cubestack_x1 541)          # Unitree G1_Dex3_BlockStacking, Episode 0
gif data_teleop_synth 1.5 720 $(cams lerobot_cubestack_groot_abs 0)   # eigene Teleop-Aufnahme in Isaac Lab
gif data_expert 2 720 $(cams lerobot_cubestack_x1 0)          # Skript-Experte (synth_expert_v1, Episode 0)

# --- Eval: je Modell ein Video (Raster aus 4 Kameras) ---
gif eval_unifolm_action_head 1 360 "$E/unifolm_vla_action_head_only/eval_videos_unifolm_vla_action_head_only/episode_001_action_head_only_grid.mp4"
gif eval_unifolm_real 4 360 "$E/unifolm_vla_real_kisski_v4_softarms/eval_videos_unifolm_vla_real_v5_softarms/episode_001_grid.mp4"
gif eval_unifolm_mix 4 360 "$E/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/final/episode_001_grid.mp4"
gif eval_synth_abs 1 360 "$E/groot_cubestack/eval_videos_groot_abs/episode_001_grid.mp4"
gif eval_synth_rel 4 360 "$E/groot_cubestack/eval_videos_groot_rel/episode_001_grid.mp4"
gif eval_cotrain_abs 4 360 "$E/groot_cubestack/eval_videos_groot_cotrain_abs/episode_001_grid.mp4"
gif eval_cotrain_rel 4 360 "$E/groot_cubestack/eval_videos_groot_cotrain_rel/episode_001_grid.mp4"
gif eval_megamix 4 360 "$E/groot_cubestack/eval_videos_megamix/episode_001_grid.mp4"
gif eval_cotrain_handcmd 4 360 "$E/experiments/E1_run0/episode_001_grid.mp4"
gif eval_cotrain_hold 4 360 "$E/experiments/E2_run0b/episode_001_grid.mp4"
gif eval_cotrain_hold_x3 4 360 "$E/experiments/E2_run0c/episode_001_grid.mp4"
gif eval_expertmix_30k 4 360 "$E/experiments/X1_short2_wide_A/episode_001_grid.mp4"
gif eval_expertmix_90k 3 360 "$E/experiments/X1c_60000_wide_B/episode_003_grid.mp4"
gif eval_expertmix_150k 3 360 "$E/experiments/X1c2_60000_wide_B/episode_010_grid.mp4"
gif eval_expertmix_ch40_30k 3 360 "$E/experiments/X1h40_30000_wide_B/episode_003_grid.mp4"
gif eval_expertmix_ch40_90k 3 360 "$E/experiments/X1h40c_60000_wide_B/episode_004_grid.mp4"
du -sh "$OUT"
