# Wandelt fp32-safetensors eines GR00T-Checkpoints in-place nach bf16 (Inference castet ohnehin auf bf16).
import sys, os, json, glob, torch
from safetensors.torch import load_file, save_file
d = sys.argv[1]
total = 0
for f in sorted(glob.glob(os.path.join(d, "model-*.safetensors"))):
    t = load_file(f)
    t = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v).contiguous() for k, v in t.items()}
    total += sum(v.numel() * v.element_size() for v in t.values())
    save_file(t, f + ".tmp", metadata={"format": "pt"}); os.replace(f + ".tmp", f)
idx = os.path.join(d, "model.safetensors.index.json")
j = json.load(open(idx)); j.setdefault("metadata", {})["total_size"] = total; json.dump(j, open(idx, "w"), indent=2)
open(os.path.join(d, "BF16_CONVERTED"), "w").write("ok\n")
print("bf16", d, round(total / 1e9, 2), "GB")
