import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out_dir", type=str, required=True, help="Local dir to mirror the G1 asset folder into")
parser.add_argument("--color", nargs=3, type=float, default=[0.02, 0.02, 0.02])
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import omni.client

base = f"{ISAAC_NUCLEUS_DIR}/Robots/Unitree/G1"
out_dir = args_cli.out_dir
os.makedirs(out_dir, exist_ok=True)


def mirror_recursive(url, rel=""):
    result, entries = omni.client.list(url)
    if result != omni.client.Result.OK:
        print(">>> LIST_FAIL", url, result)
        return
    for e in entries:
        if e.relative_path.startswith("."):
            continue  # skip .thumbs and hidden files
        full_url = url.rstrip("/") + "/" + e.relative_path
        rel_path = os.path.join(rel, e.relative_path)
        is_dir = bool(e.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN)
        if is_dir:
            mirror_recursive(full_url, rel_path)
        else:
            local_path = os.path.join(out_dir, rel_path)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            result_read, _, content = omni.client.read_file(full_url)
            if result_read != omni.client.Result.OK:
                print(">>> READ_FAIL", full_url, result_read)
                continue
            with open(local_path, "wb") as f:
                f.write(memoryview(content).tobytes())
            print(">>> COPIED", rel_path, len(content), "bytes")


print(">>> MIRRORING", base, "->", out_dir)
mirror_recursive(base)
print(">>> MIRROR_DONE")

# Now recolor: open the ORIGINAL remote g1.usd, bind black material, export into the
# mirrored local dir under the same filename "g1.usd" so its relative "./configuration/..."
# references resolve against the just-copied local sibling files.
from pxr import Gf, Sdf, Usd, UsdShade

in_path = f"{base}/g1.usd"
stage = Usd.Stage.Open(in_path)
default_prim = stage.GetDefaultPrim()
looks_root = default_prim.GetPath().pathString if default_prim and default_prim.IsValid() else ""
mat_path = f"{looks_root}/Looks/HandBlack"
material = UsdShade.Material.Define(stage, mat_path)
shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*args_cli.color))
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

markers = ["left_hand_", "right_hand_"]
roots = []
for prim in stage.Traverse():
    path = prim.GetPath().pathString
    if not any(m in path for m in markers):
        continue
    if not prim.IsInstance():
        continue
    if not path.endswith("/visuals"):
        continue
    roots.append(path)

bound = []
for root_path in roots:
    root = stage.GetPrimAtPath(root_path)
    root.SetInstanceable(False)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    bound.append(root_path)

out_usd = os.path.join(out_dir, "g1.usd")
stage.GetRootLayer().Export(out_usd)
print(f">>> RECOLOR_BOUND_COUNT {len(bound)}")
print(">>> WRITTEN", out_usd)

simulation_app.close()
