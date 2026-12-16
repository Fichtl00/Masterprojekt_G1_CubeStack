"""Greifgeometrie der Synth-Demos: Handgelenk (``*_wrist_yaw_link``) relativ zum Wuerfel beim Anheben.

Vorwaertskinematik (pinocchio, Kinematik-URDF der IK-Env) der geloggten Gelenkwinkel aus Replay-Logs
(``replay_demos_in_eval_env.py --log_dir``). Anhebe-Beginn = Wuerfel > 2 cm ueber der Starthoehe,
haltende Hand = naechste. Ergebnis (je Seite: dx, dy, dz, Quaternion xyzw im Becken-Rahmen) fuer
``cubestack_scripted_grasp.py --grasp_rel``. Laeuft im Container (pinocchio):

    python.sh cubestack_grasp_geometry.py --log_dir <R3c_contacts/logs> --out <grasp_rel.npy> --urdf <kinematik.urdf>

Defaults entsprechen den Container-Pfaden des Laufs R3c (``/workspace/mp/exp/...``).
"""
import argparse, numpy as np, glob, os, pinocchio as pin
ap = argparse.ArgumentParser()
ap.add_argument('--log_dir', default='/workspace/mp/exp/R3c_contacts/logs', help='Replay-Logs (*.npz) mit Kontaktdaten')
ap.add_argument('--out', default='/workspace/mp/exp/grasp_rel.npy', help='Ausgabe fuer cubestack_scripted_grasp.py --grasp_rel')
ap.add_argument('--urdf', default='/tmp/g1_29dof_with_hand_only_kinematics.urdf', help='Kinematik-URDF der IK-Env')
args = ap.parse_args()
m = pin.buildModelFromUrdf(args.urdf); d = m.createData()
print('root/joints', m.names[1], m.nq)
ENV = ['left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint','left_elbow_joint','left_wrist_roll_joint','left_wrist_pitch_joint','left_wrist_yaw_joint',
       'right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint','right_elbow_joint','right_wrist_roll_joint','right_wrist_pitch_joint','right_wrist_yaw_joint']
qi = [m.joints[m.getJointId(n)].idx_q for n in ENV]
fr = {s: m.getFrameId(f'g1_29dof_with_hand_rev_1_0_{s}_wrist_yaw_link') for s in ('left', 'right')}
pelvis = m.getFrameId('g1_29dof_with_hand_rev_1_0_pelvis'); base = np.array([0, 0, 0.85])
rel = {'left': [], 'right': []}
for f in sorted(glob.glob(os.path.join(args.log_dir, '*.npz'))):
    z = np.load(f); c = z['cube_pos']; dist = z['dist']; q = z['q']
    z0 = c[:25, :, 2].min(0)
    for k in range(3):
        up = np.where(c[25:, k, 2] - z0[k] > 0.02)[0]
        if not len(up): continue
        t = 25 + up[0]; h = int(np.argmin(dist[t, :, k])); side = ('left', 'right')[h]
        qq = pin.neutral(m); qq[qi] = q[t, :14]
        pin.framesForwardKinematics(m, d, qq)
        Tp = d.oMf[pelvis]; Tw = d.oMf[fr[side]]
        Tw_b = Tp.inverse() * Tw  # Handgelenk im Becken-Rahmen (= Roboter-Root)
        cube_b = c[t, k] - base
        rel[side].append(np.r_[Tw_b.translation - cube_b, pin.Quaternion(Tw_b.rotation).coeffs()])
for s, v in rel.items():
    v = np.array(v); print(s, len(v), 'wrist-cube (m)', np.round(np.median(v[:, :3], 0), 3), 'std', np.round(v[:, :3].std(0), 3), 'quat xyzw', np.round(np.median(v[:, 3:], 0), 3))
np.save(args.out, {s: np.array(v) for s, v in rel.items()}, allow_pickle=True)
