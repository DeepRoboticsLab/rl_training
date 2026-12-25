#!/usr/bin/env python3
"""Create exact Left-Right weight-mirrored PyTorch checkpoints & scaled ONNX teachers."""
import sys
from pathlib import Path
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from train_s10_lowspeed import ActorCritic, export_verified_onnx

ACT_PERM = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], dtype=np.int64)
ACT_SIGN = np.array([-1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1], dtype=np.float32)

OBS_PERM = np.concatenate([
    np.arange(9),
    9 + ACT_PERM,
    25 + ACT_PERM,
    41 + ACT_PERM,
])
OBS_SIGN = np.concatenate([
    np.array([-1, 1, -1, 1, -1, 1, 1, -1, -1], dtype=np.float32),
    ACT_SIGN,
    ACT_SIGN,
    ACT_SIGN,
])


def mirror_actor_weights(ac: ActorCritic, hx_scale: float = 1.0):
    with torch.no_grad():
        # Layer 0: y = x @ W0.T + b0; mirror input x -> x_mir = x[OBS_PERM] * OBS_SIGN
        # So W0_new[:, j] corresponds to original column OBS_PERM[j]? Wait:
        # (x_mir @ W0.T)_i = sum_k (x[OBS_PERM[k]] * OBS_SIGN[k]) * W0[i, k]
        # Since OBS_PERM is an involution (OBS_PERM[OBS_PERM[j]] == j) and OBS_SIGN[OBS_PERM[j]] == OBS_SIGN[j]:
        # = sum_j x[j] * (W0[i, OBS_PERM[j]] * OBS_SIGN[j])!
        w0 = ac.actor_net.actor[0].weight
        perm_t = torch.from_numpy(OBS_PERM).long()
        sign_t = torch.from_numpy(OBS_SIGN).float()
        w0.copy_(w0[:, perm_t] * sign_t.unsqueeze(0))

        # Output layer 6: a_new = a_orig[ACT_PERM] * ACT_SIGN
        ap = torch.from_numpy(ACT_PERM).long()
        asg = torch.from_numpy(ACT_SIGN).float()
        w6 = ac.actor_net.actor[6].weight
        b6 = ac.actor_net.actor[6].bias
        w6.copy_(w6[ap, :] * asg.unsqueeze(1))
        b6.copy_(b6[ap] * asg)

        if hx_scale != 1.0:
            w6[[0, 3, 6, 9], :] *= hx_scale
            b6[[0, 3, 6, 9]] *= hx_scale


def main():
    out_dir = SCRIPT_DIR / "runs/mirrored_inits"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Exact mirrored vy_pos init from spec_vy_lo/policy_best.onnx
    ac_vy = ActorCritic(init_std=0.09)
    ac_vy.actor_net.load_from_onnx(str(SCRIPT_DIR / "runs/spec_vy_lo/policy_best.onnx"))
    mirror_actor_weights(ac_vy, hx_scale=1.0)
    torch.save({"model": ac_vy.state_dict(), "it": 0}, str(out_dir / "ckpt_vy_pos_init.pt"))
    export_verified_onnx(ac_vy.actor_net, str(out_dir / "policy_vy_pos_init.onnx"))

    # 2) Exact hx=0.55 wz_neg teacher (already wz=-0.047, clr=3.74cm, tr=34.7%, sl=0.0094, t2=12.9!)
    ac_wzn = ActorCritic(init_std=0.09)
    ac_wzn.actor_net.load_from_onnx(str(SCRIPT_DIR / "runs/spec_wz_lo/policy_it0175.onnx"))
    with torch.no_grad():
        ac_wzn.actor_net.actor[6].weight[[0, 3, 6, 9], :] *= 0.55
        ac_wzn.actor_net.actor[6].bias[[0, 3, 6, 9]] *= 0.55
    export_verified_onnx(ac_wzn.actor_net, str(out_dir / "policy_wz_neg_hx55.onnx"))

    # 3) Exact mirrored hx=0.55 wz_pos init from spec_wz_lo/policy_it0175.onnx
    ac_wzp = ActorCritic(init_std=0.09)
    ac_wzp.actor_net.load_from_onnx(str(SCRIPT_DIR / "runs/spec_wz_lo/policy_it0175.onnx"))
    mirror_actor_weights(ac_wzp, hx_scale=0.55)
    torch.save({"model": ac_wzp.state_dict(), "it": 0}, str(out_dir / "ckpt_wz_pos_init.pt"))
    export_verified_onnx(ac_wzp.actor_net, str(out_dir / "policy_wz_pos_init.onnx"))

    print("Created exact mirrored inits & wz_neg_hx55 teacher successfully!")


if __name__ == "__main__":
    main()
