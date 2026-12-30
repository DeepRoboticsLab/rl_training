#!/usr/bin/env bash
# ==============================================================================
# Lynx S10 Open-Source Bounty #1 (¥20,000) — Cloud RTX 4090 One-Click Pipeline
#
# Prerequisites on cloud GPU instance (Ubuntu 22.04, RTX 4090 24GB):
#   - Isaac Sim 5.1.0 + Isaac Lab 2.3.2 Python 3.11 environment activated
#
# Usage:
#   bash cloud_4090_pipeline.sh
# ==============================================================================

set -euo pipefail

export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y

RL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT_DIR="$(cd "${RL_DIR}/.." && pwd)"
SDK_DIR="${ROOT_DIR}/sdk_deploy"
OFFICIAL_ONNX="${SDK_DIR}/src/S10_sdk_deploy/policy/policy.onnx"
S10_XML="${SDK_DIR}/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml"
OUT_DIR="${ROOT_DIR}/artifacts_bounty1"

NUM_ENVS="${NUM_ENVS:-4096}"
CRITIC_WARMUP_ITERS="${CRITIC_WARMUP_ITERS:-60}"
FINETUNE_ITERS="${FINETUNE_ITERS:-340}"
FINETUNE_LR="${FINETUNE_LR:-5.5e-4}"
FINETUNE_KL="${FINETUNE_KL:-0.01}"
WARMSTART_STD="${WARMSTART_STD:-0.72}"
ANCHOR_COEF="${ANCHOR_COEF:-6.0}"
ENABLE_STAGE2_POLISH="${ENABLE_STAGE2_POLISH:-1}"
STAGE2_MODE="${STAGE2_MODE:-calibrate}"
HIPX_DEPLOY_SHIFT="${HIPX_DEPLOY_SHIFT:-0.0}"
STAGE2_PPO_ITERS="${STAGE2_PPO_ITERS:-480}"

mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "[1/6] Checking repositories & Python dependencies"
echo "============================================================"
if [[ ! -f "${OFFICIAL_ONNX}" ]]; then
  echo "[INFO] Cloning DeepRoboticsLab/sdk_deploy (sparse S10 + drdds)..."
  git clone --depth 1 --filter=blob:none --sparse https://github.com/DeepRoboticsLab/sdk_deploy.git "${SDK_DIR}"
  git -C "${SDK_DIR}" sparse-checkout set src/S10_sdk_deploy src/drdds
fi

if [[ ! -f "${RL_DIR}/deep_robotics_model/S10/urdf/S10.urdf" ]]; then
  echo "[INFO] Initializing deep_robotics_model submodule in rl_training..."
  git -C "${RL_DIR}" submodule update --init --recursive
fi

python -m pip install -q onnx onnxruntime mujoco pytest "rsl-rl-lib==5.0.1"
python -m pip install -e "${RL_DIR}/source/rl_training" --no-deps

echo "============================================================"
echo "[2/6] Running pre-flight unit tests & ONNX roundtrip audit"
echo "============================================================"
pytest "${RL_DIR}/tests/test_s10_bounty1.py" -v
python "${RL_DIR}/scripts/tools/s10_onnx_warmstart.py" --onnx "${OFFICIAL_ONNX}"

echo "============================================================"
echo "[3/6] Stage 1: Native Isaac Lab 57D Rough-Terrain & Thermal RL"
echo "      envs=${NUM_ENVS}, warmup=${CRITIC_WARMUP_ITERS}, iters=${FINETUNE_ITERS}"
echo "============================================================"
cd "${RL_DIR}"
STAGE1_ONNX="${OUT_DIR}/policy_stage1_isaac.onnx"
FINAL_ONNX="${OUT_DIR}/policy_bounty1_final.onnx"

python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Rough-Deeprobotics-S10-v0 \
  --headless \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${FINETUNE_ITERS}" \
  --run_name="s10_bounty1_lowspeed" \
  --init_actor_from_onnx="${OFFICIAL_ONNX}" \
  --critic_warmup_iters="${CRITIC_WARMUP_ITERS}" \
  --warmstart_std="${WARMSTART_STD}" \
  --finetune_lr="${FINETUNE_LR}" \
  --finetune_kl="${FINETUNE_KL}" \
  --teacher_anchor_coef="${ANCHOR_COEF}" \
  --export_onnx_path="${STAGE1_ONNX}"

echo "============================================================"
echo "[4/6] Exporting Stage-1 intermediate checkpoints"
echo "============================================================"
LATEST_RUN="$(ls -dt "${RL_DIR}/logs/rsl_rl/deeprobotics_s10_rough/"*s10_bounty1_lowspeed* | head -n 1)"
echo "[INFO] Latest run directory: ${LATEST_RUN}"

for CKPT in "${LATEST_RUN}"/model_*.pt; do
  [[ -e "${CKPT}" ]] || continue
  BNAME="$(basename "${CKPT}" .pt)"
  CAND_ONNX="${OUT_DIR}/policy_${BNAME}.onnx"
  python "${RL_DIR}/scripts/tools/export_onnx_fast.py" \
    --checkpoint_path "${CKPT}" \
    --robot s10 \
    --no_metadata \
    --output_path "${CAND_ONNX}"
done

echo "============================================================"
echo "[5/6] Stage 2: 1000 Hz S10.xml Pure Gemm+Elu Calibration / Polish"
echo "============================================================"
if [[ "${ENABLE_STAGE2_POLISH}" == "1" ]]; then
  PENULT_CKPT="$(ls -v "${LATEST_RUN}"/model_*.pt | tail -n 2 | head -n 1)"
  PENULT_BNAME="$(basename "${PENULT_CKPT}" .pt)"
  PENULT_ONNX="${OUT_DIR}/policy_${PENULT_BNAME}.onnx"
  PREV_ARGS=()
  if [[ -f "${PENULT_ONNX}" && "${PENULT_ONNX}" != "${STAGE1_ONNX}" ]]; then
    PREV_ARGS=(--stage1-prev-onnx "${PENULT_ONNX}" --blend-alpha 0.42)
  fi
  AUTO_ID_ARGS=()
  if [[ "${STAGE2_AUTO_ID:-1}" == "1" ]]; then
    AUTO_ID_ARGS=(--auto-identify)
  fi
  PYTHONPATH="${RL_DIR}/scripts/tools" python "${RL_DIR}/scripts/tools/polish_s10_mujoco_ppo.py" \
    --mode "${STAGE2_MODE}" \
    "${AUTO_ID_ARGS[@]}" \
    --stage1-onnx "${STAGE1_ONNX}" \
    "${PREV_ARGS[@]}" \
    --hipx-deploy-shift "${HIPX_DEPLOY_SHIFT}" \
    --official-onnx "${OFFICIAL_ONNX}" \
    --xml "${S10_XML}" \
    --out-dir "${OUT_DIR}/stage2_polish" \
    --ppo-iters "${STAGE2_PPO_ITERS}"
  cp "${OUT_DIR}/stage2_polish/policy_bounty1_polished.onnx" "${FINAL_ONNX}"
else
  cp "${STAGE1_ONNX}" "${FINAL_ONNX}"
fi

echo "============================================================"
echo "[6/6] Running 1000 Hz MuJoCo 4-Gate & Sim2Real Stress Audit"
echo "============================================================"
python "${RL_DIR}/scripts/tools/eval_s10_bounty1_mujoco.py" \
  --onnx "${FINAL_ONNX}" \
  --baseline-onnx "${OFFICIAL_ONNX}" \
  --xml "${S10_XML}" \
  --out "${OUT_DIR}/four_gate_report_final.json" \
  --stress-out "${OUT_DIR}/sim2real_stress_report.json"

sha256sum "${FINAL_ONNX}" | tee "${OUT_DIR}/SHA256SUMS.txt"
echo "[DONE] Artifacts ready in: ${OUT_DIR}"
