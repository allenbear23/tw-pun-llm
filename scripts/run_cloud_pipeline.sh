#!/usr/bin/env bash
set -euo pipefail

# One-click Cloud GPU pipeline for tw-pun-llm:
#   1. Auto-detect GPU VRAM and pick SFT config (or use --config)
#   2. Audit dataset
#   3. Run Stage 1 SFT
#   4. Benchmark on data/golden_test.jsonl (200 unseen human items)
#   5. Optionally run Stage 2 DPO, Stage 3 GRPO/RLVR, and GGUF export

CONFIG=""
RUN_DPO=0
RUN_GRPO=0
EXPORT_GGUF=0
DRY_RUN=0
BEST_OF_N=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --run-dpo) RUN_DPO=1; shift ;;
    --run-grpo) RUN_GRPO=1; shift ;;
    --export-gguf) EXPORT_GGUF=1; shift ;;
    --best-of-n) BEST_OF_N="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

# Auto-detect GPU VRAM if --config is not specified
if [[ -z "$CONFIG" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    echo "[GPU] Detected: ${GPU_NAME} (${VRAM_MB} MB)"
    if [[ "${VRAM_MB:-0}" -ge 40000 ]]; then
      CONFIG="configs/sft_7b_bf16.yaml"
    else
      CONFIG="configs/sft_7b_t4.yaml"
    fi
  else
    echo "[GPU] nvidia-smi not found; defaulting config to configs/sft_7b_t4.yaml"
    CONFIG="configs/sft_7b_t4.yaml"
  fi
fi

echo "[Pipeline] Selected SFT config: ${CONFIG}"
python3 scripts/audit_dataset.py

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[Dry-run] Validating configs and scripts..."
  python3 scripts/train_sft.py --config "${CONFIG}" --dry-run
  [[ "$RUN_DPO" -eq 1 ]] && python3 scripts/train_dpo.py --config configs/dpo_config.yaml --dry-run
  [[ "$RUN_GRPO" -eq 1 ]] && python3 scripts/train_grpo.py --config configs/grpo_rlvr_config.yaml --dry-run
  [[ "$EXPORT_GGUF" -eq 1 ]] && python3 scripts/export_gguf.py --adapter outputs/sft-7b-t4-lora-final --dry-run
  python3 scripts/benchmark_golden.py --self-check >/dev/null
  echo "[Dry-run] All stages validated OK."
  exit 0
fi

# Resolve final SFT save dir from YAML
SFT_SAVE_DIR=$(python3 -c "import yaml; print(yaml.safe_load(open('${CONFIG}'))['training']['final_save_dir'])")

echo "[Stage 1] Running SFT..."
python3 scripts/train_sft.py --config "${CONFIG}"

echo "[Eval] Benchmarking Stage 1 SFT on data/golden_test.jsonl..."
mkdir -p reports
python3 scripts/benchmark_golden.py \
  --model "${SFT_SAVE_DIR}" \
  --best-of-n "${BEST_OF_N}" \
  --out "reports/golden_sft.json"

FINAL_ADAPTER="${SFT_SAVE_DIR}"

if [[ "$RUN_DPO" -eq 1 ]]; then
  if [[ ! -f "data/dpo_train.jsonl" && -f "data/human_metadata.jsonl" ]]; then
    echo "[Stage 2 Prep] Mining on-policy DPO pairs from data/human_metadata.jsonl..."
    python3 scripts/build_dpo_pairs.py \
      --metadata data/human_metadata.jsonl \
      --on-policy-model "${FINAL_ADAPTER}" \
      --n-samples 4
  fi
  echo "[Stage 2] Running DPO..."
  python3 scripts/train_dpo.py --config configs/dpo_config.yaml
  FINAL_ADAPTER=$(python3 -c "import yaml; print(yaml.safe_load(open('configs/dpo_config.yaml'))['training']['final_save_dir'])")
  python3 scripts/benchmark_golden.py \
    --model "${FINAL_ADAPTER}" \
    --best-of-n "${BEST_OF_N}" \
    --out "reports/golden_dpo.json"
fi

if [[ "$RUN_GRPO" -eq 1 ]]; then
  echo "[Stage 3] Running GRPO / RLVR..."
  python3 scripts/train_grpo.py --config configs/grpo_rlvr_config.yaml
  FINAL_ADAPTER=$(python3 -c "import yaml; print(yaml.safe_load(open('configs/grpo_rlvr_config.yaml'))['training']['final_save_dir'])")
  python3 scripts/benchmark_golden.py \
    --model "${FINAL_ADAPTER}" \
    --best-of-n "${BEST_OF_N}" \
    --out "reports/golden_grpo.json"
fi

if [[ "$EXPORT_GGUF" -eq 1 ]]; then
  echo "[Export] Exporting GGUF + Ollama Modelfile from ${FINAL_ADAPTER}..."
  python3 scripts/export_gguf.py --adapter "${FINAL_ADAPTER}" --quant q4_k_m
fi

echo "[Done] Pipeline finished. Final adapter: ${FINAL_ADAPTER}"
