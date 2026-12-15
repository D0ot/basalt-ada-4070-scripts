#!/usr/bin/env bash
# Shared preset and zero-file CLI overlay resolver for ./run-qwen4.sh and ./container/scripts/basalt-serve.
# Usage (sourced):
#   source "$ROOT/scripts/resolve-preset.sh"
#   basalt_resolve_qwen4_preset "$MODE" "$CFG_DIR" || { usage >&2; exit 2; }
# Outputs in caller scope:
#   CFG             Absolute/resolved path to one of the 12 orthogonal configs/qwen4-*.json files
#   CANON_MODE      Canonical slug for accounting/totals files (e.g. iq4-256k, gsq-512k, q5-dual)
#   TIER            Quantization tier: iq4 | gsq | q5
#   MODE_OVERRIDES  Array of additional basalt serve CLI flags

basalt_resolve_qwen4_preset() {
  local mode="$1"
  local cfg_dir="$2"
  CFG=""
  CANON_MODE=""
  TIER="iq4"
  MODE_OVERRIDES=()

  case "$mode" in
    # --- 1. UD-IQ4_XS (Coding Agent default tier) ---
    iq4|code|iq4-256k|256k|default)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-256k"; TIER="iq4" ;;
    iq4-lowram|iq4-direct|direct|lowram)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-256k"; TIER="iq4"
      MODE_OVERRIDES+=(--ple-io direct) ;;
    iq4-ram)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-ram"; TIER="iq4"
      MODE_OVERRIDES+=(--ple-io ram) ;;
    iq4-auto)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-auto"; TIER="iq4"
      MODE_OVERRIDES+=(--ple-io auto) ;;
    iq4-nvfp4|code-nvfp4)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-nvfp4"; TIER="iq4"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32) ;;
    iq4-nvfp4-fp8|code-nvfp4-fp8)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-nvfp4-fp8"; TIER="iq4"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8) ;;
    iq4-512k|512k)
      CFG="$cfg_dir/qwen4-iq4-512k.json"; CANON_MODE="iq4-512k"; TIER="iq4" ;;
    iq4-512k-fp8|512k-fp8)
      CFG="$cfg_dir/qwen4-iq4-512k.json"; CANON_MODE="iq4-512k-fp8"; TIER="iq4"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8) ;;
    iq4-512k-k8v4|512k-k8v4)
      CFG="$cfg_dir/qwen4-iq4-512k.json"; CANON_MODE="iq4-512k-k8v4"; TIER="iq4"
      MODE_OVERRIDES+=(--kv k8v4 --qsa-idx fp32) ;;
    iq4-1m|1m|code-1m)
      CFG="$cfg_dir/qwen4-iq4-1m.json"; CANON_MODE="iq4-1m"; TIER="iq4" ;;
    iq4-1m-256k|1m-256k)
      CFG="$cfg_dir/qwen4-iq4-1m.json"; CANON_MODE="iq4-1m-256k"; TIER="iq4"
      MODE_OVERRIDES+=(--kv-resident 262144) ;;
    iq4-1m-fp8|1m-fp8)
      CFG="$cfg_dir/qwen4-iq4-1m.json"; CANON_MODE="iq4-1m-fp8"; TIER="iq4"
      MODE_OVERRIDES+=(--qsa-idx fp8) ;;
    iq4-dual|hermes|dual|parallel|p2|dual-cache)
      CFG="$cfg_dir/qwen4-iq4-dual.json"; CANON_MODE="iq4-dual"; TIER="iq4" ;;
    iq4-dual-nvfp4|hermes-nvfp4|dual-nvfp4)
      CFG="$cfg_dir/qwen4-iq4-dual.json"; CANON_MODE="iq4-dual-nvfp4"; TIER="iq4"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32) ;;
    iq4-mtp|256k-mtp)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-mtp"; TIER="iq4"
      MODE_OVERRIDES+=(--drafter mtp) ;;
    iq4-nomtp)
      CFG="$cfg_dir/qwen4-iq4-256k.json"; CANON_MODE="iq4-nomtp"; TIER="iq4"
      MODE_OVERRIDES+=(--spec 0 --suffix-draft 0) ;;

    # --- 2. UD-Q5_K_XL (5-bit Technical Research & Deep Learning tier) ---
    q5|research|q5-256k|q5kxl)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-256k"; TIER="q5" ;;
    q5-lowram|q5-direct)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-256k"; TIER="q5"
      MODE_OVERRIDES+=(--ple-io direct) ;;
    q5-ram)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-ram"; TIER="q5"
      MODE_OVERRIDES+=(--ple-io ram) ;;
    q5-auto)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-auto"; TIER="q5"
      MODE_OVERRIDES+=(--ple-io auto) ;;
    q5-nvfp4|research-nvfp4)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-nvfp4"; TIER="q5"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32) ;;
    q5-nvfp4-fp8|research-nvfp4-fp8)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-nvfp4-fp8"; TIER="q5"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8) ;;
    q5-512k|q5-agent)
      CFG="$cfg_dir/qwen4-q5-512k.json"; CANON_MODE="q5-512k"; TIER="q5" ;;
    q5-512k-fp8)
      CFG="$cfg_dir/qwen4-q5-512k.json"; CANON_MODE="q5-512k-fp8"; TIER="q5"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8) ;;
    q5-512k-k8v4)
      CFG="$cfg_dir/qwen4-q5-512k.json"; CANON_MODE="q5-512k-k8v4"; TIER="q5"
      MODE_OVERRIDES+=(--kv k8v4 --qsa-idx fp32) ;;
    q5-1m|research-1m)
      CFG="$cfg_dir/qwen4-q5-1m.json"; CANON_MODE="q5-1m"; TIER="q5" ;;
    q5-1m-256k)
      CFG="$cfg_dir/qwen4-q5-1m.json"; CANON_MODE="q5-1m-256k"; TIER="q5"
      MODE_OVERRIDES+=(--kv-resident 262144) ;;
    q5-1m-fp8)
      CFG="$cfg_dir/qwen4-q5-1m.json"; CANON_MODE="q5-1m-fp8"; TIER="q5"
      MODE_OVERRIDES+=(--qsa-idx fp8) ;;
    q5-dual|q5-hermes|q5-p2|q5-parallel)
      CFG="$cfg_dir/qwen4-q5-dual.json"; CANON_MODE="q5-dual"; TIER="q5" ;;
    q5-dual-nvfp4|q5-hermes-nvfp4)
      CFG="$cfg_dir/qwen4-q5-dual.json"; CANON_MODE="q5-dual-nvfp4"; TIER="q5"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32) ;;
    q5-mtp)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-mtp"; TIER="q5"
      MODE_OVERRIDES+=(--drafter mtp) ;;
    q5-nomtp)
      CFG="$cfg_dir/qwen4-q5-256k.json"; CANON_MODE="q5-nomtp"; TIER="q5"
      MODE_OVERRIDES+=(--spec 0 --suffix-draft 0) ;;

    # --- 3. GSQ-RCO-IQ3_XXS (3.25-bpw High-Residency RCO tier) ---
    gsq|iq3|gsq-256k)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-256k"; TIER="gsq" ;;
    gsq-lowram|gsq-direct|iq3-lowram)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-256k"; TIER="gsq"
      MODE_OVERRIDES+=(--ple-io direct) ;;
    gsq-ram|iq3-ram)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-ram"; TIER="gsq"
      MODE_OVERRIDES+=(--ple-io ram) ;;
    gsq-auto|iq3-auto)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-auto"; TIER="gsq"
      MODE_OVERRIDES+=(--ple-io auto) ;;
    gsq-nvfp4|iq3-nvfp4)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-nvfp4"; TIER="gsq"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32) ;;
    gsq-nvfp4-fp8|iq3-nvfp4-fp8)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-nvfp4-fp8"; TIER="gsq"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8) ;;
    gsq-512k|iq3-512k)
      CFG="$cfg_dir/qwen4-gsq-512k.json"; CANON_MODE="gsq-512k"; TIER="gsq" ;;
    gsq-512k-fp8|iq3-512k-fp8)
      CFG="$cfg_dir/qwen4-gsq-512k.json"; CANON_MODE="gsq-512k-fp8"; TIER="gsq"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8) ;;
    gsq-512k-k8v4|iq3-512k-k8v4)
      CFG="$cfg_dir/qwen4-gsq-512k.json"; CANON_MODE="gsq-512k-k8v4"; TIER="gsq"
      MODE_OVERRIDES+=(--kv k8v4 --qsa-idx fp32) ;;
    gsq-1m|iq3-1m)
      CFG="$cfg_dir/qwen4-gsq-1m.json"; CANON_MODE="gsq-1m"; TIER="gsq" ;;
    gsq-1m-256k|iq3-1m-256k)
      CFG="$cfg_dir/qwen4-gsq-1m.json"; CANON_MODE="gsq-1m-256k"; TIER="gsq"
      MODE_OVERRIDES+=(--kv-resident 262144) ;;
    gsq-1m-fp8|iq3-1m-fp8)
      CFG="$cfg_dir/qwen4-gsq-1m.json"; CANON_MODE="gsq-1m-fp8"; TIER="gsq"
      MODE_OVERRIDES+=(--qsa-idx fp8) ;;
    gsq-dual|gsq-hermes|iq3-dual)
      CFG="$cfg_dir/qwen4-gsq-dual.json"; CANON_MODE="gsq-dual"; TIER="gsq" ;;
    gsq-dual-nvfp4|gsq-hermes-nvfp4|iq3-dual-nvfp4)
      CFG="$cfg_dir/qwen4-gsq-dual.json"; CANON_MODE="gsq-dual-nvfp4"; TIER="gsq"
      MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32) ;;
    gsq-mtp)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-mtp"; TIER="gsq"
      MODE_OVERRIDES+=(--drafter mtp) ;;
    gsq-nomtp)
      CFG="$cfg_dir/qwen4-gsq-256k.json"; CANON_MODE="gsq-nomtp"; TIER="gsq"
      MODE_OVERRIDES+=(--spec 0 --suffix-draft 0) ;;

    *)
      return 1 ;;
  esac
  return 0
}
