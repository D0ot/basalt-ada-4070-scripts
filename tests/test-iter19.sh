#!/usr/bin/env bash
# tests/test-iter19.sh - Deterministic Iteration 19 (iter/v19) 4-Stage Verification & Concurrent Benchmark Suite
# Dual-Constant Isolation (kVerifyMaxT=8 solo / kBatchVerifyMaxT=16 batch) + Dual-Slot 16-Row DFlash2 Concurrent Decoding
# Built on iter/v18 (including Patch 0032 async loan-return adapt_fast stall fix & BASALT_ASYNC_LOAN_RETURN toggle)
# Hardware target: Arch Linux + unlocked 2x Tensor Core RTX 4070 12GB (sm_89, 11,901 MHz GDDR6X) + Ryzen 9 9950X + 64GB DDR5
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${BASALT_DIR:-}" ]]; then
    if [[ -d "${SCRIPT_DIR}/Basalt-Ada/.git" ]]; then
        BASALT_DIR="$(cd "${SCRIPT_DIR}/Basalt-Ada" && pwd)"
    elif [[ -d "${SCRIPT_DIR}/../Basalt-Ada/.git" ]]; then
        BASALT_DIR="$(cd "${SCRIPT_DIR}/../Basalt-Ada" && pwd)"
    else
        BASALT_DIR="$(cd "${SCRIPT_DIR}/../repo_test/Basalt-Ada" && pwd)"
    fi
fi
if [[ -z "${BUILD_DIR:-}" ]]; then
    if [[ -d "${BASALT_DIR}/build-v19" ]]; then
        BUILD_DIR="${BASALT_DIR}/build-v19"
    else
        BUILD_DIR="${BASALT_DIR}/build"
    fi
fi
PY="${BASALT_DIR}/.venv/bin/python"
[[ -x "${PY}" ]] || PY="python3"

STAGE="${STAGE:-all}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-/tmp/basalt-iter19-results-${STAMP}}"
mkdir -p "${OUT_DIR}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

find_test_bin() {
    local name="$1"
    local cand
    for cand in "${BUILD_DIR}/${name}" "${BUILD_DIR}/tests/${name}" "${BUILD_DIR}/bin/${name}"; do
        if [[ -x "${cand}" ]]; then
            printf '%s\n' "${cand}"
            return 0
        fi
    done
    if [[ -d "${BUILD_DIR}" ]]; then
        find "${BUILD_DIR}" -maxdepth 4 -type f -executable -name "${name}" 2>/dev/null | head -n 1 || true
    fi
}

run_gate() {
    local name="$1"; shift
    local slug
    slug="$(printf '%s' "${name}" | tr -cs 'A-Za-z0-9_' '_')"
    local logfile="${OUT_DIR}/gate_${slug}.log"
    log "[Gate] ${name} ..."
    if "$@" >"${logfile}" 2>&1; then
        return 0
    fi
    local rc=$?
    printf 'ERROR: Gate %s failed (rc=%d). Tail of %s:\n' "'${name}'" "${rc}" "${logfile}" >&2
    tail -n 45 "${logfile}" >&2 || true
    exit "${rc}"
}

check_stack_frame() {
    local bin_path="$1"
    local max_sf
    max_sf="$(cuobjdump --dump-resource-usage "${bin_path}" | awk '/Stack Frame/{if ($3+0 > m) m=$3+0} END{print m+0}')"
    echo "max_stack_frame_bytes=${max_sf}"
    test "${max_sf}" -le 384
}

run_stage0() {
    log "[Stage 0] Validating 12 untouched configs (dual parallel=2, 1M kv-resident=131072), 35 plain-text patches (0001..0035), and offline tests..."
    run_gate "12-config serve.config + 35-patch plain-text audit" "${PY}" - "${SCRIPT_DIR}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
cfgs = [c for c in sorted((root / "configs").glob("qwen4-*.json")) if not c.name.endswith(".totals.json")]
assert len(cfgs) == 12, f"expected 12 configs, found {len(cfgs)}"
count_dual = 0
count_1m = 0
for c in cfgs:
    raw = json.loads(c.read_text(encoding="utf-8"))
    m = raw["models"][0] if "models" in raw and raw["models"] else raw
    vision = raw.get("vision", m.get("vision"))
    assert vision == "off", f"{c.name}: vision must be off, got {vision!r}"
    rd = float(m.get("relaxed-drafting", raw.get("relaxed-drafting", 0.0)))
    assert rd == 0.0, f"{c.name}: relaxed-drafting must be 0.0, got {rd}"
    assert m.get("ple-io") == "direct", f"{c.name}: ple-io must be direct"
    assert int(m.get("ple-row-cache", 0)) == 4194304, f"{c.name}: ple-row-cache must be 4194304"
    if c.name.endswith("-dual.json"):
        count_dual += 1
        par = int(m.get("parallel", raw.get("parallel", 1)))
        assert par == 2, f"{c.name}: dual config must keep parallel=2, got {par}"
    if c.name.endswith("-1m.json"):
        count_1m += 1
        assert m.get("kv") == "nvfp4" and m.get("qsa-idx") == "fp32" and int(m.get("kv-resident", 0)) == 131072, c.name
assert count_dual == 3, f"expected 3 *-dual.json configs, found {count_dual}"
assert count_1m == 3, f"expected 3 *-1m.json configs, found {count_1m}"
patches = sorted((root / "patch").glob("*.patch"))
assert len(patches) == 35, f"expected 35 plain-text patches (0001..0035), found {len(patches)}"
for idx, p in enumerate(patches, start=1):
    assert p.name.startswith(f"{idx:04d}-"), f"patch numbering gap at {p.name} (expected {idx:04d}-*)"
assert len(list((root / "patch").glob("*.tgz"))) == 0, "forbidden .tgz archive present in patch/"
print("12-config + 35-patch (0001..0035) audit: ok")
PY
    local bench_longctx="${SCRIPT_DIR}/tests/bench-longctx.py"
    [[ -f "${bench_longctx}" ]] || bench_longctx="${SCRIPT_DIR}/bench-longctx.py"
    run_gate "bench-longctx.py --self-test" "${PY}" "${bench_longctx}" --self-test
    run_gate "test-capability-guard.py --self-test" "${PY}" "${SCRIPT_DIR}/tests/test-capability-guard.py" --self-test
    if [[ -d "${BASALT_DIR}/tools" ]]; then
        run_gate "tools/convert & serve Python unit tests" env PYTHONPATH="${BASALT_DIR}:${BASALT_DIR}/tools/convert" "${PY}" -m unittest \
            tools.convert.test_convert \
            serve.tests.test_call_in_thinking \
            serve.tests.test_responses \
            serve.tests.test_content_fences \
            serve.tests.test_quoted_think_end \
            serve.tests.test_trim \
            serve.tests.test_sleep
    fi
}

run_stage1() {
    log "[Stage 1] Running sm_89 stack-frame audit (<= 384 B), dual_dflash2_plan_test, and CUDA kernel parity gates..."
    [[ -x "${BUILD_DIR}/basalt" ]] || { echo "Missing ${BUILD_DIR}/basalt; run ./build-basalt.sh v19 --testing first" >&2; exit 1; }
    local plan_bin
    plan_bin="$(find_test_bin dual_dflash2_plan_test)"
    if [[ -z "${plan_bin}" && -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        cmake --build "${BUILD_DIR}" --target dual_dflash2_plan_test -j "$(nproc 2>/dev/null || echo 16)"
        plan_bin="$(find_test_bin dual_dflash2_plan_test)"
    fi
    [[ -n "${plan_bin}" ]] || { echo "Missing dual_dflash2_plan_test in ${BUILD_DIR}" >&2; exit 1; }
    run_gate "dual_dflash2_plan_test (dual-constant + 2x8 batch_round + ctx_rows + DraftPolicy)" "${plan_bin}"
    run_gate "sm_89 kernel stack frame <= 384 B audit" check_stack_frame "${BUILD_DIR}/basalt"

    local spec bin args
    for spec in \
        "dflash2_parity" \
        "hc8_parity" \
        "qsa_scores_parity 20" \
        "kv_stream_parity" \
        "iq_multi_parity"
    do
        bin="${spec%% *}"
        args="${spec#${bin}}"
        local found
        found="$(find_test_bin "${bin}")"
        if [[ -n "${found}" ]]; then
            # shellcheck disable=SC2086
            run_gate "${spec}" "${found}" ${args}
        fi
    done
}

run_stage2() {
    log "[Stage 2] Dual-slot DFlash2 concurrent throughput & single-stream non-regression benchmark..."
    local preset="${PRESET:-gsq-dual}"
    local solo_preset="${SOLO_PRESET:-gsq-512k}"
    local bench_longctx="${SCRIPT_DIR}/tests/bench-longctx.py"
    [[ -f "${bench_longctx}" ]] || bench_longctx="${SCRIPT_DIR}/bench-longctx.py"
    if [[ -x "${SCRIPT_DIR}/bench-concurrent.py" ]]; then
        "${PY}" "${SCRIPT_DIR}/bench-concurrent.py" \
            --basalt "${BUILD_DIR}/basalt" \
            --config "${SCRIPT_DIR}/configs/qwen4-${preset}.json" \
            --concurrency 2 \
            --max-tokens 512 \
            --out "${OUT_DIR}/dual_${preset}.json" | tee "${OUT_DIR}/dual_${preset}.log"
    else
        log "  Run ./run-qwen4.sh ${preset} with 2 concurrent /v1/chat/completions streams -> ${OUT_DIR}/dual_${preset}.log"
    fi
    if [[ -n "${RUN_LIVE_SOLO:-}" ]]; then
        "${PY}" "${bench_longctx}" \
            --basalt "${BUILD_DIR}/basalt" \
            --config "${SCRIPT_DIR}/configs/qwen4-${solo_preset}.json" \
            --contexts 4096 \
            --out "${OUT_DIR}/solo_${solo_preset}.json" | tee "${OUT_DIR}/solo_${solo_preset}.log"
    fi
}

run_stage3() {
    log "[Stage 3] Dual-slot lifecycle, greedy bitwise logit-hash parity (concur9_logit_hash=1), and ov_active overlapped prefill+decode..."
    if [[ -n "${RUN_LIVE_LIFECYCLE:-}" ]]; then
        BASALT_EXP="concur9_logit_hash=1" "${PY}" "${SCRIPT_DIR}/tests/test-capability-guard.py" \
            --basalt "${BUILD_DIR}/basalt" \
            --config "${SCRIPT_DIR}/configs/qwen4-gsq-dual.json" | tee "${OUT_DIR}/stage3_dual_lifecycle.log"
    fi
}

case "${STAGE}" in
    0|stage0) run_stage0 ;;
    1|stage1) run_stage1 ;;
    2|stage2) run_stage2 ;;
    3|stage3) run_stage3 ;;
    all)
        run_stage0
        if [[ -x "${BUILD_DIR}/basalt" ]]; then
            run_stage1
            run_stage2
            run_stage3
        fi
        ;;
    *) echo "Usage: STAGE={0|1|2|3|all} $0" >&2; exit 2 ;;
esac
log "Iteration 19 verification suite (${STAGE}) completed cleanly -> ${OUT_DIR}"
