#!/usr/bin/env bash
# =====================================================
# Run Zeek on .pcap / .pcapng under input_dir; one log dir per capture under output_dir.
#
# Expects captures to already use a .pcap or .pcapng suffix (e.g. rename CIC cap* first).
# No capinfos preflight (can false-positive on valid CIC PCAPs).
# Zeek is the source of truth; per-file failures are logged and the batch continues.
# Truncated/incomplete PCAPs: Zeek has no --dont-stop-on-error (see zeek/zeek#3497).
#   ZEEK_PCAP_REPAIR=auto (default) retries via tcpdump -r … -w (rewrites readable prefix).
# Loads zeek/site/local.zeek by path (no broken ZEEKPATH / SSH GeoIP).
#
# Usage:
#   bash scripts/run_zeek.sh [input_dir] [output_dir]
#   bash scripts/run_zeek.sh --recurse data/raw/cse-cic-ids2018/UCAP data/zeek_logs/cse-cic-ids2018/Tuesday-20-02-2018
#   RECURSE=1 bash scripts/run_zeek.sh data/raw/pcap data/zeek_logs
#   ZEEK_PCAP_REPAIR=always bash scripts/run_zeek.sh …   # repair every file before Zeek
#
# Large PCAP (e.g. UCAP172.31.69.25.pcap): split with editcap, then run on split dir:
#   editcap -c 2000000 input.pcap split_dir/part.pcap
#
# Save with LF line endings only (not CRLF).
# =====================================================
set -euo pipefail

RECURSE="${RECURSE:-0}"
MIN_CAPTURE_BYTES="${MIN_CAPTURE_BYTES:-24}"
ZEEK_PCAP_REPAIR="${ZEEK_PCAP_REPAIR:-auto}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -r | --recurse)
            RECURSE=1
            shift
            ;;
        *)
            break
            ;;
    esac
done

INPUT_DIR="${1:?Usage: bash scripts/run_zeek.sh INPUT_DIR OUTPUT_DIR}"
OUTPUT_DIR="${2:?Usage: bash scripts/run_zeek.sh INPUT_DIR OUTPUT_DIR}"

if ! command -v zeek >/dev/null 2>&1; then
    echo "[ERROR] zeek not in PATH. Install: https://docs.zeek.org/en/master/install.html" >&2
    exit 1
fi

case "${ZEEK_PCAP_REPAIR}" in
    auto | always | never) ;;
    *)
        echo "[ERROR] ZEEK_PCAP_REPAIR must be auto, always, or never (got: ${ZEEK_PCAP_REPAIR})" >&2
        exit 1
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ZEEK_LOCAL="${REPO_ROOT}/zeek/site/local.zeek"

INPUT_ABS="$(cd "${REPO_ROOT}" && realpath -m "${INPUT_DIR}")"
OUTPUT_ABS="$(cd "${REPO_ROOT}" && realpath -m "${OUTPUT_DIR}")"
FAIL_LOG="${OUTPUT_ABS}/_zeek_failures.log"
REPAIR_DIR="${OUTPUT_ABS}/_repaired_pcap"

mkdir -p "${OUTPUT_ABS}"
: >"${FAIL_LOG}"

if [[ -f "${ZEEK_LOCAL}" ]]; then
    ZEEK_POLICY=("${ZEEK_LOCAL}")
else
    ZEEK_POLICY=(local)
fi

file_size_bytes() {
    local f="$1"
    if stat --version >/dev/null 2>&1; then
        stat -c%s "${f}"
    else
        stat -f%z "${f}"
    fi
}

capture_stem() {
    local p="$1"
    local name="${p##*/}"
    name="${name%.pcapng}"
    name="${name%.pcap}"
    printf '%s' "${name}"
}

# Rewrite readable packets from a truncated PCAP (tcpdump may exit non-zero but still write output).
repair_pcap_tcpdump() {
    local src="$1"
    local dst="$2"
    if ! command -v tcpdump >/dev/null 2>&1; then
        return 1
    fi
    tcpdump -q -n -r "${src}" -w "${dst}" 2>/dev/null || true
    local sz
    sz="$(file_size_bytes "${dst}" 2>/dev/null || echo 0)"
    if [[ "${sz}" -ge "${MIN_CAPTURE_BYTES}" ]]; then
        return 0
    fi
    rm -f "${dst}"
    return 1
}

run_zeek_on() {
    local pcap_path="$1"
    local work_dir="$2"
    (
        cd "${work_dir}"
        zeek -C -r "${pcap_path}" LogAscii::use_json=F "${ZEEK_POLICY[@]}"
    )
}

declare -A SEEN=()
CAPTURES=()

FIND_ARGS=("${INPUT_ABS}")
if [[ "${RECURSE}" != "1" ]]; then
    FIND_ARGS+=(-maxdepth 1)
fi

while IFS= read -r -d '' f; do
    sz="$(file_size_bytes "${f}" 2>/dev/null || echo 0)"
    if [[ "${sz}" -lt "${MIN_CAPTURE_BYTES}" ]]; then
        echo "[SKIP] Empty or too small (${sz} bytes): $(basename "${f}")" >&2
        continue
    fi

    key="$(printf '%s' "${f}" | tr '[:upper:]' '[:lower:]')"
    if [[ -n "${SEEN[${key}]+x}" ]]; then
        continue
    fi
    SEEN["${key}"]=1
    CAPTURES+=("${f}|$(basename "${f}")")
done < <(find "${FIND_ARGS[@]}" -type f \( -iname '*.pcap' -o -iname '*.pcapng' \) -print0 | sort -z)

if [[ "${#CAPTURES[@]}" -eq 0 ]]; then
    echo "[ERROR] No .pcap / .pcapng under: ${INPUT_ABS}" >&2
    exit 1
fi

echo "========================================"
echo " Zeek batch"
echo " INPUT : ${INPUT_ABS}"
echo " OUTPUT: ${OUTPUT_ABS}"
echo " FILES : ${#CAPTURES[@]}"
echo " POLICY: ${ZEEK_POLICY[*]}"
echo " REPAIR: ${ZEEK_PCAP_REPAIR} (tcpdump rewrite for truncated PCAPs)"
echo "========================================"

if [[ "${ZEEK_PCAP_REPAIR}" != "never" ]]; then
    mkdir -p "${REPAIR_DIR}"
fi

OK=0
FAIL=0
NO_CONN=0

for entry in "${CAPTURES[@]}"; do
    pcap="${entry%%|*}"
    display="${entry#*|}"
    stem="$(capture_stem "${pcap}")"
    out="${OUTPUT_ABS}/${stem}"
    pcap_abs="$(realpath "${pcap}")"
    pcap_zeek="${pcap_abs}"
    repaired="${REPAIR_DIR}/${stem}.pcap"
    sz_human="$(du -sh "${pcap}" 2>/dev/null | cut -f1 || echo '?')"

    echo "--------------------------------------------"
    echo "[*] ${display} (${sz_human}) -> ${out}"
    mkdir -p "${out}"

    if [[ "${ZEEK_PCAP_REPAIR}" == "always" ]]; then
        if repair_pcap_tcpdump "${pcap_abs}" "${repaired}"; then
            rep_sz="$(du -sh "${repaired}" 2>/dev/null | cut -f1 || echo '?')"
            echo "[REPAIR] tcpdump -> ${repaired} (${rep_sz})"
            pcap_zeek="${repaired}"
        else
            echo "[WARN] tcpdump repair skipped or failed; using original PCAP" >&2
        fi
    fi

    set +e
    run_zeek_on "${pcap_zeek}" "${out}"
    rc=$?

    if [[ "${rc}" -ne 0 && "${ZEEK_PCAP_REPAIR}" == "auto" && "${pcap_zeek}" == "${pcap_abs}" ]]; then
        if repair_pcap_tcpdump "${pcap_abs}" "${repaired}"; then
            rep_sz="$(du -sh "${repaired}" 2>/dev/null | cut -f1 || echo '?')"
            echo "[REPAIR] Zeek failed; retry with tcpdump output (${rep_sz})"
            run_zeek_on "${repaired}" "${out}"
            rc=$?
        else
            echo "[WARN] auto repair failed (install tcpdump? apt install tcpdump)" >&2
        fi
    fi
    set -e

    if [[ "${rc}" -eq 0 ]]; then
        if [[ -f "${out}/conn.log" ]]; then
            lines="$(wc -l < "${out}/conn.log" | tr -d ' ')"
            echo "[OK] conn.log (${lines} lines)"
        else
            echo "[OK] Zeek finished (no conn.log — may have no TCP/UDP flows)"
            NO_CONN=$((NO_CONN + 1))
        fi
        OK=$((OK + 1))
    else
        echo "[FAIL] Zeek exit ${rc}: ${display}" >&2
        printf '%s\texit=%s\n' "${display}" "${rc}" >>"${FAIL_LOG}"
        FAIL=$((FAIL + 1))
    fi
done

echo ""
echo "========================================"
echo " Done: ok=${OK} failed=${FAIL} (no conn.log=${NO_CONN})"
echo " Logs : ${OUTPUT_ABS}"
if [[ "${FAIL}" -gt 0 ]]; then
    echo " Fail : ${FAIL_LOG}"
fi
echo "========================================"

if [[ "${FAIL}" -gt 0 ]]; then
    exit 1
fi
