#!/usr/bin/env bash
# =====================================================
# Scan .pcap / .pcapng under input_dir; copy or link intact files to output_dir.
# Uses capinfos -t (preferred) or tcpdump read — optional pre-filter only.
# run_zeek.sh no longer requires this step; use when you want a clean copy dir first.
#
# Usage:
#   bash scripts/filter_valid_pcaps.sh INPUT_DIR OUTPUT_DIR
#   bash scripts/filter_valid_pcaps.sh data/raw/cse-cic-ids2018/Tuesday-20-02-2018/pcap \
#        data/raw/cse-cic-ids2018/Tuesday-20-02-2018/pcap_valid
#   bash scripts/filter_valid_pcaps.sh --link --timeout 900 INPUT OUTPUT
#   bash scripts/filter_valid_pcaps.sh --dry-run INPUT OUTPUT
#
# Then run Zeek only on the clean folder:
#   bash scripts/run_zeek.sh data/.../pcap_valid data/zeek_logs/.../Tuesday-20-02-2018
#
# Save with LF line endings only (not CRLF).
# =====================================================
set -euo pipefail

RECURSE=0
DRY_RUN=0
USE_LINK=0
MIN_CAPTURE_BYTES="${MIN_CAPTURE_BYTES:-24}"
TIMEOUT_SEC="${TIMEOUT_SEC:-600}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r | --recurse)
            RECURSE=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --link)
            USE_LINK=1
            shift
            ;;
        --timeout)
            TIMEOUT_SEC="${2:?--timeout requires seconds}"
            shift 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/filter_valid_pcaps.sh [options] INPUT_DIR OUTPUT_DIR" >&2
    echo "  Options: --recurse  --dry-run  --link  --timeout SECONDS (default ${TIMEOUT_SEC})" >&2
    exit 1
fi

INPUT_DIR="$1"
OUTPUT_DIR="$2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INPUT_ABS="$(cd "${REPO_ROOT}" && realpath -m "${INPUT_DIR}")"
OUTPUT_ABS="$(cd "${REPO_ROOT}" && realpath -m "${OUTPUT_DIR}")"

if [[ ! -d "${INPUT_ABS}" ]]; then
    echo "[ERROR] Input directory not found: ${INPUT_ABS}" >&2
    exit 1
fi

mkdir -p "${OUTPUT_ABS}"
VALID_LOG="${OUTPUT_ABS}/_valid_pcaps.log"
INVALID_LOG="${OUTPUT_ABS}/_invalid_pcaps.log"
: >"${VALID_LOG}"
: >"${INVALID_LOG}"

file_size_bytes() {
    local f="$1"
    if stat --version >/dev/null 2>&1; then
        stat -c%s "${f}"
    else
        stat -f%z "${f}"
    fi
}

run_with_timeout() {
  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground "${TIMEOUT_SEC}" "$@"
  else
    "$@"
  fi
}

# 0 = valid, 1 = invalid, 2 = timeout
validate_pcap() {
    local f="$1"
    local sz err_file rc

    sz="$(file_size_bytes "${f}")"
    if [[ "${sz}" -lt "${MIN_CAPTURE_BYTES}" ]]; then
        echo "too_small:${sz}_bytes"
        return 1
    fi

    err_file="$(mktemp)"
    if command -v capinfos >/dev/null 2>&1; then
        if run_with_timeout capinfos -t "${f}" >"${err_file}" 2>&1; then
            rm -f "${err_file}"
            return 0
        fi
        rc=$?
        if [[ "${rc}" -eq 124 ]]; then
            echo "timeout:${TIMEOUT_SEC}s_capinfos"
            rm -f "${err_file}"
            return 2
        fi
        head -c 200 "${err_file}" | tr '\n' ' '
        rm -f "${err_file}"
        return 1
    fi

    if ! command -v tcpdump >/dev/null 2>&1; then
        echo "no_capinfos_or_tcpdump"
        return 1
    fi

    if run_with_timeout tcpdump -nn -r "${f}" >"${err_file}" 2>&1; then
        rm -f "${err_file}"
        return 0
    fi
    rc=$?
    if [[ "${rc}" -eq 124 ]]; then
        echo "timeout:${TIMEOUT_SEC}s_tcpdump"
        rm -f "${err_file}"
        return 2
    fi
    grep -m1 -E 'truncated|invalid|bad-len|bigger than snaplen' "${err_file}" 2>/dev/null \
        || head -c 200 "${err_file}" | tr '\n' ' '
    rm -f "${err_file}"
    return 1
}

declare -a FILES=()
FIND_ARGS=("${INPUT_ABS}")
if [[ "${RECURSE}" != "1" ]]; then
    FIND_ARGS+=(-maxdepth 1)
fi
while IFS= read -r -d '' f; do
    FILES+=("${f}")
done < <(find "${FIND_ARGS[@]}" -type f \( -iname '*.pcap' -o -iname '*.pcapng' \) -print0 | sort -z)

TOTAL="${#FILES[@]}"
if [[ "${TOTAL}" -eq 0 ]]; then
    echo "[WARN] No .pcap / .pcapng under: ${INPUT_ABS}" >&2
    exit 0
fi

echo "[INFO] Input:  ${INPUT_ABS}"
echo "[INFO] Output: ${OUTPUT_ABS}"
echo "[INFO] Files:  ${TOTAL} | timeout=${TIMEOUT_SEC}s | mode=$(
    if [[ "${DRY_RUN}" -eq 1 ]]; then echo dry-run
    elif [[ "${USE_LINK}" -eq 1 ]]; then echo hardlink
    else echo copy
    fi
)"
if command -v capinfos >/dev/null 2>&1; then
    echo "[INFO] Validator: capinfos -t (install: apt install tshark)"
else
    echo "[INFO] Validator: tcpdump full read (slower; apt install tshark for capinfos)"
fi

OK=0
BAD=0
TMO=0
IDX=0

for f in "${FILES[@]}"; do
    IDX=$((IDX + 1))
    base="$(basename "${f}")"
    dest="${OUTPUT_ABS}/${base}"
    printf '[%d/%d] %s ... ' "${IDX}" "${TOTAL}" "${base}"

    set +e
    reason="$(validate_pcap "${f}" 2>&1)"
    vrc=$?
    set -e

    if [[ "${vrc}" -eq 0 ]]; then
        echo "OK"
        OK=$((OK + 1))
        printf '%s\n' "${f}" >>"${VALID_LOG}"
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            continue
        fi
        if [[ -e "${dest}" ]]; then
            rm -f "${dest}"
        fi
        if [[ "${USE_LINK}" -eq 1 ]]; then
            if ! ln "${f}" "${dest}" 2>/dev/null; then
                cp -f "${f}" "${dest}"
            fi
        else
            cp -f "${f}" "${dest}"
        fi
    elif [[ "${vrc}" -eq 2 ]]; then
        echo "TIMEOUT (${reason})"
        TMO=$((TMO + 1))
        printf '%s\t%s\n' "${f}" "${reason}" >>"${INVALID_LOG}"
    else
        echo "INVALID (${reason})"
        BAD=$((BAD + 1))
        printf '%s\t%s\n' "${f}" "${reason}" >>"${INVALID_LOG}"
    fi
done

echo "[DONE] valid=${OK} invalid=${BAD} timeout=${TMO} (of ${TOTAL})"
echo "[INFO] Valid list:   ${VALID_LOG}"
echo "[INFO] Invalid list: ${INVALID_LOG}"
if [[ "${OK}" -gt 0 && "${DRY_RUN}" -eq 0 ]]; then
    echo "[INFO] Run Zeek on clean folder:"
    echo "       bash scripts/run_zeek.sh ${OUTPUT_DIR} data/zeek_logs/<your-day>"
fi
if [[ "${BAD}" -gt 0 || "${TMO}" -gt 0 ]]; then
    exit 1
fi
