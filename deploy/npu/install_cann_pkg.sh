#!/usr/bin/env bash
set -euo pipefail

log() { printf '[CannPkg] %s\n' "$*" >&2; }
die() { printf '[CannPkg] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: install_cann_pkg.sh [options] [pkg_date]

Options:
  --date YYYYMMDD       Package date (default: today)
  --version VERSION     CANN version (default: $CANN_VER or 9.3.0)
  --arch ARCH           aarch64 or x86_64 (default: uname -m)
  --components LIST     Comma-separated: toolkit,ops,af (default: toolkit,ops)
  --only-af             Shorthand for --components af
  --only-toolkit        Shorthand for --components toolkit
  --only-ops            Shorthand for --components ops
  --ops-toolkit         Shorthand for --components toolkit,ops
  --af-version VERSION  graph-autofusion package version (default: CANN version)
  --ops-family FAMILY   OPS family, e.g. A3; "auto" detects from NPU chip (default)
  --ops-compat FILE     JSON mapping of ChipName_NPUName to OPS family
  --install-root DIR    CANN install root (default: $ASCEND_INSTALL_ROOT or $HOME/Ascend)
  --base-dir DIR        Download directory (default: /mnt/workspace/gitCode/cann/test_dev/cann_pkgs)
  --fallback-days N     Days to try backwards when current date has no packages (default: 7)
  --skip-ops            Remove ops from selected components
  --no-clean            Keep existing CANN directories before installing Toolkit
  --keep-packages       Keep downloaded .run files after installation
  --dry-run             Detect environment and show the selected package URLs only
  -h, --help            Show this help
EOF
}

ARCH_OVERRIDE="${CANN_ARCH:-}"
CANN_VER="${CANN_VER:-9.3.0}"
AF_VER="${AF_VER:-}"
PKG_DATE="$(date +%Y%m%d)"
BASE_DIR="${CANN_PKG_BASE_DIR:-/mnt/workspace/gitCode/cann/test_dev/cann_pkgs}"
PKG_BASE_URL="${CANN_PKG_BASE_URL:-https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/package/master}"
INSTALL_ROOT="${ASCEND_INSTALL_ROOT:-${HOME}/Ascend}"
OPS_FAMILY="${CANN_OPS_FAMILY:-auto}"
OPS_COMPAT_FILE="${CANN_OPS_COMPAT_FILE:-}"
COMPONENTS="toolkit,ops"
FALLBACK_DAYS=7
SKIP_OPS=0
CLEAN_OLD=1
KEEP_PACKAGES=0
DRY_RUN=0

while (($#)); do
  case "$1" in
    --date) PKG_DATE="${2:?--date requires YYYYMMDD}"; shift 2 ;;
    --version) CANN_VER="${2:?--version requires a value}"; shift 2 ;;
    --arch) ARCH_OVERRIDE="${2:?--arch requires aarch64 or x86_64}"; shift 2 ;;
    --components) COMPONENTS="${2:?--components requires toolkit,ops,af}"; shift 2 ;;
    --only-af) COMPONENTS="af"; shift ;;
    --only-toolkit) COMPONENTS="toolkit"; shift ;;
    --only-ops) COMPONENTS="ops"; shift ;;
    --ops-toolkit) COMPONENTS="toolkit,ops"; shift ;;
    --af-version) AF_VER="${2:?--af-version requires a value}"; shift 2 ;;
    --ops-family) OPS_FAMILY="${2:?--ops-family requires a value}"; shift 2 ;;
    --ops-compat) OPS_COMPAT_FILE="${2:?--ops-compat requires a file}"; shift 2 ;;
    --install-root) INSTALL_ROOT="${2:?--install-root requires a directory}"; shift 2 ;;
    --base-dir) BASE_DIR="${2:?--base-dir requires a directory}"; shift 2 ;;
    --fallback-days) FALLBACK_DAYS="${2:?--fallback-days requires a number}"; shift 2 ;;
    --skip-ops) SKIP_OPS=1; shift ;;
    --no-clean) CLEAN_OLD=0; shift ;;
    --keep-packages) KEEP_PACKAGES=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1 (use --help)" ;;
    *) PKG_DATE="$1"; shift ;;
  esac
done

AF_VER="${AF_VER:-$CANN_VER}"
[[ "$PKG_DATE" =~ ^[0-9]{8}$ ]] || die "invalid package date: $PKG_DATE (expected YYYYMMDD)"
[[ "$CANN_VER" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid CANN version: $CANN_VER"
[[ "$AF_VER" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid AF version: $AF_VER"
[[ "$FALLBACK_DAYS" =~ ^[0-9]+$ ]] || die "invalid --fallback-days: $FALLBACK_DAYS"
[[ "$INSTALL_ROOT" == /* ]] || die "--install-root must be an absolute path"
[[ "$BASE_DIR" == /* ]] || die "--base-dir must be an absolute path"
[[ -n "$PKG_BASE_URL" ]] || die "package base URL is empty"

WANT_TOOLKIT=0
WANT_OPS=0
WANT_AF=0
IFS=',' read -r -a RAW_COMPONENTS <<<"$COMPONENTS"
for item in "${RAW_COMPONENTS[@]}"; do
  item="${item// /}"
  case "$item" in
    "") ;;
    all) WANT_TOOLKIT=1; WANT_OPS=1; WANT_AF=1 ;;
    toolkit) WANT_TOOLKIT=1 ;;
    ops) WANT_OPS=1 ;;
    af|graph-autofusion|graph_autofusion) WANT_AF=1 ;;
    *) die "unknown component: $item (expected toolkit, ops, af or all)" ;;
  esac
done
if (( SKIP_OPS )); then
  WANT_OPS=0
fi
(( WANT_TOOLKIT || WANT_OPS || WANT_AF )) || die "no component selected"

if [[ -n "$ARCH_OVERRIDE" ]]; then
  case "$ARCH_OVERRIDE" in
    aarch64|arm64) ARCH="aarch64" ;;
    x86_64|amd64) ARCH="x86_64" ;;
    *) die "unsupported architecture: $ARCH_OVERRIDE (expected aarch64 or x86_64)" ;;
  esac
else
  case "$(uname -m)" in
    aarch64|arm64) ARCH="aarch64" ;;
    x86_64|amd64) ARCH="x86_64" ;;
    *) die "unsupported host architecture: $(uname -m) (expected aarch64 or x86_64)" ;;
  esac
fi

export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
if ! command -v npu-smi >/dev/null 2>&1 && [[ -x /usr/local/bin/npu-smi ]]; then
  export PATH="/usr/local/bin:$PATH"
fi

CHIP_IDENTITIES=""
if (( WANT_OPS )); then
  if [[ "$OPS_FAMILY" == "auto" ]]; then
    command -v python3 >/dev/null 2>&1 || die "python3 is required to detect NPU chips when --ops-family is auto"
    OPS_DETECT="$(python3 - "$OPS_COMPAT_FILE" <<'PY'
import json
import os
import re
import subprocess
import sys

compat_file = sys.argv[1]
mapping = {
    "Ascend910_9362": "A3",
    "910B3": "910b",
    "Ascend910B3": "910b",
    "910B": "910b",
    "Ascend910B": "910b",
    "910B1": "910b",
    "Ascend910B1": "910b",
    "910B2": "910b",
    "Ascend910B2": "910b",
    "910B4": "910b",
    "Ascend910B4": "910b",
    "910B2C": "910b",
    "Ascend910B2C": "910b",
}
if compat_file:
    try:
        with open(compat_file, encoding="utf-8") as handle:
            extra = json.load(handle)
        if not isinstance(extra, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in extra.items()):
            raise ValueError("mapping must be a JSON object of string -> string")
        mapping.update(extra)
    except Exception as exc:
        print(f"invalid --ops-compat: {exc}", file=sys.stderr)
        sys.exit(2)

try:
    mapping_text = subprocess.check_output(["npu-smi", "info", "-m"], text=True, stderr=subprocess.DEVNULL)
except Exception as exc:
    print(f"npu-smi info -m failed: {exc}", file=sys.stderr)
    sys.exit(3)

chips = set()
for line in mapping_text.splitlines():
    match = re.match(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.+)", line)
    if match:
        chips.add((match.group(1), match.group(2)))
if not chips:
    print("npu-smi did not report any accessible NPU chip", file=sys.stderr)
    sys.exit(4)

identities, families = [], set()
for board, chip in sorted(chips):
    raw = subprocess.check_output(
        ["npu-smi", "info", "-t", "board", "-i", board, "-c", chip],
        text=True, stderr=subprocess.DEVNULL)
    fields = {}
    for line in raw.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    name = fields.get("Chip Name", "").replace(" ", "")
    number = fields.get("NPU Name", "").replace(" ", "")
    identity = f"{name}_{number}" if number and number != "NA" else name
    identities.append(identity)
    family = mapping.get(identity)
    if not family:
        print(f"unknown OPS mapping for chip identity {identity!r}; add it to --ops-compat or pass --ops-family", file=sys.stderr)
        sys.exit(5)
    families.add(family)
if len(families) != 1:
    print(f"mixed OPS families on this host: {sorted(families)}; use separate installations", file=sys.stderr)
    sys.exit(6)
print(json.dumps({"identities": sorted(set(identities)), "family": families.pop()}, ensure_ascii=False))
PY
)" || exit 1
    OPS_FAMILY="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["family"])' <<<"$OPS_DETECT")"
    CHIP_IDENTITIES="$(python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)["identities"]))' <<<"$OPS_DETECT")"
  fi
  [[ "$OPS_FAMILY" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid OPS family: $OPS_FAMILY"
fi

TOOLKIT_PKG="Ascend-cann-toolkit_${CANN_VER}_linux-${ARCH}.run"
OPS_PKG=""
AF_PKG=""
(( WANT_OPS )) && OPS_PKG="Ascend-cann-${OPS_FAMILY}-ops_${CANN_VER}_linux-${ARCH}.run"
(( WANT_AF )) && AF_PKG="cann-graph-autofusion_${AF_VER}_linux-${ARCH}.run"

SELECTED=()
(( WANT_TOOLKIT )) && SELECTED+=("toolkit")
(( WANT_OPS )) && SELECTED+=("ops")
(( WANT_AF )) && SELECTED+=("af")

PACKAGE_NAMES=()
(( WANT_TOOLKIT )) && PACKAGE_NAMES+=("$TOOLKIT_PKG")
(( WANT_OPS )) && PACKAGE_NAMES+=("$OPS_PKG")
(( WANT_AF )) && PACKAGE_NAMES+=("$AF_PKG")

log "Host architecture: ${ARCH}"
if [[ -n "$CHIP_IDENTITIES" ]]; then
  log "Detected NPU chip: ${CHIP_IDENTITIES}"
fi
log "Components: ${SELECTED[*]}"
log "CANN version: ${CANN_VER}"
(( WANT_OPS )) && log "OPS family: ${OPS_FAMILY}"
(( WANT_AF )) && log "AF version: ${AF_VER}"

if ! command -v wget >/dev/null 2>&1 && ! command -v curl >/dev/null 2>&1; then
  die "wget or curl is required for downloading packages"
fi

url_for_date() {
  local date="$1" pkg="$2"
  printf '%s/%s/%s/%s' "${PKG_BASE_URL%/}" "$date" "$ARCH" "$pkg"
}

url_exists() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -fsI --max-time 30 "$url" >/dev/null 2>&1
  else
    wget -q --spider --timeout=30 --tries=1 "$url" >/dev/null 2>&1
  fi
}

download_file() {
  local url="$1" out="$2"
  rm -f "$out"
  if command -v wget >/dev/null 2>&1; then
    wget -q --timeout=60 --tries=3 "$url" -O "$out"
  else
    curl -fsSL --retry 3 --connect-timeout 60 "$url" -o "$out"
  fi
  [[ -s "$out" ]]
}

find_package_date() {
  local offset date pkg missing
  for ((offset = 0; offset <= FALLBACK_DAYS; offset++)); do
    date="$(date -d "${PKG_DATE} -${offset} days" +%Y%m%d)"
    missing=0
    for pkg in "${PACKAGE_NAMES[@]}"; do
      if ! url_exists "$(url_for_date "$date" "$pkg")"; then
        log "Missing ${pkg} for ${date}, trying older date..."
        missing=1
        break
      fi
    done
    (( missing )) && continue
    printf '%s\n' "$date"
    return 0
  done
  return 1
}

if (( DRY_RUN )); then
  FOUND_DATE="$(find_package_date)" || die "no complete CANN package set found within ${FALLBACK_DAYS} days before ${PKG_DATE}"
  log "DRY-RUN selected date: ${FOUND_DATE}"
  for pkg in "${PACKAGE_NAMES[@]}"; do
    log "${pkg}: $(url_for_date "$FOUND_DATE" "$pkg")"
  done
  exit 0
fi

mkdir -p "$BASE_DIR"
FOUND_DATE="$(find_package_date)" || die "no complete CANN package set found within ${FALLBACK_DAYS} days before ${PKG_DATE}"
log "Using package date: ${FOUND_DATE}"

for pkg in "${PACKAGE_NAMES[@]}"; do
  url="$(url_for_date "$FOUND_DATE" "$pkg")"
  log "Downloading ${pkg} ..."
  log "  URL: ${url}"
  if ! download_file "$url" "${BASE_DIR}/${pkg}"; then
    for cleanup in "${PACKAGE_NAMES[@]}"; do rm -f "${BASE_DIR}/${cleanup}"; done
    die "failed to download ${pkg}"
  fi
  log "${pkg} downloaded ($(du -h "${BASE_DIR}/${pkg}" | cut -f1))"
done

PRIV=()
if (( EUID == 0 )); then
  PRIV=()
elif command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
  PRIV=(sudo -n)
fi
if [[ ! -w "$INSTALL_ROOT" ]] && (( EUID != 0 )) && (( ${#PRIV[@]} == 0 )); then
  die "${INSTALL_ROOT} is not writable and sudo is unavailable"
fi
INSTALL_AS=()
if [[ ! -w "$INSTALL_ROOT" ]] && (( EUID != 0 )); then
  INSTALL_AS=("${PRIV[@]}")
fi

if (( WANT_TOOLKIT && CLEAN_OLD )); then
  log "Removing old Ascend packages under ${INSTALL_ROOT} ..."
  if (( ${#PRIV[@]} )); then
    "${PRIV[@]}" rm -rf "${INSTALL_ROOT}/ascend-toolkit" "${INSTALL_ROOT}"/cann*
  else
    rm -rf "${INSTALL_ROOT}/ascend-toolkit" "${INSTALL_ROOT}"/cann*
  fi
fi
if (( ${#INSTALL_AS[@]} )); then "${INSTALL_AS[@]}" mkdir -p "$INSTALL_ROOT"; else mkdir -p "$INSTALL_ROOT"; fi
if (( ${#PRIV[@]} )) && [[ -d "$INSTALL_ROOT" ]] && find "$INSTALL_ROOT" -xdev ! -user "$(id -u)" -print -quit 2>/dev/null | grep -q .; then
  log "Fixing ownership of existing files under ${INSTALL_ROOT} ..."
  "${PRIV[@]}" find "$INSTALL_ROOT" -xdev ! -user "$(id -u)" -exec chown "$(id -u):$(id -g)" {} + >/dev/null 2>&1 || true
fi

run_installer() {
  if ((${#INSTALL_AS[@]})); then
    "${INSTALL_AS[@]}" env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME bash "$@"
  else
    env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME bash "$@"
  fi
}

if (( WANT_TOOLKIT )); then
  log "Checking ${TOOLKIT_PKG} ..."
  run_installer "${BASE_DIR}/${TOOLKIT_PKG}" --check
  log "Installing ${TOOLKIT_PKG} ..."
  run_installer "${BASE_DIR}/${TOOLKIT_PKG}" --full --quiet --install-path="${INSTALL_ROOT}"
  log "${TOOLKIT_PKG} installed successfully"
fi

if (( WANT_OPS )); then
  log "Checking ${OPS_PKG} ..."
  run_installer "${BASE_DIR}/${OPS_PKG}" --check
  log "Installing ${OPS_PKG} ..."
  run_installer "${BASE_DIR}/${OPS_PKG}" --install --quiet --install-path="${INSTALL_ROOT}"
  log "${OPS_PKG} installed successfully"
fi

if (( WANT_AF )); then
  log "Installing ${AF_PKG} ..."
  run_installer "${BASE_DIR}/${AF_PKG}" --full --quiet --pylocal --install-path="${INSTALL_ROOT}"
  log "${AF_PKG} installed successfully"
fi

if (( WANT_TOOLKIT )) && [[ -d "${INSTALL_ROOT}/cann-${CANN_VER}" && ! -e "${INSTALL_ROOT}/cann" ]]; then
  if (( ${#INSTALL_AS[@]} )); then "${INSTALL_AS[@]}" ln -s "cann-${CANN_VER}" "${INSTALL_ROOT}/cann"; else ln -s "cann-${CANN_VER}" "${INSTALL_ROOT}/cann"; fi
fi

if (( KEEP_PACKAGES == 0 )); then
  log "Removing downloaded packages from ${BASE_DIR} ..."
  for pkg in "${PACKAGE_NAMES[@]}"; do rm -f "${BASE_DIR}/${pkg}"; done
fi

log "Completed: components=${SELECTED[*]}, date=${FOUND_DATE}, arch=${ARCH}, install_root=${INSTALL_ROOT}"
