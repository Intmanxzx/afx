#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: install_npu.sh [options]

Install the Autofuse-Debugger client on an NPU machine and verify/install the
CANN OPS package matching the detected NPU chip family.

Options:
  --home DIR              Client data directory (default: $HOME/.local/share/autofusex)
  --client-python PATH    Python used for the autofusex client environment
  --wheel FILE            Install/upgrade autofusex from a wheel
  --endpoint URL          Platform endpoint (only needed when initializing client.json)
  --token TOKEN           Platform token (only needed when initializing client.json)
  --device DEVICE         Device passed to afx init (default: npu:0)
  --cann-home DIR         CANN root containing cann/ (default: $CANN_HOME, $HOME/Ascend, or system CANN)
  --cann-repo URL         CANN release repository for downloading missing OPS
  --ops MODE              auto (default), none, or an OPS family such as A3
  --ops-compat FILE       JSON mapping of NPU chip identity to OPS family
  --ops-run FILE          Local OPS .run package to install when detection misses/mismatches
  --torch-python PATH     Write PyTorch framework Python path into testdev.json
  --tf-python PATH        Write TensorFlow framework Python path into testdev.json
  --skip-ops              Do not check or install the OPS package
  --skip-client           Only detect chips and handle OPS
  --no-start              Do not start the client daemon
  --dry-run               Print actions without changing the machine
  -h, --help              Show this help
EOF
}

log() { printf '[install-npu] %s\n' "$*" >&2; }
die() { printf '[install-npu] ERROR: %s\n' "$*" >&2; exit 1; }
run() {
  if (( DRY_RUN )); then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR="${HOME}/.local/share/autofusex"
CLIENT_PYTHON=""
WHEEL=""
ENDPOINT=""
TOKEN=""
DEVICE="npu:0"
CANN_HOME="${CANN_HOME:-}"
CANN_REPO="https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/"
OPS_MODE="auto"
OPS_COMPAT=""
OPS_RUN=""
TORCH_PYTHON=""
TF_PYTHON=""
SKIP_OPS=0
SKIP_CLIENT=0
START=1
DRY_RUN=0

while (($#)); do
  case "$1" in
    --home) HOME_DIR="${2:?--home requires a value}"; shift 2 ;;
    --client-python) CLIENT_PYTHON="${2:?--client-python requires a value}"; shift 2 ;;
    --wheel) WHEEL="${2:?--wheel requires a value}"; shift 2 ;;
    --endpoint) ENDPOINT="${2:?--endpoint requires a value}"; shift 2 ;;
    --token) TOKEN="${2:?--token requires a value}"; shift 2 ;;
    --device) DEVICE="${2:?--device requires a value}"; shift 2 ;;
    --cann-home) CANN_HOME="${2:?--cann-home requires a value}"; shift 2 ;;
    --cann-repo) CANN_REPO="${2:?--cann-repo requires a value}"; shift 2 ;;
    --ops) OPS_MODE="${2:?--ops requires a value}"; shift 2 ;;
    --ops-compat) OPS_COMPAT="${2:?--ops-compat requires a value}"; shift 2 ;;
    --ops-run) OPS_RUN="${2:?--ops-run requires a value}"; shift 2 ;;
    --torch-python) TORCH_PYTHON="${2:?--torch-python requires a value}"; shift 2 ;;
    --tf-python) TF_PYTHON="${2:?--tf-python requires a value}"; shift 2 ;;
    --skip-ops) SKIP_OPS=1; shift ;;
    --skip-client) SKIP_CLIENT=1; shift ;;
    --no-start) START=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1 (use --help)" ;;
  esac
done

[[ "$HOME_DIR" == /* ]] || die "--home must be an absolute path"
[[ "$HOME_DIR" != "/" ]] || die "invalid --home"
command -v python3 >/dev/null 2>&1 || die "python3 is required for chip/OPS detection"
command -v npu-smi >/dev/null 2>&1 || export PATH="/usr/local/bin:$PATH"

if [[ -z "$CANN_HOME" ]]; then
  for candidate in "${CANN_HOME:-}" "$HOME/Ascend" "/usr/local/Ascend/ascend-toolkit/latest"; do
    if [[ -n "$candidate" && ( -e "$candidate/cann" || -f "$candidate/opp/version.info" || -f "$candidate/compiler/version.info" ) ]]; then
      CANN_HOME="$candidate"
      break
    fi
  done
fi
[[ -n "$CANN_HOME" ]] || die "CANN root not found; pass --cann-home DIR"
CANN_HOME="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$CANN_HOME")"
if [[ -d "$CANN_HOME/cann" ]]; then
  CANN_ROOT="$CANN_HOME"
  TOOLKIT_ROOT="$CANN_HOME/cann"
else
  CANN_ROOT="$CANN_HOME"
  TOOLKIT_ROOT="$CANN_HOME"
fi
[[ -f "$TOOLKIT_ROOT/opp/version.info" || -f "$TOOLKIT_ROOT/compiler/version.info" ]] || die "CANN toolkit not found under $CANN_HOME"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|aarch64) ;;
  *) die "unsupported architecture: $ARCH" ;;
esac

TOOLKIT_VERSION=""
for info in "$TOOLKIT_ROOT/compiler/version.info" "$TOOLKIT_ROOT/opp/version.info"; do
  if [[ -f "$info" ]]; then
    TOOLKIT_VERSION="$(awk -F= '$1=="Version"{print $2; exit}' "$info" | tr -d '"\r')"
    [[ -n "$TOOLKIT_VERSION" ]] && break
  fi
done
[[ -n "$TOOLKIT_VERSION" ]] || die "cannot determine CANN Toolkit version under $TOOLKIT_ROOT"

if (( SKIP_OPS == 0 )); then
  if [[ "$OPS_MODE" == "none" ]]; then
    log "OPS handling disabled (--ops none)"
  else
    OPS_RESULT="$(python3 - "$OPS_MODE" "$OPS_COMPAT" <<'PY'
import json
import os
import re
import subprocess
import sys

mode, compat_file = sys.argv[1:3]
compat = {"Ascend910_9362": "A3"}
if compat_file:
    try:
        with open(compat_file, encoding="utf-8") as handle:
            extra = json.load(handle)
        if not isinstance(extra, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in extra.items()):
            raise ValueError("mapping must be a JSON object of string -> string")
        compat.update(extra)
    except Exception as exc:
        print(f"invalid --ops-compat: {exc}", file=sys.stderr)
        sys.exit(2)

env = os.environ.copy()
driver_dirs = []
for root in ("/usr/local/Ascend/driver",):
    for relative in ("lib64/common", "lib64/driver", "lib64"):
        directory = os.path.join(root, relative)
        if os.path.isdir(directory):
            driver_dirs.append(directory)
if driver_dirs:
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join([*driver_dirs, *([existing] if existing else [])])

try:
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], env=env, text=True, stderr=subprocess.DEVNULL)
except Exception as exc:
    print(f"npu-smi info -m failed: {exc}", file=sys.stderr)
    sys.exit(3)

chips = set()
for line in mapping.splitlines():
    match = re.match(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.+)", line)
    if match:
        chips.add((match.group(1), match.group(2)))
if not chips:
    print("npu-smi did not report any chip", file=sys.stderr)
    sys.exit(4)

identities = []
families = set()
for board, chip in sorted(chips):
    raw = subprocess.check_output(
        ["npu-smi", "info", "-t", "board", "-i", board, "-c", chip],
        env=env, text=True, stderr=subprocess.DEVNULL)
    fields = {}
    for line in raw.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    name = fields.get("Chip Name", "").replace(" ", "")
    number = fields.get("NPU Name", "").replace(" ", "")
    identity = f"{name}_{number}" if number and number != "NA" else name
    identities.append(identity)
    if mode not in ("auto", ""):
        family = mode
    else:
        family = compat.get(identity)
        if not family:
            print(f"unknown OPS mapping for chip identity {identity!r}; add it to --ops-compat", file=sys.stderr)
            sys.exit(5)
    families.add(family)
if len(families) != 1:
    print(f"mixed OPS families on this host: {sorted(families)}; use separate environments", file=sys.stderr)
    sys.exit(6)
print(json.dumps({"identities": sorted(set(identities)), "family": families.pop(), "chips": sorted(chips)}, ensure_ascii=False))
PY
)" || exit 1
    OPS_FAMILY="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["family"])' <<<"$OPS_RESULT")"
    OPS_CHIPS="$(python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)["identities"]))' <<<"$OPS_RESULT")"
    log "detected NPU chips=${OPS_CHIPS}; OPS family=${OPS_FAMILY}; CANN=${TOOLKIT_VERSION}"

    EXPECTED_OPS="Ascend-cann-${OPS_FAMILY}-ops"
    OPS_INFO=""
    for candidate in \
      "$TOOLKIT_ROOT/ascend_ops_install.info" \
      "$TOOLKIT_ROOT/${ARCH}-linux/ascend_ops_install.info" \
      "$TOOLKIT_ROOT/opp/ascend_ops_install.info"; do
      if [[ -f "$candidate" ]]; then OPS_INFO="$candidate"; break; fi
    done
    INSTALLED_OPS_PACKAGE=""
    INSTALLED_OPS_VERSION=""
    if [[ -n "$OPS_INFO" ]]; then
      INSTALLED_OPS_PACKAGE="$(awk -F= '$1=="package_name"{print $2; exit}' "$OPS_INFO" | tr -d '"\r')"
      INSTALLED_OPS_VERSION="$(awk -F= '$1=="version"{print $2; exit}' "$OPS_INFO" | tr -d '"\r')"
    fi

    if [[ "$INSTALLED_OPS_PACKAGE" == "$EXPECTED_OPS" && "$INSTALLED_OPS_VERSION" == "$TOOLKIT_VERSION" ]]; then
      log "OPS already matches: ${INSTALLED_OPS_PACKAGE} ${INSTALLED_OPS_VERSION}"
    else
      log "OPS mismatch: need ${EXPECTED_OPS} ${TOOLKIT_VERSION}; found ${INSTALLED_OPS_PACKAGE:-none} ${INSTALLED_OPS_VERSION:-none}"
      OPS_PACKAGE="$OPS_RUN"
      TMP_DIR=""
      if [[ -z "$OPS_PACKAGE" ]]; then
        TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/afx-ops-XXXXXX")"
        trap '[[ -n "${TMP_DIR:-}" ]] && rm -rf "$TMP_DIR"' EXIT
        log "locating ${EXPECTED_OPS}_${TOOLKIT_VERSION}_linux-${ARCH}.run in $CANN_REPO"
        OPS_PACKAGE="$(python3 - "$CANN_REPO" "$OPS_FAMILY" "$TOOLKIT_VERSION" "$ARCH" "$TMP_DIR" <<'PY'
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request

repo, family, version, arch, destination = sys.argv[1:6]
base = repo.rstrip("/") + "/"
name = f"Ascend-cann-{family}-ops_{version}_linux-{arch}.run"

def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "autofusex-install-npu/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", "replace")

def links(html):
    return re.findall(r'href="([^"]+)"', html)

listing = fetch(base)
releases = sorted({item.rstrip("/") for item in links(listing) if re.fullmatch(r"\d+/", item)}, key=int, reverse=True)
for release in releases:
    release_url = urllib.parse.urljoin(base, release + "/")
    if name not in links(fetch(release_url)):
        continue
    source = urllib.parse.urljoin(release_url, name)
    target = os.path.join(destination, name)
    partial = target + ".part"
    print(f"downloading {source}", file=sys.stderr)
    request = urllib.request.Request(source, headers={"User-Agent": "autofusex-install-npu/1"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as output:
        shutil.copyfileobj(response, output)
    os.replace(partial, target)
    print(target)
    sys.exit(0)
print(f"no release contains {name}", file=sys.stderr)
sys.exit(1)
PY
)" || die "failed to download matching OPS package"
      fi
      [[ -f "$OPS_PACKAGE" ]] || die "OPS package not found: $OPS_PACKAGE"
      log "checking OPS package: $OPS_PACKAGE"
      run env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME bash "$OPS_PACKAGE" --check
      INSTALL=(env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME bash "$OPS_PACKAGE" "--install-path=${CANN_ROOT}" --quiet --install --type=toolkit)
      if [[ -w "$CANN_ROOT" ]]; then
        log "installing ${EXPECTED_OPS} ${TOOLKIT_VERSION} into $CANN_ROOT"
        run "${INSTALL[@]}"
      else
        command -v sudo >/dev/null 2>&1 || die "CANN root is not writable and sudo is unavailable"
        log "installing ${EXPECTED_OPS} ${TOOLKIT_VERSION} into $CANN_ROOT (sudo)"
        run sudo -n "${INSTALL[@]}"
      fi
      OPS_INFO=""
      for candidate in \
        "$TOOLKIT_ROOT/ascend_ops_install.info" \
        "$TOOLKIT_ROOT/${ARCH}-linux/ascend_ops_install.info" \
        "$TOOLKIT_ROOT/opp/ascend_ops_install.info"; do
        if [[ -f "$candidate" ]]; then OPS_INFO="$candidate"; break; fi
      done
      if (( DRY_RUN == 0 )); then
        [[ -n "$OPS_INFO" ]] || die "OPS receipt not found after installation"
        INSTALLED_OPS_PACKAGE="$(awk -F= '$1=="package_name"{print $2; exit}' "$OPS_INFO" | tr -d '"\r')"
        INSTALLED_OPS_VERSION="$(awk -F= '$1=="version"{print $2; exit}' "$OPS_INFO" | tr -d '"\r')"
        [[ "$INSTALLED_OPS_PACKAGE" == "$EXPECTED_OPS" && "$INSTALLED_OPS_VERSION" == "$TOOLKIT_VERSION" ]] || die "installed OPS ${INSTALLED_OPS_PACKAGE} ${INSTALLED_OPS_VERSION} does not match expected ${EXPECTED_OPS} ${TOOLKIT_VERSION}"
        log "OPS installed and verified: ${INSTALLED_OPS_PACKAGE} ${INSTALLED_OPS_VERSION}"
      fi
    fi
  fi
fi

if (( SKIP_CLIENT == 0 )); then
  if [[ -z "$CLIENT_PYTHON" ]]; then
    CLIENT_PYTHON="$(command -v python3 || true)"
  fi
  [[ -n "$CLIENT_PYTHON" && -x "$CLIENT_PYTHON" ]] || die "client Python not found; pass --client-python PATH"
  if [[ -n "$WHEEL" ]]; then
    [[ -f "$WHEEL" ]] || die "wheel not found: $WHEEL"
    log "installing autofusex wheel into $CLIENT_PYTHON"
    run "$CLIENT_PYTHON" -m pip install --disable-pip-version-check -q --upgrade "$WHEEL"
  fi
  if ! "$CLIENT_PYTHON" -c 'import autofusex' >/dev/null 2>&1; then
    die "autofusex is not installed in $CLIENT_PYTHON; pass --wheel FILE"
  fi
  CLIENT_VERSION="$("$CLIENT_PYTHON" -c 'import importlib.metadata as m; print(m.version("autofusex"))')"
  log "autofusex client: ${CLIENT_VERSION} (${CLIENT_PYTHON})"

  if [[ ! -f "$HOME_DIR/client.json" ]]; then
    [[ -n "$ENDPOINT" && -n "$TOKEN" ]] || die "client.json missing; pass --endpoint URL --token TOKEN to initialize"
    log "initializing client at $HOME_DIR"
    run "$CLIENT_PYTHON" -m autofusex init --endpoint "$ENDPOINT" --token "$TOKEN" --device "$DEVICE" --data-dir "$HOME_DIR"
  else
    log "preserving existing $HOME_DIR/client.json"
  fi

  if [[ -n "$TORCH_PYTHON" || -n "$TF_PYTHON" ]]; then
    run python3 - "$HOME_DIR/testdev.json" "$TORCH_PYTHON" "$TF_PYTHON" <<'PY'
import json
import os
import sys

path, torch_python, tf_python = sys.argv[1:4]
data = {}
if os.path.isfile(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
frameworks = data.setdefault("frameworks", {})
if torch_python:
    frameworks.setdefault("PyTorch", {})["python"] = torch_python
if tf_python:
    frameworks.setdefault("TF", {})["python"] = tf_python
os.makedirs(os.path.dirname(path), exist_ok=True)
partial = path + ".tmp"
with open(partial, "w", encoding="utf-8") as handle:
    json.dump(data, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
os.replace(partial, path)
PY
  fi

  install -d "$HOME_DIR/afxx-client"
  install -m 755 "$SCRIPT_DIR/install_cann_pkg.sh" "$HOME_DIR/afxx-client/install_cann_pkg.sh"
  install -m 755 "$SCRIPT_DIR/component-update.sh" "$HOME_DIR/afxx-client/component-update.sh"
  log "installed client helper scripts under $HOME_DIR/afxx-client"

  if (( START )); then
    if pgrep -f "autofusex.client daemon run --data-dir ${HOME_DIR}" >/dev/null 2>&1; then
      log "daemon already running for $HOME_DIR"
    else
      log "starting daemon for $HOME_DIR"
      run "$CLIENT_PYTHON" -m autofusex start --data-dir "$HOME_DIR"
    fi
    if pgrep -f "autofusex.client.component_listener --home ${HOME_DIR}" >/dev/null 2>&1; then
      log "component listener already running for $HOME_DIR"
    elif (( DRY_RUN )); then
      printf '[dry-run] %q %q %q %q %q\n' nohup "$CLIENT_PYTHON" -m autofusex.client.component_listener --home "$HOME_DIR"
    else
      log "starting component listener for $HOME_DIR"
      nohup "$CLIENT_PYTHON" -m autofusex.client.component_listener --home "$HOME_DIR" >/dev/null 2>&1 &
    fi
  fi
fi

log "done"
