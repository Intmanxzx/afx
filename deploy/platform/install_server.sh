#!/usr/bin/env bash
# Install or upgrade the AutofuseX platform server under systemd.
# Creates a new venv per wheel digest, keeps the data directory, restarts,
# then proves the service really runs the new interpreter and wheel. A failed
# check restores the previous unit file; a drop-in that could redirect
# ExecStart is rejected up front.
set -euo pipefail
usage() {
  cat <<'HELP'
Usage: install_server.sh --wheel FILE --root DIR [--port 8100] [--user USER] [--service afx-platform] [--python python3] [--memory-max 600M] [--read-processes 0]
  ROOT/data holds core.db, content.db, stats.db and secret.key (created on first start).
  ROOT/CURRENT records the deployment that passed verification.
  The service must not have systemd drop-ins: they can override the ExecStart
  this script writes, so the server would keep running an older release.
  Users and tokens are issued afterwards with:
    ROOT/bin/afx server --data ROOT/data user add NAME --role admin
    ROOT/bin/afx server --data ROOT/data token issue NAME   # one token per user; reissuing revokes the old one
HELP
}
WHEEL=; ROOT=; PORT=8100; USER_NAME=$(id -un); SERVICE=afx-platform; PYTHON_BIN=python3; MEMORY_MAX=600M; READ_PROCESSES=0
SUDO=(); SYSTEMCTL=(systemctl); CURL=(curl); UNIT_DIR=/etc/systemd/system

# --- Checks that only read state; kept free of side effects for tests. ---
has_dropins() {  # SERVICE
  local paths
  paths=$("${SYSTEMCTL[@]}" show "$1" -p DropInPaths --value 2>/dev/null || true)
  [[ -n $paths || -d $UNIT_DIR/$1.service.d ]]
}
expected_version() { "$1/bin/python" -I -c 'import importlib.metadata as m; print(m.version("autofusex"))'; }
# Read the merged unit, not the file written here: that is what systemd starts.
effective_execstart() { "${SYSTEMCTL[@]}" show "$1" -p ExecStart --value 2>/dev/null; }
served_version() {  # URL PYTHON
  "${CURL[@]}" -fsS "$1/healthz" | "$2" -I -c 'import json,sys; print(json.load(sys.stdin)["data"]["version"])'
}
verify_deployment() {  # SERVICE VENV URL PYTHON
  local effective served expected
  effective=$(effective_execstart "$1") || return 1
  if [[ $effective != *"$2/bin/python"* ]]; then
    echo "!! $1 is not running $2/bin/python; effective ExecStart:" >&2
    echo "   $effective" >&2
    return 1
  fi
  expected=$(expected_version "$2")
  if ! served=$(served_version "$3" "$4") || [[ $served != "$expected" ]]; then
    echo "!! /healthz reports version '${served:-unavailable}', expected '$expected'" >&2
    return 1
  fi
}
write_current() {  # FILE VERSION WHEEL VENV UNIT
  printf 'version=%s\nwheel=%s\nwheel_sha256=%s\nvenv=%s\nunit=%s\ndeployed_at=%s\n' \
    "$2" "$3" "$(sha256sum "$3" | cut -c1-64)" "$4" "$5" "$(date -Is)" > "$1"
}

main() {
  while (($#)); do
    [[ $1 == -h || $1 == --help ]] && { usage; exit 0; }
    (($# >= 2)) || { usage >&2; exit 2; }
    case $1 in
      --wheel) WHEEL=$2;; --root) ROOT=$2;; --port) PORT=$2;; --user) USER_NAME=$2;;
      --service) SERVICE=$2;; --python) PYTHON_BIN=$2;;
      --memory-max) MEMORY_MAX=$2;;
      --read-processes) READ_PROCESSES=$2;;
      *) echo "Unknown option: $1" >&2; exit 2;;
    esac
    shift 2
  done
  [[ -f $WHEEL && $ROOT == /* && $PORT =~ ^[0-9]+$ && $SERVICE =~ ^[a-zA-Z0-9_-]+$ && $MEMORY_MAX =~ ^[1-9][0-9]*[KMG]?$ && $READ_PROCESSES =~ ^[0-8]$ ]] || { usage >&2; exit 2; }
  ((EUID == 0)) || SUDO=(sudo)
  UNIT="$UNIT_DIR/$SERVICE.service"
  if has_dropins "$SERVICE"; then
    echo "Refusing to deploy: $SERVICE has systemd drop-ins that may override ExecStart." >&2
    echo "Merge them into the unit (memory and read processes are script flags), remove them, then rerun:" >&2
    "${SYSTEMCTL[@]}" show "$SERVICE" -p DropInPaths --value >&2 2>/dev/null || true
    exit 1
  fi
  umask 077
  mkdir -p "$ROOT/deployments" "$ROOT/data" "$ROOT/bin"
  DIGEST=$(sha256sum "$WHEEL" | cut -c1-16)
  VENV="$ROOT/deployments/platform-$DIGEST"
  if [[ ! -x $VENV/bin/python ]]; then
    "$PYTHON_BIN" -m venv "$VENV"
  fi
  # Reinstall on every deployment, even when the digest directory already
  # exists. This repairs partially-installed environments and guarantees that
  # wheel dependencies (including PyYAML used by task configuration) are present.
  "$VENV/bin/python" -m pip install -q --upgrade "$WHEEL"
  # The venv may be created by root while the service runs as USER_NAME.
  # Keep the deployment private, but make the interpreter and installed files
  # traversable/readable by that service account.
  chmod -R u+rwX,go+rX "$VENV"
  (cd / && "$VENV/bin/python" -I -c 'import autofusex, importlib.metadata as m; print(autofusex.__file__, m.version("autofusex"))')
  # Prove the new code opens (and migrates) the data directory before switching the service.
  "$VENV/bin/python" -I -c 'import sys; from autofusex.server.server import create_server; s=create_server(sys.argv[1], port=0); s.server_close()' "$ROOT/data"
  VERSION=$(expected_version "$VENV")
  # Keep the unit that currently works so a failed switch can be undone.
  local previous=
  if [[ -f $UNIT ]]; then previous="$ROOT/deployments/previous-unit.conf"; cp -p "$UNIT" "$previous"; fi
  cat > "$ROOT/bin/afx" <<EOF2
#!/usr/bin/env bash
exec "$VENV/bin/python" -I -m afx "\$@"
EOF2
  chmod 755 "$ROOT/bin/afx"
  "${SUDO[@]}" tee "$UNIT" >/dev/null <<EOF2
[Unit]
Description=AutofuseX platform server
After=network.target
[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ROOT
ExecStart=$VENV/bin/python -I -m afx server --data $ROOT/data serve --host 127.0.0.1 --port $PORT --read-processes $READ_PROCESSES
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=$ROOT/data
MemoryMax=$MEMORY_MAX
[Install]
WantedBy=multi-user.target
EOF2
  "${SUDO[@]}" "${SYSTEMCTL[@]}" daemon-reload
  "${SUDO[@]}" "${SYSTEMCTL[@]}" enable "$SERVICE" >/dev/null
  "${SUDO[@]}" "${SYSTEMCTL[@]}" restart "$SERVICE"
  local healthy=
  for _ in $(seq 1 30); do
    if "${CURL[@]}" -fsS "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then healthy=1; break; fi
    sleep 1
  done
  if [[ -z $healthy ]] || ! verify_deployment "$SERVICE" "$VENV" "http://127.0.0.1:$PORT" "$VENV/bin/python"; then
    [[ -n $healthy ]] || echo "$SERVICE did not become healthy; see: journalctl -u $SERVICE" >&2
    echo "Deployment verification failed; restoring the previous unit." >&2
    if [[ -n $previous ]]; then
      "${SUDO[@]}" cp -p "$previous" "$UNIT"
    else
      "${SUDO[@]}" "${SYSTEMCTL[@]}" stop "$SERVICE" 2>/dev/null || true
      "${SUDO[@]}" rm -f "$UNIT"
    fi
    "${SUDO[@]}" "${SYSTEMCTL[@]}" daemon-reload
    [[ -n $previous ]] && "${SUDO[@]}" "${SYSTEMCTL[@]}" restart "$SERVICE"
    exit 1
  fi
  write_current "$ROOT/CURRENT" "$VERSION" "$WHEEL" "$VENV" "$UNIT"
  echo "$SERVICE is up on 127.0.0.1:$PORT using $VENV (autofusex $VERSION)"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
