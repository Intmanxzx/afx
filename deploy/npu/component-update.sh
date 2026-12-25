#!/usr/bin/env bash
set -euo pipefail
component="${1:?component required}"
mode="${2:-latest}"
date="${3:-}"
pr="${4:-}"
python="${AFX_CLIENT_PYTHON:-/mnt/workspace/env/venv/torch210_daily/bin/python}"
config="${AFXX_CONFIG:-/home/developer/.local/share/autofusex/afxx-config.yaml}"
venv="${AFX_INDUCTOR_VENV:-/mnt/workspace/afxx-workspace/venv}"
script_dir="$(cd "$(dirname "$0")" && pwd)"
cann_install_script="${AFX_CANN_INSTALL_SCRIPT:-$script_dir/afxx-client/install_cann_pkg.sh}"
if [[ ! -f "$cann_install_script" && -f /opt/afxx-client/install_cann_pkg.sh ]]; then
  cann_install_script="/opt/afxx-client/install_cann_pkg.sh"
fi
case "$component" in
  af|cann_toolkit|cann_ops)
    if [[ "$mode" == "pr" ]]; then
      echo "PR updates are not supported for CANN/AF run packages" >&2
      exit 2
    fi
    cann_date="$date"
    if [[ "$mode" == "latest" || -z "$cann_date" ]]; then
      cann_date="$(date +%Y%m%d)"
    fi
    case "$component" in
      af) cann_flag="--only-af" ;;
      cann_toolkit) cann_flag="--only-toolkit" ;;
      cann_ops) cann_flag="--only-ops" ;;
    esac
    exec bash "$cann_install_script" --date "$cann_date" "$cann_flag"
    ;;
  torch_npu) flag="--torch-npu" ;;
  triton) flag="--triton-ascend" ;;
  *) echo "unsupported component: $component" >&2; exit 2 ;;
esac
if [[ "$mode" == "pr" ]]; then
  echo "PR updates require a custom component-update.sh implementation" >&2
  exit 2
fi
if [[ "$mode" == "date" && -z "$date" ]]; then
  echo "date is required" >&2
  exit 2
fi
if [[ -d "$venv" ]] && find "$venv" -xdev ! -user developer -print -quit 2>/dev/null | grep -q .; then
  sudo -n find "$venv" -xdev ! -user developer -exec chown developer:developer {} + >/dev/null 2>&1 || true
fi
value="latest"
[[ "$mode" == "date" ]] && value="$date"
exec "$python" -m afxx.environment.python update --config "$config" "$flag" "$value"
