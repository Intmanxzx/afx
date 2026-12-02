#!/bin/sh
# Consistent database/configuration backup, scp upload, and unconditional cleanup.
set -eu
umask 077
MODE=${1:-full}
case "$MODE" in full|core) ;; *) echo "usage: $0 full|core" >&2; exit 2 ;; esac
ENV_FILE=${AFX_BACKUP_ENV:-/etc/afx-platform/backup.env}
[ ! -r "$ENV_FILE" ] || . "$ENV_FILE"
: "${AFX_DATA:?AFX_DATA is required}"
: "${BACKUP_REMOTE_HOST:?BACKUP_REMOTE_HOST is required}"
: "${BACKUP_REMOTE_DIR:?BACKUP_REMOTE_DIR is required}"
AFX_BIN=${AFX_BIN:-afx}
STAGING=${BACKUP_STAGING:-/var/tmp/afx-platform-backup}
KEEP_CORE_DAYS=${BACKUP_KEEP_CORE_DAYS:-7}
KEEP_FULL_DAYS=${BACKUP_KEEP_FULL_DAYS:-2}
COMPRESSION_LEVEL=${BACKUP_COMPRESSION_LEVEL:-1}
SSH_OPTS=${BACKUP_SSH_OPTS:-"-o BatchMode=yes -o ConnectTimeout=20"}
case "$BACKUP_REMOTE_DIR" in /*) ;; *) echo 'remote directory must be absolute' >&2; exit 2 ;; esac
case "$BACKUP_REMOTE_DIR" in *[!a-zA-Z0-9_./-]*) echo 'unsupported remote directory' >&2; exit 2 ;; esac
case "$KEEP_CORE_DAYS:$KEEP_FULL_DAYS" in *[!0-9:]*|:*|*:) echo 'invalid retention' >&2; exit 2 ;; esac
mkdir -p "$STAGING"
exec 9>"$STAGING/.lock"
flock -n 9 || { echo 'backup already running' >&2; exit 1; }
WORK=$(mktemp -d "$STAGING/run.XXXXXXXX")
REMOTE_PART=
cleanup() {
  status=$?
  trap - EXIT HUP INT TERM
  if [ -n "$REMOTE_PART" ]; then
    # shellcheck disable=SC2086
    ssh $SSH_OPTS "$BACKUP_REMOTE_HOST" "rm -f '$REMOTE_PART'" || true
  fi
  rm -rf -- "$WORK"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export SQLITE_TMPDIR="$WORK"
set --
[ "$MODE" != core ] || set -- "$@" --core-only
OLD_IFS=$IFS
IFS=:
for config in ${BACKUP_CONFIG_FILES:-}; do
  set -- "$@" --config "$config"
done
IFS=$OLD_IFS
OUT=$("$AFX_BIN" server --data "$AFX_DATA" backup --out "$WORK" --tmp "$WORK" \
  --compression-level "$COMPRESSION_LEVEL" "$@")
ARCHIVE=$(printf '%s' "$OUT" | sed -n 's/.*"archive": *"\([^"]*\)".*/\1/p')
[ -n "$ARCHIVE" ] && [ -f "$ARCHIVE" ] || { echo "backup failed: $OUT" >&2; exit 1; }
NAME=$(basename "$ARCHIVE")
REMOTE_PART="$BACKUP_REMOTE_DIR/.$NAME.part"
# No post-backup extraction or database integrity scan.
# shellcheck disable=SC2086
ssh $SSH_OPTS "$BACKUP_REMOTE_HOST" "umask 077; mkdir -p '$BACKUP_REMOTE_DIR'"
# shellcheck disable=SC2086
scp $SSH_OPTS "$ARCHIVE" "$BACKUP_REMOTE_HOST:$REMOTE_PART"
# shellcheck disable=SC2086
ssh $SSH_OPTS "$BACKUP_REMOTE_HOST" \
  "mv '$REMOTE_PART' '$BACKUP_REMOTE_DIR/$NAME' &&
   find '$BACKUP_REMOTE_DIR' -maxdepth 1 -type f \( \
     -name 'afx-platform-*-core.tar' -o -name 'afx-platform-*-core+0800.tar' \) -mtime +$KEEP_CORE_DAYS -delete &&
   find '$BACKUP_REMOTE_DIR' -maxdepth 1 -type f \
     \( -name 'afx-platform-*Z.tar' -o -name 'afx-platform-*+0800.tar' \) \
     ! -name 'afx-platform-*-core.tar' ! -name 'afx-platform-*-core+0800.tar' \
     -mtime +$KEEP_FULL_DAYS -delete"
REMOTE_PART=
echo "pushed $NAME to $BACKUP_REMOTE_HOST:$BACKUP_REMOTE_DIR"
