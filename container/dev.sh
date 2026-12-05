#!/usr/bin/env bash
set -euo pipefail

CONTAINER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$CONTAINER_DIR/.." && pwd)"

IMAGE="${IMAGE:-localhost/basalt-ada-dev:cuda13}"
DEV_NAME="${DEV_NAME:-basalt-ada-dev}"
GUEST_NAME="${GUEST_NAME:-basalt-ada-guest}"
CUDA_TAG="${CUDA_TAG:-13.4.3}"
MODELS_DIR="${MODELS_DIR:-/mnt/storage/doot/models}"
GPU_DEVICE="${GPU_DEVICE:-nvidia.com/gpu=all}"

# Personal dev container API port (auto 8080 -> 18080)
HOST_BIND="${HOST_BIND:-127.0.0.1}"
HOST_PORT="${HOST_PORT:-auto}"
FALLBACK_PORT="${FALLBACK_PORT:-18080}"

# Isolated guest GPU container SSH port (ALWAYS 127.0.0.1 on host; auto 2222 -> 12222)
SSH_PORT="${SSH_PORT:-auto}"
SSH_FALLBACK_PORT="${SSH_FALLBACK_PORT:-12222}"
SSH_PERMIT_OPEN="${SSH_PERMIT_OPEN:-127.0.0.1:8080 localhost:8080 [::1]:8080}"

# Guest resource guardrails & network isolation (blocks container -> host loopback)
GUEST_MEMORY="${GUEST_MEMORY:-48g}"
GUEST_PIDS="${GUEST_PIDS:-512}"
NETWORK_MODE="${NETWORK_MODE:-pasta:--no-map-gw}"
SHM_SIZE="${SHM_SIZE:-4g}"

SSH_DIR="$CONTAINER_DIR/ssh"
HOST_KEY_DIR="$SSH_DIR/host_keys"
AUTH_KEYS="$SSH_DIR/authorized_keys"
GUEST_WORKSPACE="$CONTAINER_DIR/guest-workspace"

usage() {
  cat <<'EOF'
Usage: ./container/dev.sh <command> [args...]

Rootless Podman + NVIDIA GPU manager with TWO strictly isolated containers:

  1) Personal Dev Container (basalt-ada-dev) — NO sshd exposed:
     Mounts : ./ (project) :rw  +  /mnt/storage/doot/models :ro
     Port   : 127.0.0.1:8080 -> container:8080 (auto fallback 18080)

  2) Isolated Guest GPU Container (basalt-ada-guest) — for remote friends via SSH:
     Mounts : ./container/guest-workspace -> /workspace :rw
              /mnt/storage/doot/models    -> /mnt/storage/doot/models :ro
              ./container/ssh             -> /etc/basalt-ssh :ro (tamper-proof)
     Limits : --memory=48g --pids-limit=512 --network=pasta:--no-map-gw
     Port   : 127.0.0.1:2222 -> container:2222 (auto fallback 12222, localhost-only)

General & Personal Dev Commands:
  check                                    Verify Podman rootless, CDI, mounts, ports
  build                                    Build the shared CUDA 13 image
  up                                       Start personal dev container (basalt-ada-dev)
  shell                                    Attach interactive bash to personal dev container
  exec <cmd...>                            Run a command in personal dev container
  status                                   Show status & ports for both dev & guest containers
  stop                                     Stop personal dev container
  rm                                       Remove personal dev container (keeps build-ada/runtime)

Isolated Guest GPU & SSH Commands:
  guest-up                                 Start isolated guest GPU container + sshd
  guest-logs                               Follow guest sshd login/disconnect logs
  guest-shell                              Inspect guest container locally as host owner
  guest-stop                               Stop guest container (immediately releases GPU)
  guest-rm                                 Remove guest container (keeps guest-workspace & ssh)
  ssh-add-key <file|pubkey>                Add friend's SSH public key (live, no restart)
  ssh-keys                                 List authorized SSH keys & fingerprints
  ssh-revoke <pattern>                     Revoke matching SSH public key(s) (live)
  tunnel <user@B> [rport] [--public] [--run]
                                           Show (or run with --run) hardened SSH reverse tunnel
                                           Default: bind B's 127.0.0.1 (for jump-host mode)
                                           --public: bind B's 0.0.0.0 (needs GatewayPorts clientspecified)

Environment overrides:
  CUDA_TAG=13.4.3                          Base nvidia/cuda tag for `build`
  HOST_PORT=8080|18080|auto                Dev API host port
  SSH_PORT=2222|12222|auto                 Guest SSH host port (always bound to 127.0.0.1)
  SSH_PERMIT_OPEN="..."                    Allowed guest SSH local forwards (or "none")
  GUEST_MEMORY=48g / GUEST_PIDS=512        Guest container resource limits
  NETWORK_MODE=pasta:--no-map-gw           Container network mode

Examples:
  ./container/dev.sh check
  ./container/dev.sh build
  ./container/dev.sh shell                                  # Your own dev shell
  ./container/dev.sh ssh-add-key ~/friend_id_ed25519.pub    # Authorize friend
  ./container/dev.sh guest-up                               # Start isolated guest GPU
  ./container/dev.sh tunnel user@server-b 22220 --run       # Recommended jump-host tunnel
  ./container/dev.sh tunnel user@server-b 22220 --public --run  # Direct B:22220 tunnel
EOF
}

port_is_usable() {
  local bind_addr="$1"
  local port="$2"
  python3 - "$bind_addr" "$port" <<'PYEOF'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind((host, port))
except OSError:
    sys.exit(1)
finally:
    s.close()
PYEOF
}

choose_port() {
  local label="$1"
  local bind_addr="$2"
  local requested="$3"
  local primary="$4"
  local fallback="$5"

  if [[ "$requested" != "auto" ]]; then
    if ! port_is_usable "$bind_addr" "$requested"; then
      echo "[dev] ERROR: Requested ${label} port ${bind_addr}:${requested} cannot be bound." >&2
      exit 1
    fi
    echo "$requested"
    return
  fi

  if port_is_usable "$bind_addr" "$primary"; then
    echo "$primary"
    return
  fi

  echo "[dev] ${label} port ${bind_addr}:${primary} unavailable; falling back to ${fallback}." >&2
  if port_is_usable "$bind_addr" "$fallback"; then
    echo "$fallback"
    return
  fi

  echo "[dev] ERROR: Both ${primary} and ${fallback} are unavailable on ${bind_addr} for ${label}." >&2
  exit 1
}

has_nvidia_cdi() {
  if command -v nvidia-ctk >/dev/null 2>&1; then
    nvidia-ctk cdi list 2>/dev/null | grep -q 'nvidia\.com/gpu'
    return $?
  fi
  [[ -f /etc/cdi/nvidia.yaml || -f /var/run/cdi/nvidia.yaml ]]
}

ensure_dev_dirs() {
  mkdir -p \
    "$CONTAINER_DIR/build-ada" \
    "$CONTAINER_DIR/ccache" \
    "$CONTAINER_DIR/runtime/conv_cache" \
    "$CONTAINER_DIR/runtime/profiles" \
    "$CONTAINER_DIR/runtime/totals" \
    "$CONTAINER_DIR/runtime/home"
}

ensure_ssh_files() {
  mkdir -p "$HOST_KEY_DIR" "$GUEST_WORKSPACE"
  chmod 0700 "$SSH_DIR" "$HOST_KEY_DIR"
  if [[ ! -f "$AUTH_KEYS" ]]; then
    : > "$AUTH_KEYS"
  fi
  chmod 0600 "$AUTH_KEYS"

  # Pre-generate persistent host keys on Host A so /etc/basalt-ssh can be mounted strictly :ro
  if [[ ! -f "$HOST_KEY_DIR/ssh_host_ed25519_key" ]]; then
    echo "[dev] Generating persistent guest SSH ED25519 host key on host..." >&2
    ssh-keygen -q -t ed25519 -N "" -f "$HOST_KEY_DIR/ssh_host_ed25519_key"
  fi
  if [[ ! -f "$HOST_KEY_DIR/ssh_host_rsa_key" ]]; then
    echo "[dev] Generating persistent guest SSH RSA-4096 host key on host..." >&2
    ssh-keygen -q -t rsa -b 4096 -N "" -f "$HOST_KEY_DIR/ssh_host_rsa_key"
  fi
  chmod 0600 "$HOST_KEY_DIR"/ssh_host_*_key
  chmod 0644 "$HOST_KEY_DIR"/ssh_host_*_key.pub
}

check_common_prereqs() {
  if ! podman image exists "$IMAGE"; then
    echo "[dev] Image '$IMAGE' not found. Build it first:" >&2
    echo "      ./container/dev.sh build" >&2
    exit 1
  fi
  if ! has_nvidia_cdi; then
    echo "[dev] NVIDIA CDI spec not found. Run once on host:" >&2
    echo "      sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml" >&2
    exit 1
  fi
  if [[ ! -d "$MODELS_DIR" ]]; then
    echo "[dev] Models directory not found: $MODELS_DIR" >&2
    exit 1
  fi
}

active_host_port() {
  local cname="$1"
  local container_port="$2"
  local mapped
  mapped="$(podman port "$cname" "${container_port}/tcp" 2>/dev/null | head -n 1 || true)"
  if [[ -n "$mapped" ]]; then
    echo "${mapped##*:}"
  fi
}

cmd_check() {
  local ok=1
  echo "=== Host Prerequisites Check ==="

  if command -v podman >/dev/null 2>&1; then
    echo "[OK]   podman: $(podman --version)"
  else
    echo "[FAIL] podman not found in PATH"
    ok=0
  fi

  if [[ "$(id -u)" -eq 0 ]]; then
    echo "[WARN] Running as root; intended usage is rootless non-root user."
  else
    echo "[OK]   Rootless user: $(id -un) (uid=$(id -u))"
  fi

  if has_nvidia_cdi; then
    echo "[OK]   NVIDIA CDI spec detected:"
    nvidia-ctk cdi list 2>/dev/null | sed 's/^/       /' || true
  else
    echo "[FAIL] NVIDIA CDI spec missing! Generate it once with:"
    echo "       sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
    ok=0
  fi

  if [[ -d "$MODELS_DIR" ]]; then
    echo "[OK]   Models directory exists: $MODELS_DIR"
  else
    echo "[FAIL] Models directory not found: $MODELS_DIR"
    ok=0
  fi

  local unpriv_start
  unpriv_start="$(cat /proc/sys/net/ipv4/ip_unprivileged_port_start 2>/dev/null || echo unknown)"
  echo "[INFO] ip_unprivileged_port_start = $unpriv_start"

  if port_is_usable "$HOST_BIND" 8080; then
    echo "[OK]   Dev API host port ${HOST_BIND}:8080 is available"
  elif port_is_usable "$HOST_BIND" "$FALLBACK_PORT"; then
    echo "[WARN] Dev API port ${HOST_BIND}:8080 is busy; fallback ${HOST_BIND}:${FALLBACK_PORT} is available"
  else
    echo "[FAIL] Neither 8080 nor ${FALLBACK_PORT} is bindable on ${HOST_BIND}"
    ok=0
  fi

  if port_is_usable "127.0.0.1" 2222; then
    echo "[OK]   Guest SSH host port 127.0.0.1:2222 is available"
  elif port_is_usable "127.0.0.1" "$SSH_FALLBACK_PORT"; then
    echo "[WARN] Guest SSH port 127.0.0.1:2222 is busy; fallback 127.0.0.1:${SSH_FALLBACK_PORT} is available"
  else
    echo "[FAIL] Neither 2222 nor ${SSH_FALLBACK_PORT} is bindable on 127.0.0.1"
    ok=0
  fi

  if [[ -f "$AUTH_KEYS" ]] && grep -Eq '^[[:space:]]*(ssh-|ecdsa-sha2-|sk-)' "$AUTH_KEYS"; then
    local nkeys
    nkeys="$(grep -Ec '^[[:space:]]*(ssh-|ecdsa-sha2-|sk-)' "$AUTH_KEYS")"
    echo "[OK]   Guest authorized SSH keys: ${nkeys} key(s) in $AUTH_KEYS"
  else
    echo "[INFO] No guest SSH keys yet. Add one with: ./container/dev.sh ssh-add-key <pubkey>"
  fi

  if podman image exists "$IMAGE" 2>/dev/null; then
    echo "[OK]   Image built: $IMAGE"
  else
    echo "[INFO] Image not built yet. Run: ./container/dev.sh build"
  fi

  return $((1 - ok))
}

cmd_build() {
  echo "[dev] Building image $IMAGE (CUDA_TAG=$CUDA_TAG) ..."
  podman build \
    -f "$CONTAINER_DIR/Containerfile" \
    --ignorefile "$CONTAINER_DIR/.containerignore" \
    --build-arg "CUDA_TAG=$CUDA_TAG" \
    -t "$IMAGE" \
    "$WORKSPACE"
  echo "[dev] Build complete: $IMAGE"
}

cmd_up() {
  check_common_prereqs
  ensure_dev_dirs

  if podman container exists "$DEV_NAME"; then
    local running
    running="$(podman inspect -f '{{.State.Running}}' "$DEV_NAME")"
    if [[ "$running" == "true" ]]; then
      echo "[dev] Personal dev container '$DEV_NAME' is already running:"
      podman port "$DEV_NAME" 2>/dev/null | sed 's/^/      /' || true
      return 0
    fi
    echo "[dev] Starting existing dev container '$DEV_NAME' ..."
    podman start "$DEV_NAME" >/dev/null
    podman port "$DEV_NAME" 2>/dev/null | sed 's/^/      /' || true
    return 0
  fi

  local api_port
  api_port="$(choose_port "Dev API" "$HOST_BIND" "$HOST_PORT" 8080 "$FALLBACK_PORT")"

  echo "[dev] Creating personal dev container '$DEV_NAME' (no sshd exposed)..."
  echo "[dev]   Mount (rw): $WORKSPACE -> $WORKSPACE"
  echo "[dev]   Mount (ro): $MODELS_DIR -> $MODELS_DIR"
  echo "[dev]   Network   : $NETWORK_MODE"
  echo "[dev]   API port  : ${HOST_BIND}:${api_port} -> container:8080"
  echo "[dev]   GPU CDI   : $GPU_DEVICE"

  podman run -d \
    --name "$DEV_NAME" \
    --hostname basalt-dev \
    --init \
    --network "$NETWORK_MODE" \
    --device "$GPU_DEVICE" \
    --security-opt=label=disable \
    --shm-size="$SHM_SIZE" \
    --ulimit memlock=-1:-1 \
    -p "${HOST_BIND}:${api_port}:8080" \
    -v "${WORKSPACE}:${WORKSPACE}:rw" \
    -v "${MODELS_DIR}:${MODELS_DIR}:ro" \
    -w "${WORKSPACE}" \
    "$IMAGE" \
    sleep infinity >/dev/null

  echo "[dev] Personal dev container '$DEV_NAME' is up."
  echo "[dev] Enter shell with: ./container/dev.sh shell"
}

cmd_shell() {
  cmd_up
  exec podman exec -it -w "$WORKSPACE" "$DEV_NAME" bash -l
}

cmd_exec() {
  if [[ $# -eq 0 ]]; then
    echo "[dev] Usage: ./container/dev.sh exec <command...>" >&2
    exit 2
  fi
  cmd_up
  local tty_flags=(-i)
  if [[ -t 0 && -t 1 ]]; then
    tty_flags+=(-t)
  fi
  exec podman exec "${tty_flags[@]}" -w "$WORKSPACE" "$DEV_NAME" "$@"
}

cmd_guest_up() {
  check_common_prereqs
  ensure_ssh_files

  if podman container exists "$GUEST_NAME"; then
    local running
    running="$(podman inspect -f '{{.State.Running}}' "$GUEST_NAME")"
    if [[ "$running" == "true" ]]; then
      echo "[dev] Isolated guest container '$GUEST_NAME' is already running:"
      podman port "$GUEST_NAME" 2>/dev/null | sed 's/^/      /' || true
      return 0
    fi
    echo "[dev] Starting existing guest container '$GUEST_NAME' ..."
    podman start "$GUEST_NAME" >/dev/null
    podman port "$GUEST_NAME" 2>/dev/null | sed 's/^/      /' || true
    return 0
  fi

  local ssh_port
  ssh_port="$(choose_port "Guest SSH" "127.0.0.1" "$SSH_PORT" 2222 "$SSH_FALLBACK_PORT")"

  echo "[dev] Creating ISOLATED guest GPU container '$GUEST_NAME'..."
  echo "[dev]   Mount (rw): $GUEST_WORKSPACE -> /workspace (isolated sandbox)"
  echo "[dev]   Mount (ro): $MODELS_DIR -> $MODELS_DIR"
  echo "[dev]   Mount (ro): $SSH_DIR -> /etc/basalt-ssh (tamper-proof keys)"
  echo "[dev]   Limits    : memory=$GUEST_MEMORY pids=$GUEST_PIDS network=$NETWORK_MODE"
  echo "[dev]   SSH port  : 127.0.0.1:${ssh_port} -> container:2222 (localhost-only, key-only)"
  echo "[dev]   GPU CDI   : $GPU_DEVICE"

  podman run -d \
    --name "$GUEST_NAME" \
    --hostname basalt-guest \
    --init \
    --network "$NETWORK_MODE" \
    --memory "$GUEST_MEMORY" \
    --pids-limit "$GUEST_PIDS" \
    --device "$GPU_DEVICE" \
    --security-opt=label=disable \
    --shm-size="$SHM_SIZE" \
    --ulimit memlock=-1:-1 \
    -p "127.0.0.1:${ssh_port}:2222" \
    -v "${GUEST_WORKSPACE}:/workspace:rw" \
    -v "${MODELS_DIR}:${MODELS_DIR}:ro" \
    -v "${SSH_DIR}:/etc/basalt-ssh:ro" \
    -v "${CONTAINER_DIR}/scripts/basalt-sshd:/usr/local/bin/basalt-sshd:ro" \
    -e "WORKSPACE=/workspace" \
    -e "HOME=/root" \
    -e "MODELS_DIR=${MODELS_DIR}" \
    -e "SSH_DIR=/etc/basalt-ssh" \
    -e "SSH_INTERNAL_PORT=2222" \
    -e "SSH_PERMIT_OPEN=${SSH_PERMIT_OPEN}" \
    -w "/workspace" \
    "$IMAGE" \
    /usr/local/bin/basalt-sshd >/dev/null

  echo "[dev] Guest container '$GUEST_NAME' is up."
  echo "[dev] Local SSH test  : ssh -p ${ssh_port} root@127.0.0.1 nvidia-smi"
  echo "[dev] Watch SSH logs  : ./container/dev.sh guest-logs"
}

cmd_guest_shell() {
  cmd_guest_up
  exec podman exec -it -w "/workspace" "$GUEST_NAME" bash -l
}

cmd_guest_logs() {
  if ! podman container exists "$GUEST_NAME"; then
    echo "[dev] Guest container '$GUEST_NAME' does not exist." >&2
    exit 1
  fi
  exec podman logs -f "$GUEST_NAME"
}

cmd_status() {
  local found=0
  for cname in "$DEV_NAME" "$GUEST_NAME"; do
    if podman container exists "$cname"; then
      found=1
    fi
  done
  if [[ "$found" -eq 1 ]]; then
    podman ps -a \
      --filter "name=^${DEV_NAME}$" \
      --filter "name=^${GUEST_NAME}$" \
      --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}\t{{.Image}}"
  else
    echo "[dev] Neither '$DEV_NAME' nor '$GUEST_NAME' exists."
  fi
}

cmd_stop_one() {
  local cname="$1"
  if podman container exists "$cname"; then
    podman stop "$cname" >/dev/null
    echo "[dev] Stopped '$cname'."
  else
    echo "[dev] Container '$cname' does not exist."
  fi
}

cmd_rm_one() {
  local cname="$1"
  if podman container exists "$cname"; then
    podman rm -f "$cname" >/dev/null
    echo "[dev] Removed '$cname' (persistent directories preserved)."
  else
    echo "[dev] Container '$cname' does not exist."
  fi
}

cmd_ssh_add_key() {
  if [[ $# -lt 1 ]]; then
    echo "[dev] Usage: ./container/dev.sh ssh-add-key <pubkey-file | \"ssh-ed25519 AAAA... comment\">" >&2
    exit 2
  fi
  ensure_ssh_files

  local key_line
  if [[ -f "$1" ]]; then
    key_line="$(grep -E '^[[:space:]]*(ssh-|ecdsa-sha2-|sk-)' "$1" | head -n 1 || true)"
  else
    key_line="$*"
  fi

  if [[ -z "$key_line" ]]; then
    echo "[dev] ERROR: No valid SSH public key found in input." >&2
    exit 1
  fi

  if command -v ssh-keygen >/dev/null 2>&1; then
    local tmpf
    tmpf="$(mktemp)"
    printf '%s\n' "$key_line" > "$tmpf"
    if ! ssh-keygen -lf "$tmpf" >/dev/null 2>&1; then
      rm -f "$tmpf"
      echo "[dev] ERROR: Invalid SSH public key format." >&2
      exit 1
    fi
    local fp
    fp="$(ssh-keygen -lf "$tmpf")"
    rm -f "$tmpf"
    echo "[dev] Validated key: $fp"
  fi

  if grep -qxF "$key_line" "$AUTH_KEYS"; then
    echo "[dev] Key already present in $AUTH_KEYS"
    return 0
  fi

  printf '%s\n' "$key_line" >> "$AUTH_KEYS"
  chmod 0600 "$AUTH_KEYS"
  echo "[dev] Added key to $AUTH_KEYS (takes effect immediately; no restart needed)."
}

cmd_ssh_keys() {
  ensure_ssh_files
  if ! grep -Eq '^[[:space:]]*(ssh-|ecdsa-sha2-|sk-)' "$AUTH_KEYS"; then
    echo "[dev] No authorized SSH keys in $AUTH_KEYS"
    return 0
  fi
  echo "=== Authorized Guest SSH Keys ($AUTH_KEYS) ==="
  if command -v ssh-keygen >/dev/null 2>&1; then
    ssh-keygen -lf "$AUTH_KEYS"
  else
    nl -ba "$AUTH_KEYS"
  fi
}

cmd_ssh_revoke() {
  if [[ $# -lt 1 ]]; then
    echo "[dev] Usage: ./container/dev.sh ssh-revoke <comment-or-key-substring>" >&2
    exit 2
  fi
  ensure_ssh_files
  local pat="$1"
  if ! grep -qF "$pat" "$AUTH_KEYS"; then
    echo "[dev] No key matching '$pat' found in $AUTH_KEYS" >&2
    exit 1
  fi
  local tmpf
  tmpf="$(mktemp)"
  grep -vF "$pat" "$AUTH_KEYS" > "$tmpf" || true
  mv "$tmpf" "$AUTH_KEYS"
  chmod 0600 "$AUTH_KEYS"
  echo "[dev] Revoked key(s) matching '$pat' from $AUTH_KEYS (takes effect immediately)."
}

cmd_tunnel() {
  if [[ $# -lt 1 ]]; then
    echo "[dev] Usage: ./container/dev.sh tunnel <user@relay-B> [remote-port=22220] [--public] [--run]" >&2
    exit 2
  fi
  local relay="$1"
  shift
  local remote_port="22220"
  local public_bind=0
  local run_now=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --public) public_bind=1; shift ;;
      --run) run_now=1; shift ;;
      *) remote_port="$1"; shift ;;
    esac
  done

  local local_ssh_port=""
  if podman container exists "$GUEST_NAME" 2>/dev/null; then
    local_ssh_port="$(active_host_port "$GUEST_NAME" 2222)"
  fi
  local_ssh_port="${local_ssh_port:-2222}"

  local remote_spec="${remote_port}:127.0.0.1:${local_ssh_port}"
  if [[ "$public_bind" -eq 1 ]]; then
    remote_spec="0.0.0.0:${remote_port}:127.0.0.1:${local_ssh_port}"
  fi

  local ssh_cmd=(
    ssh -N
    -o ClearAllForwardings=yes
    -o ForwardAgent=no
    -o ExitOnForwardFailure=yes
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=3
    -R "$remote_spec"
    "$relay"
  )

  echo "=== Hardened SSH Reverse Tunnel (Host A 127.0.0.1:${local_ssh_port} -> Server B:${remote_port}) ==="
  echo "Run on Host A:"
  printf '  '
  printf '%q ' "${ssh_cmd[@]}"
  echo
  echo
  if [[ "$public_bind" -eq 1 ]]; then
    echo "Mode: --public (requires 'GatewayPorts clientspecified' + firewall port ${remote_port} on Server B)"
    echo "Friend C connects directly via:"
    echo "  ssh -p ${remote_port} root@${relay#*@}"
    echo "  # With container API (:8080) forwarded to C's localhost:8080:"
    echo "  ssh -p ${remote_port} -L 8080:127.0.0.1:8080 root@${relay#*@}"
  else
    echo "Mode: Jump-Host (recommended; Server B keeps 'GatewayPorts no', port ${remote_port} NOT exposed to internet)"
    echo "Friend C connects via restricted jump user 'gpu-jump' on Server B:"
    echo "  ssh -J gpu-jump@${relay#*@} -p ${remote_port} root@127.0.0.1"
    echo "  # With container API (:8080) forwarded to C's localhost:8080:"
    echo "  ssh -J gpu-jump@${relay#*@} -p ${remote_port} -L 8080:127.0.0.1:8080 root@127.0.0.1"
  fi

  if [[ "$run_now" -eq 1 ]]; then
    echo
    echo "[dev] Starting reverse tunnel (Ctrl+C to close immediately)..."
    exec "${ssh_cmd[@]}"
  fi
}

CMD="${1:-help}"
shift || true

case "$CMD" in
  check)        cmd_check "$@" ;;
  build)        cmd_build "$@" ;;
  up)           cmd_up "$@" ;;
  shell)        cmd_shell "$@" ;;
  exec)         cmd_exec "$@" ;;
  stop)         cmd_stop_one "$DEV_NAME" ;;
  rm)           cmd_rm_one "$DEV_NAME" ;;
  guest-up)     cmd_guest_up "$@" ;;
  guest-shell)  cmd_guest_shell "$@" ;;
  guest-logs)   cmd_guest_logs "$@" ;;
  guest-stop)   cmd_stop_one "$GUEST_NAME" ;;
  guest-rm)     cmd_rm_one "$GUEST_NAME" ;;
  status)       cmd_status "$@" ;;
  ssh-add-key)  cmd_ssh_add_key "$@" ;;
  ssh-keys)     cmd_ssh_keys "$@" ;;
  ssh-revoke)   cmd_ssh_revoke "$@" ;;
  tunnel)       cmd_tunnel "$@" ;;
  -h|--help|help) usage ;;
  *)
    echo "[dev] Unknown command: $CMD" >&2
    echo >&2
    usage >&2
    exit 2
    ;;
esac
