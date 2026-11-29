#!/bin/bash
set -Eeuo pipefail
umask 077

# ==================================================
# GIT NETWORK FIX FOR VAST.AI
# ==================================================

# Ignore read-only system Git configuration.
# Some Vast.ai images rewrite GitHub URLs through ghfast.top,
# which can return HTTP 403. This bypasses those redirects.
export GIT_CONFIG_NOSYSTEM=1

# ==================================================
# CONFIGURATION
# ==================================================

WORK="${WORK:-/root/vast-llama}"
SRC="$WORK/llama.cpp"
BUILD="$SRC/build"
MODEL_DIR="$WORK/models"
LOG_DIR="$WORK/logs"
CONFIG_DIR="$WORK/config"
VENV="$WORK/hf-venv"

MODEL_REPO="${MODEL_REPO:-huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF}"
MODEL_FILENAME="${MODEL_FILENAME:-Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf}"
MODEL="$MODEL_DIR/$MODEL_FILENAME"

BIN="$BUILD/bin/llama-server"
KEYFILE="$CONFIG_DIR/api-key"

SERVICE="llama-server"
SERVICE_SCRIPT="/opt/supervisor-scripts/$SERVICE.sh"
SERVICE_CONFIG="/etc/supervisor/conf.d/$SERVICE.conf"

HOST="${LLAMA_HOST:-0.0.0.0}"
PORT="${LLAMA_PORT:-18002}"
# Conservative default for a single 48-GB GPU with a ~29-GB Q8 model.
# Override CTX_SIZE in the template environment if you have sufficient VRAM.
CTX_SIZE="${CTX_SIZE:-32768}"
GPU_LAYERS="${GPU_LAYERS:-all}"
MIN_TOTAL_VRAM_MIB="${MIN_TOTAL_VRAM_MIB:-46000}"
MIN_FREE_VRAM_MIB="${MIN_FREE_VRAM_MIB:-43008}"
LLAMA_REF="${LLAMA_REF:-}"
MODEL_REVISION="${MODEL_REVISION:-}"
HF_VERSION="${HF_VERSION:-0.36.0}"
PARALLEL="${PARALLEL:-1}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
UBATCH_SIZE="${UBATCH_SIZE:-256}"
CACHE_TYPE_K="${CACHE_TYPE_K:-f16}"
CACHE_TYPE_V="${CACHE_TYPE_V:-f16}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"

# ==================================================
# INITIALIZATION
# ==================================================

(( EUID == 0 )) || { echo "ERROR: root privileges required" >&2; exit 1; }
command -v flock >/dev/null || { echo "ERROR: flock is unavailable" >&2; exit 1; }
mkdir -p "$WORK" "$MODEL_DIR" "$LOG_DIR" "$CONFIG_DIR"

# This template uses the instance's container disk (no separately mounted /workspace volume).
# Ensure sufficient free space for the model, CUDA build, dependencies, and temporary files.
MIN_FREE_DISK_GIB="${MIN_FREE_DISK_GIB:-65}"
FREE_DISK_KIB=$(df -Pk "$WORK" | awk 'NR==2 {print $4}')
MIN_FREE_DISK_KIB=$((MIN_FREE_DISK_GIB * 1024 * 1024))
if (( FREE_DISK_KIB < MIN_FREE_DISK_KIB )); then
    echo "ERROR: Insufficient free instance disk: $(df -h "$WORK" | awk 'NR==2 {print $4}') available; require at least ${MIN_FREE_DISK_GIB} GiB free." >&2
    exit 1
fi

exec 9>"$WORK/.provision.lock"

if ! flock -w 30 9; then
    echo "ERROR: Could not acquire provisioning lock" >&2
    exit 1
fi

# Rotate between runs; the current run can still exceed this size.
if [[ -f "$LOG_DIR/provisioning.log" ]] &&
    (( $(stat -c %s "$LOG_DIR/provisioning.log") >= 20971520 )); then
    mv -f "$LOG_DIR/provisioning.log" "$LOG_DIR/provisioning.log.1"
fi
exec > >(tee -a "$LOG_DIR/provisioning.log" 9>&-) 2>&1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

fail() {
    log "ERROR: $*"
    exit 1
}

trap 'log "ERROR: Provisioning failed at line $LINENO"' ERR

log "Starting llama.cpp provisioning"

# ==================================================
# DEPENDENCIES
# ==================================================

log "Checking system dependencies"

MISSING=()

for package in \
    git \
    cmake \
    build-essential \
    ninja-build \
    python3 \
    python3-venv \
    curl \
    ca-certificates \
    libcurl4-openssl-dev \
    pkg-config \
    util-linux
do
    if ! dpkg -s "$package" 2>/dev/null |
        grep '^Status: install ok installed$' >/dev/null; then
        MISSING+=("$package")
    fi
done

if (( ${#MISSING[@]} > 0 )); then
    export DEBIAN_FRONTEND=noninteractive

    apt-get update
    apt-get install -y --no-install-recommends "${MISSING[@]}"
fi

# ==================================================
# GPU AND CUDA VALIDATION
# ==================================================

log "Validating GPU and CUDA"

command -v nvidia-smi >/dev/null ||
    fail "nvidia-smi not available"

command -v nvcc >/dev/null ||
    fail "CUDA development toolkit not available"

nvidia-smi
nvcc --version

GPU_COUNT=$(nvidia-smi \
    --query-gpu=index \
    --format=csv,noheader | wc -l)

if [[ "$GPU_COUNT" -ne 1 ]]; then
    fail "This template requires exactly one visible GPU"
fi

VRAM_TOTAL=$(nvidia-smi \
    --query-gpu=memory.total \
    --format=csv,noheader,nounits | xargs)

VRAM_FREE=$(nvidia-smi \
    --query-gpu=memory.free \
    --format=csv,noheader,nounits | xargs)

log "Total VRAM: ${VRAM_TOTAL} MiB"
log "Free VRAM: ${VRAM_FREE} MiB"

if (( VRAM_TOTAL < MIN_TOTAL_VRAM_MIB )); then
    fail "A nominal 48 GB or larger GPU is required"
fi

CUDA_ARCH=$(nvidia-smi \
    --query-gpu=compute_cap \
    --format=csv,noheader |
    tr -d '.[:space:]')

[[ "$CUDA_ARCH" =~ ^[0-9]+$ ]] ||
    fail "Could not detect CUDA architecture"

log "Detected CUDA architecture: $CUDA_ARCH"

if ! nvcc --list-gpu-code |
    grep -w "sm_${CUDA_ARCH}" >/dev/null; then
    fail "CUDA compiler does not support SM${CUDA_ARCH}"
fi


# ==================================================
# ENSURE VAST.AI SUPERVISOR IS RUNNING
# ==================================================

log "Checking Vast.ai Supervisor"

ensure_supervisor() {
    local conf="/etc/supervisor/supervisord.conf"
    local pidfile="/var/run/supervisord.pid"
    local socket="/var/run/supervisor.sock"
    local pid=""

    command -v supervisorctl >/dev/null 2>&1 ||
        fail "supervisorctl is not installed"

    command -v supervisord >/dev/null 2>&1 ||
        fail "supervisord is not installed"

    [[ -r "$conf" ]] ||
        fail "Supervisor configuration is missing: $conf"

    mkdir -p /var/log/supervisor /var/run

    # First check whether Supervisor is already responding.
    if supervisorctl pid >/dev/null 2>&1; then
        log "Supervisor is already running and responding"
        return 0
    fi

    # Check whether a Supervisor process exists but is still starting.
    if pgrep -f '[s]upervisord' >/dev/null 2>&1; then
        log "Supervisor process exists; waiting for its control socket"
    else
        # Remove stale PID/socket files only when no daemon is running.
        if [[ -r "$pidfile" ]]; then
            pid=$(cat "$pidfile" 2>/dev/null || true)

            if [[ ! "$pid" =~ ^[1-9][0-9]*$ ]] ||
               ! kill -0 "$pid" 2>/dev/null; then
                log "Removing stale Supervisor PID and socket files"
                rm -f "$pidfile" "$socket"
            fi
        elif [[ -S "$socket" ]]; then
            log "Removing stale Supervisor socket"
            rm -f "$socket"
        fi

        log "Supervisor is not running; starting it"

        supervisord -c "$conf" \
            >> "$LOG_DIR/supervisor-bootstrap.log" 2>&1 &
    fi

    # Wait for the Supervisor control interface.
    for ((i=0; i<60; i++)); do
        if supervisorctl pid >/dev/null 2>&1; then
            log "Supervisor is ready (PID $(supervisorctl pid))"
            return 0
        fi

        sleep 2
    done

    log "Supervisor bootstrap log:"
    tail -n 60 "$LOG_DIR/supervisor-bootstrap.log" 2>/dev/null || true

    fail "Supervisor did not become ready; check its configuration and logs"
}

ensure_supervisor


# ==================================================
# HUGGING FACE ENVIRONMENT
# ==================================================

log "Preparing Hugging Face environment"

PYTHON_ID=$(python3 -c 'import sys,sysconfig; print(sys.version); print(sysconfig.get_platform())')
if [[ ! -x "$VENV/bin/python" ]] ||
    [[ ! -f "$VENV/.python-id" ]] ||
    [[ "$(cat "$VENV/.python-id")" != "$PYTHON_ID" ]] ||
    ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    rm -rf "$VENV"
    python3 -m venv "$VENV"
    printf '%s\n' "$PYTHON_ID" > "$VENV/.python-id"
fi

if ! "$VENV/bin/python" -c 'import sys,huggingface_hub as h; sys.exit(h.__version__ != sys.argv[1])' "$HF_VERSION" 2>/dev/null; then
    "$VENV/bin/python" -m pip install --retries 5 "huggingface_hub==$HF_VERSION"
fi

# Keep Xet cache off the container root disk and limit extra cache usage.
export HF_HOME="$WORK/.hf-cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export MODEL_REPO MODEL_FILENAME MODEL_DIR CONFIG_DIR MODEL_REVISION
# Stop only our own service before replacing its model, if needed.
export SERVICE

# ==================================================
# MODEL DOWNLOAD AND INTEGRITY VERIFICATION
# ==================================================

log "Preparing GGUF model"

"$VENV/bin/python" <<'PYTHON'
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub._local_folder import get_local_download_paths

repo = os.environ["MODEL_REPO"]
filename = os.environ["MODEL_FILENAME"]
directory = Path(os.environ["MODEL_DIR"])
config = Path(os.environ["CONFIG_DIR"])

model = directory / filename
lock = config / "model-lock.json"

def valid(path, size, checksum):
    if not path.is_file():
        return False

    if path.stat().st_size != size:
        return False

    with path.open("rb") as file:
        if file.read(4) != b"GGUF":
            return False

        file.seek(0)
        digest = hashlib.sha256()

        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest() == checksum

metadata = None
requested_revision = os.environ.get("MODEL_REVISION", "")
pending = lock.with_suffix(".pending.json")
for candidate in (pending, lock):
    if not candidate.exists():
        continue
    try:
        previous = json.loads(candidate.read_text())
        if (previous["repo"] == repo and previous["filename"] == filename
                and (not requested_revision or requested_revision == previous["revision"])):
            metadata = previous
            break
    except (ValueError, KeyError, TypeError):
        print("Invalid model lock; resolving metadata again")

if metadata is None:
    api = HfApi()
    info = api.model_info(repo, revision=requested_revision or None, files_metadata=True)

    entry = next(
        (item for item in info.siblings if item.rfilename == filename),
        None
    )

    if entry is None:
        raise RuntimeError("Requested model file does not exist")

    if entry.lfs is None or not entry.lfs.sha256:
        raise RuntimeError("Model checksum unavailable")

    metadata = {
        "repo": repo,
        "filename": filename,
        "revision": info.sha,
        "size": entry.size,
        "sha256": entry.lfs.sha256
    }

size = metadata["size"]
checksum = metadata["sha256"]
revision = metadata["revision"]

print(f"Model revision: {revision}")
print(f"Expected model size: {size / 1024**3:.2f} GiB")

if valid(model, size, checksum):
    print("Existing model passed integrity verification")
else:
    # Do not replace a model while our own service is using it.
    status = subprocess.run(["supervisorctl", "status", os.environ["SERVICE"]],
                            capture_output=True, text=True).stdout.split()
    if len(status) >= 2 and status[1] in {"RUNNING", "STARTING", "BACKOFF"}:
        subprocess.run(["supervisorctl", "stop", os.environ["SERVICE"]], check=True)
    if model.exists():
        print("Removing invalid or superseded model file")
        model.unlink()

    reserve = 3 * 1024**3
    # Pin the revision before downloading so interrupted downloads resume the
    # same object even if the repository's default branch changes.
    pending = lock.with_suffix(".pending.json")
    pending.write_text(json.dumps(metadata, indent=2))
    force = False
    for attempt in range(1, 4):
        # The pinned HF version hashes the metadata filename, not the GGUF name.
        # Credit only allocated bytes from the exact matching incomplete file.
        partial = get_local_download_paths(directory, filename).incomplete_path(checksum)
        allocated = 0
        if partial.is_file() and not force:
            st = partial.stat()
            allocated = min(st.st_size, st.st_blocks * 512, size)
        needed = max(0, size - allocated)
        if shutil.disk_usage(directory).free < needed + reserve:
            raise RuntimeError("Insufficient disk space for remaining model download")
        try:
            hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                            local_dir=str(directory), force_download=force)
            if not valid(model, size, checksum):
                model.unlink(missing_ok=True)
                force = True
                raise RuntimeError("Downloaded model failed verification")
            break
        except Exception as exc:
            if attempt == 3:
                raise
            # Avoid logging arbitrary exception strings that may contain credentials.
            print(f"Download attempt {attempt} failed ({type(exc).__name__}); retrying")
            time.sleep(5 * attempt)

    print("Model download and SHA-256 verification completed")

temporary = lock.with_suffix(".tmp")
temporary.write_text(json.dumps(metadata, indent=2))
temporary.replace(lock)
pending.unlink(missing_ok=True)
PYTHON

[[ -f "$MODEL" ]] ||
    fail "Model file is missing"

# ==================================================
# LLAMA.CPP SOURCE
# ==================================================

log "Preparing llama.cpp source"

COMMIT_LOCK="$CONFIG_DIR/llama-commit"

if [[ ! -d "$SRC/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
fi

if [[ -n "$LLAMA_REF" ]]; then
    git -C "$SRC" fetch origin "$LLAMA_REF"
    LLAMA_COMMIT=$(git -C "$SRC" rev-parse 'FETCH_HEAD^{commit}')
    git -C "$SRC" checkout --detach "$LLAMA_COMMIT"
elif [[ -s "$COMMIT_LOCK" ]]; then
    LLAMA_COMMIT=$(cat "$COMMIT_LOCK")

    if ! git -C "$SRC" cat-file \
        -e "${LLAMA_COMMIT}^{commit}" 2>/dev/null; then

        git -C "$SRC" fetch origin "$LLAMA_COMMIT"
    fi

    git -C "$SRC" checkout --detach "$LLAMA_COMMIT"
else
    LLAMA_COMMIT=$(git -C "$SRC" rev-parse HEAD)
    git -C "$SRC" checkout --detach "$LLAMA_COMMIT"
fi
# Reject modified tracked files rather than fingerprinting the wrong source.
git -C "$SRC" diff --quiet HEAD -- || fail "Tracked llama.cpp source has local modifications"

log "llama.cpp commit: $LLAMA_COMMIT"

# ==================================================
# ADAPTIVE BUILD PARALLELISM
# ==================================================

CPU_COUNT=$(nproc)

AVAILABLE_RAM_KIB=$(awk \
    '/MemAvailable:/ {print $2}' /proc/meminfo)

AVAILABLE_RAM_BYTES=$((AVAILABLE_RAM_KIB * 1024))

if [[ -r /sys/fs/cgroup/memory.max &&
      -r /sys/fs/cgroup/memory.current ]]; then

    CGROUP_MAX=$(cat /sys/fs/cgroup/memory.max)
    CGROUP_CURRENT=$(cat /sys/fs/cgroup/memory.current)

    if [[ "$CGROUP_MAX" =~ ^[0-9]+$ ]]; then
        CGROUP_FREE=$((CGROUP_MAX - CGROUP_CURRENT))

        if (( CGROUP_FREE < AVAILABLE_RAM_BYTES )); then
            AVAILABLE_RAM_BYTES=$CGROUP_FREE
        fi
    fi
fi

RAM_JOBS=$((AVAILABLE_RAM_BYTES / 3221225472))

BUILD_JOBS=$CPU_COUNT

if (( BUILD_JOBS > RAM_JOBS )); then
    BUILD_JOBS=$RAM_JOBS
fi

if (( BUILD_JOBS > 8 )); then
    BUILD_JOBS=8
fi

if (( BUILD_JOBS < 1 )); then
    BUILD_JOBS=1
fi

log "Compilation workers: $BUILD_JOBS"

# ==================================================
# BUILD FINGERPRINT
# ==================================================

BUILD_HASH=$(
    {
        echo "$LLAMA_COMMIT"
        echo "$CUDA_ARCH"
        nvcc --version
        cmake --version
        g++ --version
        uname -m
        cat /etc/os-release
        ldd --version
        grep -m1 '^flags' /proc/cpuinfo || true
        echo "GGML_NATIVE=OFF"
        echo "CUDA=ON"
        echo "BUILD_TYPE=Release"
        echo "GENERATOR=Ninja"
    } | sha256sum | awk '{print $1}'
)

BUILD_LOCK="$CONFIG_DIR/build-hash"

# ==================================================
# BUILD LLAMA.CPP
# ==================================================

if [[ ! -x "$BIN" ||
      ! -f "$BUILD_LOCK" ||
      "$(cat "$BUILD_LOCK")" != "$BUILD_HASH" ]]; then

    log "Compiling llama.cpp for SM${CUDA_ARCH}"

    CURRENT_STATE=$(supervisorctl status "$SERVICE" 2>/dev/null | awk 'NR==1 {print $2}' || true)
    case "$CURRENT_STATE" in
        RUNNING|STARTING|BACKOFF) supervisorctl stop "$SERVICE" ;;
    esac

    rm -rf "$BUILD"
    # 10 GiB is a planning reserve; large CUDA builds can require more.
    FREE_KIB=$(df -Pk "$SRC" | awk 'NR==2 {print $4}')
    (( FREE_KIB >= 10 * 1024 * 1024 )) || fail "Insufficient free build storage (need 10 GiB)"

    cmake -S "$SRC" -B "$BUILD" \
        -G Ninja \
        -DGGML_CUDA=ON \
        -DGGML_NATIVE=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
        -DCMAKE_BUILD_TYPE=Release

    cmake --build "$BUILD" \
        --target llama-server \
        --parallel "$BUILD_JOBS"

    [[ -x "$BIN" ]] ||
        fail "llama-server compilation failed"

    printf '%s\n' "$BUILD_HASH" > "$BUILD_LOCK"
else
    log "Reusing existing compatible build"
fi

"$BIN" --version

# ==================================================
# API AUTHENTICATION
# ==================================================

log "Preparing API authentication"

# Generate/validate a single key without printing it or passing it on argv.
export KEYFILE
python3 <<'KEYPY'
import os, re, secrets
from pathlib import Path
p = Path(os.environ["KEYFILE"])
key = os.environ.get("LLAMA_API_KEY") or (p.read_text().removesuffix("\n") if p.exists() else secrets.token_urlsafe(48))
if not re.fullmatch(r"[A-Za-z0-9._~-]{32,256}", key):
    raise SystemExit("Invalid API key: expected 32-256 URL-safe characters")
if not p.exists() or p.read_text() != key + "\n":
    tmp = p.with_suffix(".tmp")
    tmp.write_text(key + "\n")
    tmp.chmod(0o600)
    tmp.replace(p)
p.chmod(0o600)
KEYPY
unset LLAMA_API_KEY

# ==================================================
# GENERATE SERVER LAUNCH SCRIPT
# ==================================================

log "Generating llama-server startup script"

mkdir -p /opt/supervisor-scripts
mkdir -p /etc/supervisor/conf.d

cat > "$SERVICE_SCRIPT.new" <<EOF
#!/bin/bash
set -euo pipefail

cd "$WORK"
# Marker ties validation evidence to this exact server process.
printf '=== LLAMA_LAUNCH pid=%s ===\\n' "\$$"
# Keep inherited LLAMA_ARG_* settings from overriding the template.
for name in \${!LLAMA_ARG_@}; do
    unset "\$name"
done
unset LLAMA_API_KEY
exec "$BIN" \\
    --model "$MODEL" \\
    --host "$HOST" \\
    --port "$PORT" \\
    --n-gpu-layers "$GPU_LAYERS" \\
    --fit off \\
    --ctx-size "$CTX_SIZE" \\
    --parallel "$PARALLEL" \\
    --flash-attn on \\
    --cache-type-k "$CACHE_TYPE_K" \\
    --cache-type-v "$CACHE_TYPE_V" \\
    --batch-size "$BATCH_SIZE" \\
    --ubatch-size "$UBATCH_SIZE" \\
    --api-key-file "$KEYFILE" \\
    --jinja
EOF

chmod 750 "$SERVICE_SCRIPT.new"

# ==================================================
# SUPERVISOR CONFIGURATION
# ==================================================

log "Registering Supervisor service"

cat > "$SERVICE_CONFIG.new" <<EOF
[program:$SERVICE]
command=$SERVICE_SCRIPT
directory=$WORK
autostart=false
autorestart=true
startsecs=10
startretries=3
stopsignal=TERM
stopwaitsecs=30
stopasgroup=true
killasgroup=true
redirect_stderr=true
stdout_logfile=$LOG_DIR/llama-server.log
stdout_logfile_maxbytes=20MB
stdout_logfile_backups=5
EOF

# autostart=false lets us check free VRAM before launching; on-start
# provisioning explicitly starts the service on each invocation.
RUNTIME_HASH=$(sha256sum "$SERVICE_SCRIPT.new" "$SERVICE_CONFIG.new" "$KEYFILE" \
    "$CONFIG_DIR/model-lock.json" "$BUILD_LOCK" | sha256sum | awk '{print $1}')
RUNTIME_LOCK="$CONFIG_DIR/runtime-hash"
STATUS=$(supervisorctl status "$SERVICE" 2>/dev/null || true)
STATE=$(awk 'NR==1 {print $2}' <<< "$STATUS")
REUSE=0
if [[ "$STATE" == RUNNING || "$STATE" == STARTING ]] &&
    [[ -f "$RUNTIME_LOCK" && "$(cat "$RUNTIME_LOCK")" == "$RUNTIME_HASH" ]] &&
    cmp -s "$SERVICE_SCRIPT.new" "$SERVICE_SCRIPT" &&
    cmp -s "$SERVICE_CONFIG.new" "$SERVICE_CONFIG"; then
    REUSE=1
else
    case "$STATE" in
        RUNNING|STARTING|BACKOFF) supervisorctl stop "$SERVICE" ;;
    esac
fi
mv -f "$SERVICE_SCRIPT.new" "$SERVICE_SCRIPT"
mv -f "$SERVICE_CONFIG.new" "$SERVICE_CONFIG"
supervisorctl reread
# Update only this program. A registration failure must not be ignored.
supervisorctl update "$SERVICE"

if (( REUSE == 0 )); then
    VRAM_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | xargs)
    (( VRAM_FREE >= MIN_FREE_VRAM_MIB )) || fail "Insufficient free VRAM: ${VRAM_FREE} MiB"
    # Never take over an unknown listener. A bind check also detects a stale server.
    python3 - "$HOST" "$PORT" <<'PORTPY'
import socket, sys
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((sys.argv[1], int(sys.argv[2])))
PORTPY
    if ! supervisorctl start "$SERVICE"; then
        tail -n 80 "$LOG_DIR/llama-server.log" || true
        fail "Supervisor start failed"
    fi
else
    log "Existing service configuration unchanged; waiting for readiness without restart"
fi

# ==================================================
# HEALTH CHECK
# ==================================================

log "Waiting for llama-server readiness"

DEADLINE=$((SECONDS + STARTUP_TIMEOUT))
READY=0

while (( SECONDS < DEADLINE )); do

    STATUS=$(supervisorctl status "$SERVICE" 2>/dev/null || true)

    if [[ "$STATUS" == *FATAL* ||
          "$STATUS" == *EXITED* ]]; then

        supervisorctl stop "$SERVICE" >/dev/null 2>&1 || true
        tail -n 80 "$LOG_DIR/llama-server.log" || true
        fail "llama-server failed to start"
    fi

    if curl --noproxy '*' -fs --max-time 5 \
        "http://$HOST:$PORT/health" >/dev/null; then

        READY=1
        break
    fi

    sleep 5
done

if (( READY == 0 )); then
    supervisorctl stop "$SERVICE" || true
    tail -n 80 "$LOG_DIR/llama-server.log" || true
    fail "Server readiness timeout"
fi

# ==================================================
# AUTHENTICATED API VALIDATION
# ==================================================

SERVER_PID=$(supervisorctl pid "$SERVICE")
[[ "$SERVER_PID" =~ ^[1-9][0-9]*$ ]] || fail "Cannot identify running server"
export HOST PORT CTX_SIZE LOG_DIR REUSE SERVER_PID SERVICE
# Validate locally without exposing the API key in curl's process arguments.
if ! python3 <<'CHECKPY'
import json, os, re, subprocess, urllib.request, urllib.error
from pathlib import Path
base = f'http://{os.environ["HOST"]}:{os.environ["PORT"]}'
key = Path(os.environ["KEYFILE"]).read_text().strip()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def request(path, key=None, payload=None):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(payload).encode() if payload is not None else None
    try:
        with opener.open(urllib.request.Request(base + path, data=data, headers=headers), timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None

def require(ok, message):
    if not ok:
        raise SystemExit(message)

status, models = request("/v1/models", key)
require(status == 200 and models.get("data"), "Model listing failed")
model = models["data"][0]["id"]
payload = {"model": model, "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 16, "temperature": 0, "stream": False}
for supplied in (None, "invalid-" + key):
    status, _ = request("/v1/chat/completions", supplied, payload)
    require(status == 401, f"Unauthorized inference returned HTTP {status}, expected 401")
status, props = request("/props", key)
require(status == 200, "Cannot read runtime properties")
ctx = props.get("default_generation_settings", {}).get("n_ctx")
require(ctx == int(os.environ["CTX_SIZE"]), f"Unexpected slot context: {ctx!r}")
# Inspect current process startup only, rather than accepting stale evidence.
log = Path(os.environ["LOG_DIR"]) / "llama-server.log"
text = "".join(p.read_text(errors="replace") for p in [log.with_name(log.name + f".{i}") for i in range(5, 0, -1)] + [log] if p.exists())
marker = f'=== LLAMA_LAUNCH pid={os.environ["SERVER_PID"]} ==='
if marker in text:
    text = text.rsplit(marker, 1)[1]
    matches = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers", text, re.I)
    require(bool(matches), "Full GPU offload evidence missing; inspect startup log")
    a, b = map(int, matches[-1])
    require(a == b and b > 0, f"Incomplete layer offloading: {a}/{b}")
    print(f"GPU layer offloading: {a}/{b}")
    cache = re.findall(r"K\s*\(([^)]+)\).*?V\s*\(([^)]+)\)", text, re.I)
    require(bool(cache) and all(k.lower() == v.lower() == "f16" for k, v in cache),
            "FP16 K/V cache not verified; inspect startup log")
    flash = re.findall(r"flash_attn\s*=\s*(\w+)", text, re.I)
    require(bool(flash) and flash[-1].lower() in {"enabled", "on", "1", "true"},
            "Flash Attention not verified; inspect startup log")
    print("FP16 K/V cache and Flash Attention verified in startup log")
else:
    # Only accept rotated evidence for the exact PID and Linux start time
    # that previously passed validation (not a restarted process).
    stamp = Path(os.environ["LOG_DIR"]) / ".validated-process"
    procstat = Path(f'/proc/{os.environ["SERVER_PID"]}/stat').read_text().rsplit(")", 1)[1].split()
    identity = os.environ["SERVER_PID"] + ":" + procstat[19] + ":" + Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    require(os.environ["REUSE"] == "1" and stamp.exists() and stamp.read_text() == identity,
            "Current process startup evidence unavailable; restart and inspect logs")
    print("Startup evidence rotated; same previously validated process")
status, result = request("/v1/chat/completions", key, payload)
require(status == 200 and result.get("choices"), "Inference smoke test failed")
require(result.get("usage", {}).get("completion_tokens", 0) > 0, "No generated tokens")
require(subprocess.check_output(["supervisorctl", "pid", os.environ["SERVICE"]], text=True).strip() == os.environ["SERVER_PID"], "Server restarted during validation")
procstat = Path(f'/proc/{os.environ["SERVER_PID"]}/stat').read_text().rsplit(")", 1)[1].split()
identity = os.environ["SERVER_PID"] + ":" + procstat[19] + ":" + Path("/proc/sys/kernel/random/boot_id").read_text().strip()
(Path(os.environ["LOG_DIR"]) / ".validated-process").write_text(identity)
print(f"Authenticated inference passed; context={ctx}")
CHECKPY
then
    supervisorctl stop "$SERVICE" || true
    fail "Runtime validation failed; inspect inference log"
fi
printf '%s\n' "$RUNTIME_HASH" > "$RUNTIME_LOCK.tmp"
mv -f "$RUNTIME_LOCK.tmp" "$RUNTIME_LOCK"
printf '%s\n' "$LLAMA_COMMIT" > "$COMMIT_LOCK.tmp"
mv -f "$COMMIT_LOCK.tmp" "$COMMIT_LOCK"

# ==================================================
# FINAL STATUS
# ==================================================

log "=========================================="
log "LLAMA SERVER READY"
log "=========================================="
log "Model: $MODEL_FILENAME"
log "Context size: $CTX_SIZE"
log "CUDA architecture: SM$CUDA_ARCH"
log "Internal API: http://$HOST:$PORT/v1"
log "API key file: $KEYFILE"
log "Server logs: $LOG_DIR/llama-server.log"
log "Provisioning logs: $LOG_DIR/provisioning.log"

supervisorctl status "$SERVICE"

nvidia-smi

log "Provisioning completed successfully"
