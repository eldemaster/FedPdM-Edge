#!/bin/bash
set -euo pipefail

# PR #20 requires an explicit transport mode for both server and clients.
INSECURE="${INSECURE:-0}"
FL_CA_CERT="${FL_CA_CERT:-}"
FL_SERVER_CERT="${FL_SERVER_CERT:-}"
FL_SERVER_KEY="${FL_SERVER_KEY:-}"
RPI_CA_CERT="${RPI_CA_CERT:-}"
RPI_CLIENT_CERT="${RPI_CLIENT_CERT:-}"
RPI_CLIENT_KEY="${RPI_CLIENT_KEY:-}"

if [[ "${INSECURE}" == 1 ]]; then
    if [[ -n "${FL_CA_CERT}${FL_SERVER_CERT}${FL_SERVER_KEY}${RPI_CA_CERT}${RPI_CLIENT_CERT}${RPI_CLIENT_KEY}" ]]; then
        echo "ERROR: INSECURE=1 conflicts with TLS/mTLS certificate paths." >&2
        exit 2
    fi
    echo "WARNING: INSECURE=1 enables plaintext transport for server and clients." >&2
    SERVER_TRANSPORT=(--insecure)
    CLIENT_TRANSPORT=(--insecure)
elif [[ -n "${FL_CA_CERT}" && -n "${FL_SERVER_CERT}" && -n "${FL_SERVER_KEY}" && \
        -n "${RPI_CA_CERT}" && -n "${RPI_CLIENT_CERT}" && -n "${RPI_CLIENT_KEY}" ]]; then
    SERVER_TRANSPORT=(--ca-cert "${FL_CA_CERT}" --cert "${FL_SERVER_CERT}" --key "${FL_SERVER_KEY}")
    CLIENT_TRANSPORT=(--ca-cert "${RPI_CA_CERT}" --cert "${RPI_CLIENT_CERT}" --key "${RPI_CLIENT_KEY}")
else
    cat >&2 <<'ERROR'
ERROR: Choose one Federated Learning transport mode:
  mTLS: set FL_CA_CERT, FL_SERVER_CERT, FL_SERVER_KEY, RPI_CA_CERT,
        RPI_CLIENT_CERT, and RPI_CLIENT_KEY to paths on their respective hosts; or
  plaintext development mode: set INSECURE=1.
ERROR
    exit 2
fi

# Verify that this host owns the server IP the clients will dial.
LOCAL_IPV4="$(ip -4 addr show)"
if [[ -z "${TARGET_IP:-}" ]]; then
    if command -v tailscale >/dev/null 2>&1; then
        TARGET_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
    fi
    if [[ -z "${TARGET_IP:-}" ]]; then
        if grep -Fq 'inet 100.90.243.105/' <<<"${LOCAL_IPV4}"; then
            TARGET_IP=100.90.243.105
        elif grep -Fq 'inet 192.168.1.144/' <<<"${LOCAL_IPV4}"; then
            TARGET_IP=192.168.1.144
        else
            TARGET_IP=100.90.243.105
        fi
    fi
fi
if ! grep -Fq "inet ${TARGET_IP}/" <<<"${LOCAL_IPV4}"; then
    echo "ERROR: Local host does not own TARGET_IP=${TARGET_IP}. Set TARGET_IP to a local IPv4 address." >&2
    exit 1
fi
echo "Verified: Host owns ${TARGET_IP}"

# Configuration
FEDPDM_DIR="${FEDPDM_DIR:-$HOME/fedpdm}"
VENV_PYTHON="$HOME/venv/bin/python"
RPI1_HOST="${RPI1_HOST:-eldemaster@100.81.53.84}"
RPI2_HOST="${RPI2_HOST:-eldemaster@100.117.114.55}"
FL_SERVER="${TARGET_IP}:8081"
SEEDS=(${SEEDS:-42 100 2024 7 777})
PROXIMAL_MU="${PROXIMAL_MU:-0}"   # >0 => FedProx
ROUNDS="${ROUNDS:-5}"
LOSS_FN="${LOSS_FN:-mse}"
export RESULTS_DIR="${RESULTS_DIR:-results/fd002}"
export CMAPSS_ZIP="${CMAPSS_ZIP:-$HOME/CMAPSSData.zip}"
TIMEOUT_SECONDS=1200  # 20 minutes timeout per seed

# Ensure results directory exists
mkdir -p "${FEDPDM_DIR}/${RESULTS_DIR}"

cd "${FEDPDM_DIR}"

for seed in "${SEEDS[@]}"; do
    echo "=================================================="
    echo "Starting federated run for SEED=${seed} at $(date)"
    echo "=================================================="

    # Pre-clean any running client processes on both Pis
    ssh -o ConnectTimeout=5 "${RPI1_HOST}" "pkill -f '[c]lient.py' || true" 2>/dev/null || true
    ssh -o ConnectTimeout=5 "${RPI2_HOST}" "pkill -f '[c]lient.py' || true" 2>/dev/null || true

    # Start server in background with SEED set and the venv python
    SERVER_LOG="${FEDPDM_DIR}/${RESULTS_DIR}/server_mu${PROXIMAL_MU}_${seed}.log"
    PYTHONUNBUFFERED=1 SEED=${seed} ROUNDS=${ROUNDS} PROXIMAL_MU=${PROXIMAL_MU} \
        "${VENV_PYTHON}" -u server.py "${SERVER_TRANSPORT[@]}" > "${SERVER_LOG}" 2>&1 &
    SERVER_PID=$!
    echo "Server started (PID: ${SERVER_PID}), logging to ${SERVER_LOG}"
    printf 'Active server log: %s\nPID: %s\n' "${SERVER_LOG}" "${SERVER_PID}" \
        > "${FEDPDM_DIR}/${RESULTS_DIR}/server_seed.log"

    # Wait 5 seconds
    echo "Waiting 5 seconds before launching clients..."
    sleep 5

    CLIENT_ARGS=(--loss-fn "${LOSS_FN}" "${CLIENT_TRANSPORT[@]}")
    if [[ -n "${DP_CLIP:-}" ]]; then
        CLIENT_ARGS+=(--dp-clip "${DP_CLIP}")
    fi
    if [[ -n "${DP_NOISE_MULT:-}" ]]; then
        CLIENT_ARGS+=(--dp-noise-mult "${DP_NOISE_MULT}")
    fi
    printf -v CLIENT_ARGS_QUOTED ' %q' "${CLIENT_ARGS[@]}"

    # Start client on the first Raspberry Pi (CLIENT_ID=1)
    echo "Launching Client 1 on ${RPI1_HOST}..."
    ssh -f -n "${RPI1_HOST}" "cd ~/fedpdm_client && nohup env PYTHONUNBUFFERED=1 SEED=${seed} CLIENT_ID=1 FL_SERVER=${FL_SERVER} ~/venv/bin/python -u client.py${CLIENT_ARGS_QUOTED} > client_mu${PROXIMAL_MU}_${seed}_1.log 2>&1 < /dev/null &"

    # Start client on the second Raspberry Pi (CLIENT_ID=2)
    echo "Launching Client 2 on ${RPI2_HOST}..."
    ssh -f -n "${RPI2_HOST}" "cd ~/fedpdm_client && nohup env PYTHONUNBUFFERED=1 SEED=${seed} CLIENT_ID=2 FL_SERVER=${FL_SERVER} ~/venv/bin/python -u client.py${CLIENT_ARGS_QUOTED} > client_mu${PROXIMAL_MU}_${seed}_2.log 2>&1 < /dev/null &"

    # Wait for server process to exit, with 20 minute timeout
    echo "Waiting for server (PID: ${SERVER_PID}) to complete (timeout: 20 min)..."
    elapsed=0
    timed_out=false
    while kill -0 "${SERVER_PID}" 2>/dev/null; do
        if [ "${elapsed}" -ge "${TIMEOUT_SECONDS}" ]; then
            echo "ERROR: Server timed out after 20 minutes for seed ${seed}!" >&2
            kill -9 "${SERVER_PID}" 2>/dev/null || true
            timed_out=true
            break
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    # Reap process
    wait "${SERVER_PID}" 2>/dev/null || true
    cp -f -- "${SERVER_LOG}" "${FEDPDM_DIR}/${RESULTS_DIR}/server_seed.log"

    if [ "${timed_out}" = true ]; then
        echo "Seed ${seed} run timed out."
    else
        echo "Server for seed ${seed} completed in ~${elapsed}s."
    fi

    # Kill leftover clients on both Pis
    echo "Killing leftover clients on Pis..."
    ssh -o ConnectTimeout=5 "${RPI1_HOST}" "pkill -f '[c]lient.py' || true" 2>/dev/null || true
    ssh -o ConnectTimeout=5 "${RPI2_HOST}" "pkill -f '[c]lient.py' || true" 2>/dev/null || true

    echo "Completed seed ${seed} at $(date)"
    echo ""
done

echo "=================================================="
echo "All federated runs finished at $(date)"
echo "=================================================="
