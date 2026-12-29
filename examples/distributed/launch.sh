#!/usr/bin/env bash
# Launch the distributed torch-sla examples.
#
# Single node (default; uses explicit loopback rendezvous):
#   ./launch.sh                 # run every example with 4 procs
#   ./launch.sh matvec 2        # one example, 2 procs
#   ./launch.sh all 2           # everything, 2 procs
#
# Multiple nodes (untested standard torchrun c10d template; set both
# RDZV_ENDPOINT=HEAD_NODE_IP:PORT and NNODES=<n> on EVERY node and run
# the SAME command on each; optional RDZV_ID defaults to "sla"):
#   RDZV_ENDPOINT=HEAD_NODE_IP:29500 NNODES=2 ./launch.sh all 4
#
# The example scripts auto-select NCCL+CUDA when CUDA is available (one
# GPU per LOCAL_RANK) and fall back to Gloo+CPU otherwise. Set
# CUDA_VISIBLE_DEVICES='' to force CPU on a GPU host.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE=${1:-all}
NPROC=${2:-4}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}

RDZV_ENDPOINT=${RDZV_ENDPOINT:-}
NNODES=${NNODES:-}
RDZV_ID=${RDZV_ID:-sla}

if [[ -n "$RDZV_ENDPOINT" && -z "$NNODES" ]]; then
    echo "Error: NNODES must be set when RDZV_ENDPOINT is set (e.g. RDZV_ENDPOINT=HEAD_IP:29500 NNODES=2 $0 ...)." >&2
    exit 1
fi

# Single-node Gloo runs should bind to the host loopback interface when the
# user has not pinned GLOO_SOCKET_IFNAME explicitly; otherwise Gloo binds the
# first address returned by getaddrinfo(socket.gethostname()), which can be a
# non-loopback interface where desktop firewalls stall peer connections for
# unsigned or ad-hoc-signed Python builds. Do NOT force loopback in multi-node
# mode, where peers communicate across hosts.
if [[ -z "$RDZV_ENDPOINT" && -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        export GLOO_SOCKET_IFNAME=lo0
    else
        export GLOO_SOCKET_IFNAME=lo
    fi
fi

free_port() {
    "$PYTHON" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

run() {
    local key="$1"
    local label="$2"
    local script="$3"
    echo
    if [[ -n "$RDZV_ENDPOINT" ]]; then
        local rdzv_id="${RDZV_ID}-${key}"
        echo "========== $label (multi-node nnodes=$NNODES, nproc=$NPROC, rdzv=$RDZV_ENDPOINT, id=$rdzv_id) =========="
        torchrun \
            --nnodes="$NNODES" \
            --nproc_per_node="$NPROC" \
            --rdzv-id="$rdzv_id" \
            --rdzv-backend=c10d \
            --rdzv-endpoint="$RDZV_ENDPOINT" \
            "$SCRIPT_DIR/$script"
    else
        local port
        port="$(free_port)"
        echo "========== $label (nproc=$NPROC, 127.0.0.1:$port) =========="
        # Use explicit static loopback rendezvous rather than --standalone,
        # which passes socket.getfqdn() to c10d and hangs on hosts whose FQDN
        # does not resolve to loopback.
        torchrun \
            --master_addr=127.0.0.1 \
            --master_port="$port" \
            --nproc_per_node="$NPROC" \
            "$SCRIPT_DIR/$script"
    fi
}

case "$EXAMPLE" in
    matvec)               run matvec               "Distributed Matvec"               distributed_matvec.py ;;
    solve)                run solve                "Distributed CG Solve"             distributed_solve.py ;;
    eigsh)                run eigsh                "Distributed LOBPCG eigsh"         distributed_eigsh.py ;;
    persistence)          run persistence          "Distributed Persistence"          distributed_persistence.py ;;
    connected_components) run connected_components "Distributed connected_components" distributed_connected_components.py ;;
    nonlinear_solve)      run nonlinear_solve      "Distributed nonlinear_solve"      distributed_nonlinear_solve.py ;;
    all)
        run matvec               "Distributed Matvec"               distributed_matvec.py
        run solve                "Distributed CG Solve"             distributed_solve.py
        run eigsh                "Distributed LOBPCG eigsh"         distributed_eigsh.py
        run persistence          "Distributed Persistence"          distributed_persistence.py
        run connected_components "Distributed connected_components" distributed_connected_components.py
        run nonlinear_solve      "Distributed nonlinear_solve"      distributed_nonlinear_solve.py
        ;;
    *)
        echo "Usage: $0 {matvec|solve|eigsh|persistence|connected_components|nonlinear_solve|all} [nproc]"
        echo "Multi-node (untested template): set RDZV_ENDPOINT=HEAD_IP:PORT NNODES=<n> (run on every node)."
        exit 1
        ;;
esac

echo
echo "All examples completed."
