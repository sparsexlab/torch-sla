#!/usr/bin/env bash
# Launch the distributed torch-sla examples on a single machine.
#
#   ./launch.sh              # run every example with 4 procs
#   ./launch.sh matvec 2     # one example, 2 procs
#   ./launch.sh all 8        # everything, 8 procs

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE=${1:-all}
NPROC=${2:-4}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}

# Single-node Gloo runs should bind to the host loopback interface when the
# user has not pinned GLOO_SOCKET_IFNAME explicitly; otherwise Gloo binds the
# first address returned by getaddrinfo(socket.gethostname()), which can be a
# non-loopback interface where desktop firewalls stall peer connections for
# unsigned or ad-hoc-signed Python builds.
if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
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
    local port
    port="$(free_port)"
    echo
    echo "========== $1 (nproc=$NPROC, 127.0.0.1:$port) =========="
    # Use explicit static loopback rendezvous rather than --standalone, which
    # passes socket.getfqdn() to c10d and hangs on hosts whose FQDN does not
    # resolve to loopback.
    torchrun \
        --master_addr=127.0.0.1 \
        --master_port="$port" \
        --nproc_per_node="$NPROC" \
        "$SCRIPT_DIR/$2"
}

case "$EXAMPLE" in
    matvec)      run "Distributed Matvec"       distributed_matvec.py ;;
    solve)       run "Distributed CG Solve"     distributed_solve.py ;;
    eigsh)       run "Distributed LOBPCG eigsh" distributed_eigsh.py ;;
    persistence) run "Distributed Persistence"  distributed_persistence.py ;;
    all)
        run "Distributed Matvec"       distributed_matvec.py
        run "Distributed CG Solve"     distributed_solve.py
        run "Distributed LOBPCG eigsh" distributed_eigsh.py
        run "Distributed Persistence"  distributed_persistence.py
        ;;
    *)
        echo "Usage: $0 {matvec|solve|eigsh|persistence|all} [nproc]"
        exit 1
        ;;
esac

echo
echo "All examples completed."
