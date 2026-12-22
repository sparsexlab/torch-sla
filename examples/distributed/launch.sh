#!/usr/bin/env bash
# Launch the distributed torch-sla examples.
#
#   ./launch.sh              # run every example with 4 procs
#   ./launch.sh matvec 2     # one example, 2 procs
#   ./launch.sh all 8        # everything, 8 procs

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE=${1:-all}
NPROC=${2:-4}

# Single-node Gloo runs should bind to the host loopback interface when the
# user has not pinned GLOO_SOCKET_IFNAME explicitly; otherwise Gloo resolves
# the hostname to a LAN/VPN interface where desktop firewalls can stall peer
# connections.
if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        export GLOO_SOCKET_IFNAME=lo0
    else
        export GLOO_SOCKET_IFNAME=lo
    fi
fi

run() {
    echo
    echo "========== $1 (nproc=$NPROC) =========="
    torchrun --standalone --nproc_per_node="$NPROC" "$SCRIPT_DIR/$2"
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
