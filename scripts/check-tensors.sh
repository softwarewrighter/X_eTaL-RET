#!/usr/bin/env bash
# Check X_eTaL-tensors at the known-good commit (TENSORS_COMMIT): its
# clone is clean at that commit, and the libraries used here (Tensor,
# Contract, Neural) import and answer through scripts/xt with the pinned
# xetal, on values worked by hand.
#   scripts/check-tensors.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$root/scripts/tensors.sh" >/dev/null
sha="$(cut -c1-7 "$root/TENSORS_COMMIT")"
expect() { # expect WANT EXPRESSION
  got="$("$root/scripts/xt" eval --ascii -e "$2" 2>&1)" || true
  [ "$got" = "$1" ] || { echo "check-tensors: '$2' gave '$got', expected '$1'" >&2; exit 1; }
}
expect "2" '"tn:" u_se< "Tensor"
tn:r_ankOf 2 3 r_eshape 0'
expect "$(printf '19 22\n43 50')" '"ct:" u_se< "Contract"
(2 2 r_eshape 1 2 3 4) ct:m_atmul 2 2 r_eshape 5 6 7 8'
expect "0 0 3" '"nn:" u_se< "Neural"
nn:r_elu -2 0 3'
echo "check-tensors: ok ($sha)"
