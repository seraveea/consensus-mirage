#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="$PWD/cache" REPS=50000 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 MKL_NUM_THREADS=3
mkdir -p cache results
cd checks
g++ -std=c++11 -O3 -fPIC -shared votes.cpp -o libvotes.so
g++ -std=c++14 -O3 -fPIC -shared bridge.cpp -o libbridge.so
if [ -f ../cache/votes_qa_q8_pop.npz ]; then
    python -Bu prepare.py
else
    test -n "${TRANSFER:-}" || { echo "Set TRANSFER to the input archive root or supply all 30 votes files in cache/."; exit 2; }
    python -Bu build_v12.py
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu brute_bridge.py
python -Bu groups.py & g=$!
python -Bu matched.py & m=$!
python -Bu bridge.py
python -Bu estimate.py & e=$!
python -Bu targets.py & t=$!
wait "$m"
python -Bu explain_start.py & s=$!
wait "$g"
python -Bu fixed_priority.py
wait "$e"
wait "$t"
wait "$s"
cd ..
python -B validate.py
