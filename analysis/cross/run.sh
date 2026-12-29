#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TRANSFER="${TRANSFER:-./data"
export OPENBLAS_NUM_THREADS=4
g++ -O3 -std=c++11 -fPIC -shared pools.cpp -o libpools.so
python -Bu pools.py
python -Bu test_pools.py
python -Bu fresh.py
