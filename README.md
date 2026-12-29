# The Consensus Mirage: How Coordinated Sampling Amplifies Incorrect Agreement Across LLM Runs

Anonymous open-source code release accompanying the ACL 2027 submission.
Model weights, benchmark datasets, and exploratory runs are excluded to keep the software archive compact and self-contained.

## Repository Layout

```text
consensus-mirage/
├── sampling/                       # Core coordinated decoding & shared-prefix generation engine
│   ├── coordinated_rules.py        # Exact implementations of IID, Arithmetic, Lattice, Stratified, Prefix-Sorted, Prefix-ID
│   ├── decoders.py                 # Batched decoding primitives and deterministic per-item RNG derivation
│   ├── engine.py                   # Shared-prefix KV-cache batched generation engine (Chat & Mix starts)
│   ├── root.py / common.py / policy.py  # First-token distribution & Chat/Mix start controls
│   ├── generate.py                 # Multi-panel, multi-seed generation driver across tasks
│   ├── protocol.py                 # Prompt templates for PopQA, TriviaQA, MMLU, GSM8K, BoolQ
│   ├── labels.py                   # Reference-independent answer parsing and normalization
│   └── evaluate.py                 # Alias-aware factual QA, MMLU, GSM8K, BoolQ scoring & cluster bootstrap
├── analysis/                       # Mechanistic decomposition, cross-pool reallocation & selective QA
│   ├── spec.py / ballots.py        # Within-round diversity (Pass@8), voting accuracy (V), repeated wrong agreement (J)
│   ├── shuffle.py                  # Rival-vote redistribution & within-pool shuffling controls (§4)
│   ├── units.py                    # Source-row expansion and paired bootstrap contrast aggregation
│   ├── option_laws.py              # Restricted MMLU option-probability analysis (§5.2)
│   ├── cross/                      # Cross-pool wrong-label reallocation preserving first-token strata (§4)
│   │   ├── pools.cpp               # Fast C++ cross-pool reallocation kernel
│   │   ├── pools.py
│   │   ├── fresh.py
│   │   └── test_pools.py           # Exact subset-enumeration verification of cross-pool reallocation
│   ├── checks/                     # Selective QA, 16-vote pooling vs. agreement ranking, & C++ kernels (§5, App. G–K)
│   │   ├── votes.cpp               # Fast C++ vote-histogram kernel
│   │   ├── bridge.cpp              # Fast C++ exact pooling-vs-agreement bridge kernel
│   │   ├── brute_bridge.py         # Independent brute-force subset verification of bridge.cpp
│   │   └── *.py                    # Selective coverage curves, alias sensitivity, tie-priority & operating-point checks
│   ├── validate.py                 # Family-size and cross-table identity checker
│   └── reproduce.sh                # Master offline CPU reproduction script (compiles votes.cpp & bridge.cpp)
├── figures/                        # Matplotlib publication data-figure scripts (Figs. 3–5)
└── tests/
    └── test_coordinated_rules.py   # Zero-data CPU unit test verifying marginal preservation & Consensus Mirage mechanism
```

## Quickstart (CPU Self-Tests & C++ Kernel Verification)

```bash
pip install numpy scipy pandas matplotlib

# 1. Verify marginal preservation and Consensus Mirage effect across sampling rules
python3 tests/test_coordinated_rules.py

# 2. Verify cross-pool reallocation against exact subset enumeration
(cd analysis/cross && g++ -std=c++14 -O3 -fPIC -shared pools.cpp -o libpools.so && python3 test_pools.py)

# 3. Compile C++ bridge kernel and verify against brute-force enumeration
(cd analysis/checks && g++ -std=c++14 -O3 -fPIC -shared bridge.cpp -o libbridge.so && python3 brute_bridge.py)
```

## Running Full Offline Analysis

Given exported vote/rank records under `TRANSFER`:

```bash
TRANSFER=/path/to/vote_records bash analysis/reproduce.sh
```

## Regenerating Figures

```bash
DATA_DIR=/path/to/analysis_results OUT_DIR=./out python3 figures/fig3_divergence.py
```

## License

Released under the MIT License (`LICENSE`). Public benchmarks and open-weight checkpoints remain governed by their respective licenses.
