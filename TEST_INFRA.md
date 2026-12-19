# StateRoute: End-to-End Test Infrastructure Specification

**Document Status**: Authoritative E2E Test Infrastructure Specification  
**Version**: 1.0.0 (Camera-Ready Publication Readiness Track)  
**Date**: 2026-11-18  
**Scope Target**: Repository-wide E2E verification across Pillar 1 (`from_scratch_130m`), Pillar 2 (`distilled_model`), Pillar 3 (`netburst_stateroute_tandem`), and Academic Research Paper Artifacts (`stateroute_ssm_research_paper.md`)  
**Test Runner**: Standalone executable CLI runner (`tests/e2e/run_e2e_tests.py`) and standard `pytest`  

---

## 1. Executive Summary & Test Philosophy

The StateRoute End-to-End (E2E) Test Infrastructure establishes a comprehensive, mathematically rigorous, and opaque-box verification framework engineered to validate the entire hybrid architecture against the publication standards of top-tier academic venues (NeurIPS, ICML, ICLR, and SIGCOMM).

### Core Testing Tenets

1. **Opaque-Box & Requirement-Driven**:
   Tests are written exclusively against external module interfaces, contractual APIs, and observable system behaviors derived directly from authoritative requirements in `ORIGINAL_REQUEST.md` and `PROJECT.md`. Tests do not monkey-patch internal private attributes or bind to transient implementation details, ensuring complete freedom for underlying performance optimizations.

2. **Progressive Testability Across 4 Architectural Tiers**:
   The test suite is structured into four progressive tiers that escalate systematically in complexity, interaction surface, and operational realism:
   - **Tier 1 (Feature Coverage / Happy Path)**: Validates functional isolation, input-output tensor contracts, and primary execution paths across all 12 core features ($F_1$ to $F_{12}$).
   - **Tier 2 (Boundary & Corner Cases)**: Stresses extreme operational limits, including zero-length buffers, massive context lengths ($L \in \{4\text{K}, 16\text{K}, 64\text{K}, 128\text{K}\}$), high overdispersion (VMR $> 100$, excess kurtosis $\gamma_2 \gg 10$), and IEEE 754 half-precision type promotion under FP16/BF16.
   - **Tier 3 (Cross-Feature Combinations)**: Evaluates pairwise and tripartite subsystem couplings, verifying that stateful components (such as rolling conv states, Three-Zone KV caches, SVD weight projections, and topological routers) maintain numerical stability and causal invariance when composed.
   - **Tier 4 (Real-World Application Scenarios)**: Exercises full multi-component workloads modeling production deployment environments: wild-regime network packet burst tracking, long-horizon needle retrieval under memory-bounded generation, and eidetic foundation distillation.

3. **Strict Academic & Implementation Integrity**:
   No synthetic surrogate shortcuts, trigonometric mock functions ($h + 0.1\sin(h)$), or unconditional evaluation increments (`correct += 1`) are permitted. All needle matching verifies authentic string content or cosine-similarity embedding metrics. Telemetry generation accurately reproduces physical packet arrival statistics, queue backpressure dynamics, and heavy-tailed Pareto distributions.

---

## 2. Feature Inventory (F1 to F12 Mapping)

The table below provides complete traceability from requirements and architectural pillars to test coverage requirements:

| Feature ID | Feature Name | Architectural Pillar | Origin Requirement | Description & Interface Contract | Tier 1 Target | Tier 2 Target | Tier 3 Coupling | Tier 4 Scenario |
|:---:|:---|:---|:---|:---|:---:|:---:|:---|:---|
| **F1** | Authentic RULER Evaluation | Pillar 2 (`distilled_model`) | R1 (Tier 1 Blocker) | Authentic string and cosine-similarity needle retrieval across $L \in \{4\text{K}, 16\text{K}, 64\text{K}, 128\text{K}\}$, eliminating unconditional `correct += 1`. | $\ge 5$ tests | $\ge 5$ tests | Pair with F5 (Memory Cache) | Scenario 1 (Long-Horizon Retrieval) |
| **F2** | Authentic Teacher Distillation | Pillar 2 (`distilled_model`) | R1 (Tier 1 Blocker) | Forward pass ingestion of genuine Qwen frozen teacher activations/features; elimination of trigonometric surrogates. | $\ge 5$ tests | $\ge 5$ tests | Pair with F3 (SVD Adaptation) | Scenario 3 (Eidetic Distillation) |
| **F3** | SVD $W_B$ Weight Adaptation | Pillar 2 (`distilled_model`) | R1 (Tier 1 Blocker) | Mathematical projection adapting $W_B$ $[4096, 128]$ into student `b_proj.weight` $[2048, 4096]$ via head-wise transposition and tiling. | $\ge 5$ tests | $\ge 5$ tests | Pair with F4 (Conv State) | Scenario 3 (Eidetic Distillation) |
| **F4** | Mamba-2 Rolling Conv State | Pillar 1 & Pillar 2 | R1 (Tier 1 Blocker) | Persistent rolling conv buffer of shape $[B, d_{\text{inner}}, d_{\text{conv}}-1]$ in `mamba2_ssd.py`, eliminating the 0.368 step-decoding divergence. | $\ge 5$ tests | $\ge 5$ tests | Pair with F5 & F6 | Scenario 6 (Zero-Divergence Streaming) |
| **F5** | Three-Zone Generation Runtime | Pillar 1 & Pillar 2 | R3 (Systems Polish) | Direct wiring of `ThreeZoneMemoryHierarchy` into `forward()` and `generate()`, establishing true $\mathcal{O}(1)$ step KV caching. | $\ge 5$ tests | $\ge 5$ tests | Pair with F1 & F4 | Scenario 1 (Memory-Bounded Generation) |
| **F6** | Pillar 3 FP16/BF16 Type Promotion | Pillar 3 (`netburst_tandem`) | R1 (Tier 1 Blocker) | Half-precision propagation passing `dtype=scores.dtype` to masks/constants and propagating dtype in `init_streaming_state()`. | $\ge 5$ tests | $\ge 5$ tests | Pair with F4 & F8 | Scenario 2 & 6 (Mixed-Precision Streaming) |
| **F7** | Zero-Inflation Noise Floor Defense | Pillar 3 & Paper Artifact | R2 (Theoretical Hardening) | Empirical sensitivity analysis sweep over $q \in [0.05, 0.50]$ on heavy-tailed distributions justifying the $q=0.20$ noise floor. | $\ge 5$ tests | $\ge 5$ tests | Pair with F8 (Trace Benchmark) | Scenario 2 & 5 (Scale Invariance) |
| **F8** | Network Trace Benchmarking | Pillar 3 (`netburst_tandem`) | R3 (Systems Polish) | Ingestion of realistic packet traces, benchmarking streaming throughput and P99 latency against baseline architectures. | $\ge 5$ tests | $\ge 5$ tests | Pair with F6 & F7 | Scenario 2 & 5 (High-Throughput Telemetry) |
| **F9** | Lemma 1 Homology Error Bound | Paper Artifact (`research_paper.md`) | R2 (Theoretical Hardening) | Formal verification of Lemma 1 derivation bounding $|P_{\text{exact}} - P_{\text{causal}}| \le L_f \max(0, \delta_s - \tau)$ under Lipschitz conditions. | $\ge 5$ tests | $\ge 5$ tests | Pair with F10 (Euler Bound) | Scenario 4 (Theoretical Invariants) |
| **F10** | SSM Euler Discretization Bound | Paper Artifact (`research_paper.md`) | R2 (Theoretical Hardening) | Mathematical verification of first-order Taylor expansion bound $\epsilon_{\text{rel}} \le \frac{1}{2}|A|\Delta_t + \mathcal{O}(|A|^2 \Delta_t^2)$. | $\ge 5$ tests | $\ge 5$ tests | Pair with F9 & F11 | Scenario 4 (Theoretical Invariants) |
| **F11** | STE Dual Ascent Reframing | Paper Artifact (`research_paper.md`) | R2 (Theoretical Hardening) | Formal characterization of dual ascent as an empirically stabilized penalty method with projected dual integral control. | $\ge 5$ tests | $\ge 5$ tests | Pair with F10 (SSM Dynamics) | Scenario 4 (Theoretical Invariants) |
| **F12** | Master Repository Suite Rerun | Whole Repository | R3 (Systems Polish) | Comprehensive execution and 100% pass verification across all 106+ unit tests across Pillars 1, 2, and 3. | $\ge 5$ tests | $\ge 5$ tests | Pair with all features | Whole-system verification gate |

---

## 3. Test Architecture & Directory Layout

The E2E test infrastructure is organized under `tests/e2e/`, completely segregated from unit tests, with dedicated modules per tier and centralized fixtures:

```
StateRoute/
├── TEST_INFRA.md                          # Authoritative E2E infrastructure documentation
├── stateroute_ssm_research_paper.md        # Camera-ready research paper artifact
├── tests/
│   ├── e2e/
│   │   ├── __init__.py                    # Test package marker
│   │   ├── conftest.py                    # Comprehensive shared fixtures & generators
│   │   ├── run_e2e_tests.py               # Standalone executable CLI test runner
│   │   ├── test_tier1_feature_coverage.py # Tier 1: Feature Coverage (F1-F12, >= 60 tests)
│   │   ├── test_tier2_boundary_corner.py  # Tier 2: Boundary & Corner Cases (>= 60 tests)
│   │   ├── test_tier3_cross_feature.py    # Tier 3: Cross-Feature Interactions (>= 12 tests)
│   │   └── test_tier4_real_world.py       # Tier 4: Real-World Scenarios (>= 6 tests)
│   └── ... (existing unit tests)
├── from_scratch_130m/                     # Pillar 1 implementation & unit tests
├── distilled_model/                       # Pillar 2 implementation & unit tests
└── netburst_stateroute_tandem/             # Pillar 3 implementation & unit tests
```

### Shared Fixtures & Data Generators (`conftest.py`)

1. **Hardware & Precision Fixtures**:
   - `cpu_device`, `available_device`: Automated selection of host compute hardware (CPU, Metal MPS, CUDA).
   - `fp32_dtype`, `fp16_dtype`, `bf16_dtype`: Standardized floating-point precision fixtures.
   - `dtype_fixture`: Parametrized fixture systematically cycling test execution across all supported data types.
   - `half_precision_dtype`: Dedicated half-precision fixture (FP16 / BF16) for type promotion verification.

2. **Synthetic Packet Stream Telemetry Generator**:
   - Encapsulated by `PacketTelemetryStream` dataclass.
   - Generates authentic physical packet series using `make_synthetic_packet_stream()`:
     - Baseline sinusoidal tidal drift combined with Poisson/Gaussian noise.
     - Heavy-tailed Pareto microburst cascades (Pareto shape $\alpha \in [1.1, 1.4]$).
     - Variance-to-Mean Ratio overdispersion ($\text{VMR} > 100$).
     - High excess kurtosis ($\gamma_2 \gg 10$) reproducing production core-router microbursts.
     - Physical queue simulation: $Q_{t+1} = \max(0, \min(C, Q_t + \text{arrivals}_t - \text{service}_t))$.
   - Fixtures: `synthetic_packet_stream`, `bursty_packet_stream`, `quiescent_packet_stream`, `multi_rate_packet_streams` (1 Gbps vs 100 Gbps scale-invariance pair), and `telemetry_stream_factory`.

3. **Needle-in-a-Haystack RULER Benchmark Generator**:
   - Encapsulated by `RULERNeedleSample` dataclass.
   - Complies with official RULER methodology (Hsieh et al., 2024):
     - Multi-scale context lengths $L \in \{4\text{K}, 16\text{K}, 64\text{K}, 128\text{K}\}$.
     - Syntactic anchors placed across shallow (10%), median (50%), and deep (90%) sequence positions.
     - Unique symbolic identifiers and high-dimensional information payloads.
     - Verified retrieval checks: `match_string()` for lexical matching and `match_embedding()` via cosine similarity ($> 0.85$).
   - Fixtures: `ruler_generator`, `ruler_sample_4k`, `ruler_sample_16k`, `ruler_sample_64k`, and `ruler_sample_128k`.

4. **Mamba-2 Test Configurations**:
   - Encapsulated by `Mamba2TestConfig` dataclass.
   - Exposes exact buffer shape contracts:
     - `conv_state_shape`: $[B, d_{\text{inner}}, d_{\text{conv}}-1]$.
     - `ssm_state_shape`: $[B, \text{num\_heads}, \text{head\_dim}, d_{\text{state}}]$.
     - `b_proj_weight_shape`: $[\text{num\_heads} \times d_{\text{state}}, d_{\text{inner}}]$.
   - Fixtures: `mamba2_tiny_config`, `mamba2_default_config`, `mamba2_medium_config`, `mamba2_distill_config`, and `mamba2_config_factory`.

5. **SVD WB Weight Matrices and Shape Adaptation**:
   - Encapsulated by `SVDWBSample` dataclass.
   - Authoritative adaptation function `adapt_svd_wb_to_b_proj(W_B, num_heads, d_inner, d_state)`.
   - Transforms teacher Key projection SVD $W_B \in \mathbb{R}^{d_{\text{model}} \times d_{\text{state}}}$ into student weight tensor $W_{\text{proj}} \in \mathbb{R}^{(\text{num\_heads} \times d_{\text{state}}) \times d_{\text{inner}}}$ via head-wise transposition and tiling.
   - Fixtures: `svd_wb_sample`, `adapt_wb_matrix_fn`, and `svd_adaptation_factory`.

6. **Academic Research Paper Artifact Inspector**:
   - Encapsulated by `PaperArtifactInspector` class.
   - Programmatically verifies theoretical disclosures, formal lemma statements, bounds, and sensitivity curves in `stateroute_ssm_research_paper.md`.
   - Methods: `has_lemma_1()`, `has_euler_discretization_bound()`, `has_ste_dual_ascent_reframing()`, `has_noise_floor_sensitivity()`, and `check_all_theoretical_claims()`.
   - Fixtures: `paper_path`, `paper_inspector`, and `paper_content`.

---

## 4. Real-World Application Scenarios (Tier 4)

Tier 4 evaluates the complete StateRoute architecture under realistic production deployment workloads where multiple subsystems operate concurrently:

### Scenario 1: Long-Horizon RULER Needle Retrieval Under Dynamic Memory Budget (F1 + F5)
- **Workload**: A sequence of $L = 65,536$ tokens containing multiple embedded symbolic needles is streamed into `StateRouteCausalLM`.
- **Mechanism**: The Cartesian Elder-Rule prominence router assigns attention tenures, actively routing transient background tokens to the continuous Mamba-2 SSM while preserving high-prominence needle anchors in the Three-Zone KV cache.
- **Verification**: Generates new tokens autoregressively from the final query prompt using $\mathcal{O}(1)$ step KV caching (`use_cache=True`). Evaluates authentic needle retrieval accuracy against dense quadratic baseline and verifies that peak KV cache VRAM footprint is reduced by $\ge 8\times$ without retrieval degradation.

### Scenario 2: End-to-End Tandem Network Burst Ingestion & Quiescent Ebb Tracking (F6 + F7 + F8)
- **Workload**: A continuous 5,000-step telemetry stream characterized by wild-regime microbursts (VMR $> 150$, excess kurtosis $\gamma_2 > 20$) is ingested by `NetBurstStateRouteTandemModel` under `torch.float16` and `torch.bfloat16`.
- **Mechanism**: The 0-D persistent homology eventizer tracks baseline drift with the $q=0.20$ noise floor, suppressing quiescence and activating the Three-Zone burst cache only upon genuine topological feature birth.
- **Verification**: Confirms zero runtime type crashes during half-precision streaming, benchmarks streaming throughput (packets/sec) and P99 latency against static threshold baselines, and verifies zero memory leakage across consecutive microburst cascades.

### Scenario 3: Eidetic SVD Weight Distillation & Continuous Autoregressive Decoding (F2 + F3 + F4)
- **Workload**: A detached student StateRoute block inherits weights from a frozen Qwen teacherKey projection via Phase 0 SVD seeding.
- **Mechanism**: `adapt_svd_wb_to_b_proj` maps $W_B$ $[4096, 128]$ into student `b_proj.weight` $[2048, 4096]$. The student is trained for 100 distillation steps against genuine teacher activations, then executed in autoregressive generation.
- **Verification**: Verifies that the persistent rolling `conv_state` buffer of shape $[B, d_{\text{inner}}, d_{\text{conv}}-1]$ maintains exact numerical parity ($< 10^{-5}$ divergence) between sequential single-token decoding and chunked parallel prefill, eliminating the historical 0.368 divergence.

### Scenario 4: Theoretical Claim Invariants vs Empirical Simulation (F9 + F10 + F11)
- **Workload**: Formal mathematical statements in `stateroute_ssm_research_paper.md` are cross-referenced directly against numerical simulation scripts.
- **Mechanism**:
  1. Simulates acausal persistent homology vs online causal streaming with forward dilation $\tau$, validating Lemma 1 bound $|P_{\text{exact}} - P_{\text{causal}}| \le L_f \max(0, \delta_s - \tau)$.
  2. Numerically integrates Euler-discretized SSM states vs continuous matrix exponential ZOH, validating relative truncation error $\epsilon_{\text{rel}} \le \frac{1}{2}|A|\Delta_t$.
  3. Simulates STE dual ascent dynamics, confirming that projected dual integral control maintains bounded budget violation without divergence.
- **Verification**: Confirms that paper claims strictly match simulated empirical invariants.

### Scenario 5: Dual-Stream Network Telemetry Scale Invariance Under 100x Baseline Drift (F7 + F8)
- **Workload**: Two packet streams with identical relative microburst events but a $100\times$ difference in baseline rate (1 Gbps edge link vs 100 Gbps core trunk) are processed in parallel.
- **Mechanism**: Scale-invariant 0-D persistent homology computes topological prominence relative to local filtration persistence rather than an absolute packet-per-second threshold.
- **Verification**: Proves that burst event detection masks and tenure allocations are strictly identical between both streams, whereas a static thresholding baseline fails completely on at least one stream.

### Scenario 6: Mixed-Precision High-Throughput Burst Streaming with Zero-Divergence Conv State (F4 + F5 + F6)
- **Workload**: High-frequency streaming execution combining continuous SSM state updates, rolling conv buffers, and Three-Zone burst attention in half-precision.
- **Mechanism**: State buffers are initialized via `init_streaming_state(dtype=torch.float16)`. Steps alternate between single-packet ingress and multi-packet burst trains.
- **Verification**: Verifies that state tensors maintain FP16 precision without unprompted promotion to FP32, that single-step and chunked evaluations yield identical numerical state representations, and that streaming step latency remains strictly bounded under sustained load.

---

## 5. Coverage Thresholds & Quality Gates

To guarantee camera-ready publication readiness, the E2E test suite enforces rigorous quantitative thresholds:

| Test Tier | Focus / Scope | Minimum Target Count | Passing Criteria |
|:---|:---|:---:|:---|
| **Tier 1** | Feature Coverage (F1 to F12 in isolation) | **$\ge 60$ tests** (5 per feature $\times$ 12) | 100% Pass Rate; zero runtime exceptions; strict contract conformance. |
| **Tier 2** | Boundary & Corner Cases (Limits, zero, extremes) | **$\ge 60$ tests** (5 per feature $\times$ 12) | 100% Pass Rate; robust handling of extreme sequence lengths, zero-length queues, and precision limits. |
| **Tier 3** | Cross-Feature Combinations (Pairwise interactions) | **$\ge 12$ tests** (Pairwise feature pairs) | 100% Pass Rate; numerical stability under concurrent subsystem interactions. |
| **Tier 4** | Real-World Application Scenarios (End-to-end integration) | **$\ge 6$ tests** (Realistic production workflows) | 100% Pass Rate; end-to-end task completion; memory reduction $\ge 8\times$; zero conv state divergence. |
| **TOTAL** | **Full Repository E2E Verification Suite** | **$\ge 138$ tests** | **100% Pass Rate Across All Executed Tests** |

### Quality Gates for `TEST_READY.md` Publication

1. **Gate 1 (Syntax & Compilation)**: All test files under `tests/e2e/` must pass Python AST parsing and syntax compilation with zero warnings or errors.
2. **Gate 2 (Threshold Compliance)**: Total test count must satisfy $\text{Count} \ge 138$, with every tier meeting or exceeding its individual target.
3. **Gate 3 (Zero Regression)**: All 106+ existing repository unit tests across Pillars 1, 2, and 3 must continue to pass cleanly (zero failures, zero errors).
4. **Gate 4 (Execution Determinism)**: The test suite must execute cleanly under standard seeds with zero flaky tests or timing-dependent deadlocks.

---

## 6. Standalone Runner Guide (`tests/e2e/run_e2e_tests.py`)

The test runner provides a unified, CLI-driven execution engine capable of running all tiers or targeted subsets, checking coverage thresholds, and outputting formatted reports.

### Command-Line Usage

```bash
# Execute the entire 4-tier E2E test suite
python tests/e2e/run_e2e_tests.py

# Execute specific tiers
python tests/e2e/run_e2e_tests.py --tier 1
python tests/e2e/run_e2e_tests.py --tier 1 --tier 2
python tests/e2e/run_e2e_tests.py -t 1,3,4

# Filter tests by feature tag (e.g. F1, F4, F12)
python tests/e2e/run_e2e_tests.py --feature F1
python tests/e2e/run_e2e_tests.py -t 1 -f F4

# Dry-run inspection (collect and verify test inventory without execution)
python tests/e2e/run_e2e_tests.py --dry-run

# Enforce coverage threshold checks (fails if test count < target)
python tests/e2e/run_e2e_tests.py --thresholds-check

# Verbose output with fail-fast execution
python tests/e2e/run_e2e_tests.py -v -x

# Export execution metrics to machine-readable JSON
python tests/e2e/run_e2e_tests.py --json-output e2e_results.json
```

### CLI Option Reference

| Option | Flag | Description |
|:---|:---:|:---|
| `--tier` | `-t` | Specify one or more tiers to execute (`1`, `2`, `3`, `4`, or `all`). Repeatable and comma-separable. |
| `--feature` | `-f` | Filter test execution by feature tag (passed to `pytest -k`). |
| `--verbose` | `-v` | Increase test output verbosity (`-v` or `-vv`). |
| `--dry-run` | — | Collect test items and display tier inventory without executing. |
| `--fail-fast` | `-x` | Terminate test run immediately upon encountering the first test failure. |
| `--thresholds-check` | — | Verify that collected/passed test counts meet or exceed defined targets. |
| `--json-output` | — | Path to write structured JSON test execution report. |

### Exit Codes

- `0`: All executed tests passed cleanly and met all specified threshold criteria.
- `1`: One or more tests failed, timed out, or target coverage thresholds were not satisfied.

---

## 7. Verification & Anti-Cheating Compliance

In accordance with academic rigor and the teamwork integrity charter:
1. **No Mock Results**: Expected test outputs are derived from mathematical equations, formal proofs, or reference computations, never hardcoded tautologies.
2. **No Test Facades**: Every test executes genuine model forward passes, state transitions, or filtration algorithms.
3. **Independent Audit**: A designated `teamwork_auditor` independently verifies test isolation, parameter coverage, and execution authenticity prior to milestone sign-off.
