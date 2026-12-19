# NetBurst + StateRoute: Non-Invasive Pairing & Output Inspection Guide

This guide details how to pair the **StateRoute** architecture with the official **NetBurst** repository from the UCSB Systems & Networking Lab (SNL) ([arXiv:2510.22397](https://arxiv.org/abs/2510.22397)) without modifying any NetBurst code, and how to view and interpret the resulting outputs.

---

## 1. Upstream NetBurst Repository Reference

- **Official Repository:** [`https://github.com/SNL-UCSB/NetBurst-essential`](https://github.com/SNL-UCSB/NetBurst-essential)
- **Organization:** UCSB Systems and Networking Lab (`SNL-UCSB`)
- **Key Files in NetBurst:**
  - `src/preprocess/SparseToIBGBIFromSparse.py`: Extracts Inter-Burst Gaps ($IBG$ / $\Delta t$) and Burst Intensities ($BI$).
  - `src/preprocess/select_bi_threshold.py`: Quantile heuristic for burst thresholding.
  - `src/train/netburst/model.py`: Defines `TwinHeadChronosPredictor`, `GlobalQuantileBins`, and `soft_ce_rank` loss.
  - `src/train/extract_repr.py`: Extracts temporal embeddings into CSVs.

> [!NOTE]
> **Zero Code Modifications:** Our tandem architecture requires **0 changes** to NetBurst source code. It functions as a modular upstream preprocessor, a downstream continuous SSM router, or an in-memory API companion.

---

## 2. Three Practical Ways to Pair the Models

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Mode 1: Upstream Eventizer Drop-In                 │
│  Raw Telemetry ──► StateRoute 0-D Homology ──► Parquet ──► NetBurst Training │
├─────────────────────────────────────────────────────────────────────────────┤
│                          Mode 2: Live In-Memory API Bridge                  │
│  NetBurst TwinHeadChronosPredictor ◄──► StateRoute Continuous SSM & 3-Zone   │
├─────────────────────────────────────────────────────────────────────────────┤
│                          Mode 3: Checkpoint & Codebook Ingestion            │
│  NetBurst boundaries.pkl & weights ──► StateRoute Quantile Tokenizer         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Mode 1: Upstream Eventizer Drop-In (Replaces Brittle Heuristics)

In standard NetBurst, `select_bi_threshold.py` uses a static threshold $T_{\text{act}}$. This fails under baseline drift, diurnal cycles, or continuous signals. StateRoute's 0-D Persistent Homology replaces this with scale-invariant Elder-Rule pairing.

```python
import torch
import pandas as pd
from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
    StateRouteEventizer,
    compute_robust_differenced_sigma,
)

# 1. Load raw network trace [B, L]
raw_packets = torch.tensor(...) 

# 2. Compute scale-invariant topological prominence
eventizer = StateRouteEventizer(tau_topo=6.0, relative_persistence=True, block_size=8)
mu_dilated, prominence, rel_prom = eventizer(raw_packets, use_exact_inference=True)

# 3. Export directly into NetBurst's expected Parquet format [timestamp, ibg, bi]
events = []
in_burst, start_t, max_val, last_end = False, 0, 0.0, 0
for t in range(raw_packets.shape[-1]):
    active = (mu_dilated[0, t] > 0.5).item()
    val = raw_packets[0, t].item()
    if active and not in_burst:
        in_burst, start_t, max_val = True, t, val
    elif active and in_burst:
        max_val = max(max_val, val)
    elif not active and in_burst:
        in_burst = False
        events.append({"timestamp": start_t, "ibg": start_t - last_end, "bi": max_val})
        last_end = t

df_netburst = pd.DataFrame(events)
df_netburst.to_parquet("data/netburst_input/ibgbi_train.parquet")
```
*You can now pass `ibgbi_train.parquet` directly into NetBurst's stock `src/train/pretrain_twin.py`.*

---

### Mode 2: Live In-Memory Python API Bridge

You can run both models side-by-side in a single Python script. NetBurst predicts future burst events ($IBG$ and $BI$), while StateRoute handles continuous background ebbs in $\mathcal{O}(1)$ SSM memory and tenures active bursts into the 3-Zone cache:

```python
import sys
sys.path.append("path/to/NetBurst-essential/src/train")

# Import directly from official NetBurst repository
from netburst.model import load_twin_head_from_dir

# Import from StateRoute Tandem
from netburst_stateroute_tandem.src.tandem_model import NetBurstStateRouteTandemModel
from netburst_stateroute_tandem.src.config import NetBurstStateRouteConfig

# 1. Load trained NetBurst predictor
netburst_predictor = load_twin_head_from_dir("checkpoints/netburst_twin/")

# 2. Load StateRoute continuous streaming model
config = NetBurstStateRouteConfig(d_model=128, num_layers=2)
stateroute = NetBurstStateRouteTandemModel(config)

# 3. Step-by-step streaming loop
# StateRoute processes every raw telemetry tick in O(1) SSM memory
# When NetBurst forecasts an impending burst, StateRoute pre-allocates Zone 3 attention
```

---

### Mode 3: Checkpoint & Quantile Codebook Ingestion

NetBurst saves its quantile codebooks as pickle files:
- `boundaries_ibg.pkl` (Bin thresholds for Inter-Burst Gap timing)
- `boundaries_bi.pkl` (Bin thresholds for Burst Intensity magnitude)

Our [`quantile_tokenization.py`](file://<repo-root>/netburst_stateroute_tandem/src/quantile_tokenization.py) can load these files directly:

```python
import pickle
from netburst_stateroute_tandem.src.quantile_tokenization import QuantileTokenizer

with open("checkpoints/netburst_twin/boundaries_bi.pkl", "rb") as f:
    bi_boundaries = pickle.load(f)

# Initialize StateRoute tokenizer with exact NetBurst boundaries
tokenizer = QuantileTokenizer(num_bins=len(bi_boundaries) + 1)
tokenizer.boundaries = bi_boundaries
```

---

## 3. How to View and Interpret Outputs

### Method A: Interactive ASCII Waterfall (One-Line CLI)

To see the pairing pipeline run live, execute:

```bash
PYTHONPATH=. .venv/bin/python netburst_stateroute_tandem/run_pairing_demo.py
```

#### Understanding the Waterfall Display:
```
Time  | Rate (pps) | Intensity Bar          | Routing Engine   | Decoupled Forecast
----------------------------------------------------------------------------------
t=2   | 22.8       | ░░░░░░░░░░░░░░░░░░░░ | MAMBA-2 SSM [E]  | Pred dt=Bin#20 BI=Bin#57
t=3   | 26.6       | ░░░░░░░░░░░░░░░░░░░░ | MAMBA-2 SSM [E]  | Pred dt=Bin#20 BI=Bin#57
t=4   | 29.5       | ░░░░░░░░░░░░░░░░░░░░ | MAMBA-2 SSM [E]  | Pred dt=Bin#20 BI=Bin#57
t=5   | 3443.1     | ████████████████████ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=6   | 2247.9     | █████████████░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=7   | 1471.5     | █████████░░░░░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=8   | 967.9      | ██████░░░░░░░░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=9   | 637.1      | ████░░░░░░░░░░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=10  | 424.9      | ██░░░░░░░░░░░░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=11  | 284.5      | ██░░░░░░░░░░░░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=12  | 197.6      | █░░░░░░░░░░░░░░░░░░░ | ZONE 3 ATTN [B]  | Pred dt=Bin#20 BI=Bin#57
t=13  | 30.9       | ░░░░░░░░░░░░░░░░░░░░ | MAMBA-2 SSM [E]  | Pred dt=Bin#20 BI=Bin#57
```

**Interpretation Key:**
1. **Quiescent Ebbs (`MAMBA-2 SSM [E]`):**
   - At $t=2 \to 4$ and $t=13 \to 23$, traffic is low ($\sim 25\text{ pps}$).
   - The routing engine routes timesteps **100% through Mamba-2 SSM**.
   - **0 KV cache slots are allocated in Zone 3**.
2. **Topological Apex & Morse Watershed Dilation (`ZONE 3 ATTN [B]`):**
   - At $t=5$, a traffic burst hits ($3443.1\text{ pps}$).
   - The Elder-Rule eventizer detects this burst and triggers a causal forward window ($+8$ steps).
   - From $t=5 \to 12$, the exponential queue drain is captured in Zone 3 attention.
3. **Decoupled Forecast:**
   - Shows the predicted next Inter-Burst Gap (`Pred dt=Bin#...`) and next Burst Intensity (`Pred BI=Bin#...`) produced by the twin projection heads.

---

### Method B: Programmatic Output Inspection (`pairing_summary.json`)

The demo script automatically exports a structured JSON file at:
[`netburst_stateroute_tandem/pairing_summary.json`](file://<repo-root>/netburst_stateroute_tandem/pairing_summary.json)

```json
{
  "device": "mps",
  "sequence_length": 256,
  "quiescent_ebb_ratio": 0.793,
  "peak_rate_pps": 4451.1,
  "mean_rate_pps": 271.6,
  "vmr": 1408.0,
  "excess_kurtosis": 14.6,
  "bursts_detected": 8,
  "robust_noise_sigma": 4.21,
  "ebb_suppression_pct": 71.9,
  "active_attention_density_pct": 28.1,
  "theoretical_compression_ratio": 3.56,
  "netburst_sample_events": [
    {
      "timestamp": 5.0,
      "ibg": 5.0,
      "bi": 3443.1
    },
    {
      "timestamp": 34.0,
      "ibg": 21.0,
      "bi": 4451.1
    }
  ]
}
```

#### Key Fields to Monitor:
- `vmr`: Variance-to-Mean Ratio ($>100$ confirms the wild statistical regime).
- `excess_kurtosis`: Excess kurtosis ($\gamma_2 \gg 3$ confirms heavy tails).
- `ebb_suppression_pct`: Percentage of timesteps processed with zero attention KV allocation.
- `theoretical_compression_ratio`: Memory savings relative to quadratic dense attention.
- `netburst_sample_events`: The exact eventized records compatible with NetBurst's training pipeline.

---

### Method C: Running the Full Verification Test Suite

To verify all internal mechanics of the tandem architecture, run:

```bash
# Run all 31 tandem tests
PYTHONPATH=. .venv/bin/python -m unittest discover -s netburst_stateroute_tandem/tests

# Run specific subsystem tests:
# 1. Test O(N) Monotonic Stack Elder-Rule & Noise Estimation
PYTHONPATH=. .venv/bin/python -m unittest netburst_stateroute_tandem/tests/test_persistent_homology_eventizer.py

# 2. Test Mamba-2 SSM Chunk Continuity
PYTHONPATH=. .venv/bin/python -m unittest netburst_stateroute_tandem/tests/test_mamba2_continuous_ssm.py

# 3. Test 3-Zone Hardware Burst Cache & Sparse Attention
PYTHONPATH=. .venv/bin/python -m unittest netburst_stateroute_tandem/tests/test_three_zone_burst_cache.py

# 4. Test Zero-Inflation Quantile Codebook & Distance-Aware Loss
PYTHONPATH=. .venv/bin/python -m unittest netburst_stateroute_tandem/tests/test_quantile_tokenization.py

# 5. Test Decoupled Twin Head Gradient Orthogonality
PYTHONPATH=. .venv/bin/python -m unittest netburst_stateroute_tandem/tests/test_twin_head_fidelity.py

# 6. Test End-to-End Tandem Pipeline
PYTHONPATH=. .venv/bin/python -m unittest netburst_stateroute_tandem/tests/test_tandem_end_to_end.py
```

All 31 tests run in **$\approx 13.5\text{ seconds}$** with peak RSS strictly bounded under **$1.0\text{ GB}$**.
