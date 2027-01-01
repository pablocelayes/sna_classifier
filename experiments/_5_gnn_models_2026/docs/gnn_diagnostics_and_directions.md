# GNN Retweet Prediction — Diagnostics & Improvement Directions

_Last updated: 2027-01-01 · branch `2026gnns`_

This document collects what we have measured about the current GNN architecture for
retweet prediction, why the graph branch is underperforming, and the most promising
directions to improve it. It is grounded in (a) our own diagnostic runs, (b) the
2023 SIMBIG paper results, and (c) the GNN literature we reviewed.

---

## 1. Context

### 1.1 The 2023 SIMBIG baseline

The published work achieved a **general test F1 ≈ 83.8%** using three embeddings as input
to a (non-GNN) classifier:

1. **neighborhood** embedding,
2. **active neighborhood** embedding (aggregate over neighbors who retweeted),
3. **central user** embedding.

The decisive ingredient was the *active-neighborhood* representation combined with
*central-user* identity — i.e. an identity-aware summary of **which** users are active,
and **who** the central user is.

> ⚠️ **Comparability caveat.** The paper's 83.8% is F1 on the (roughly balanced)
> constructed task. Our GNN diagnostics report AP on the natural, heavily imbalanced
> distribution (base rate P(y=1) ≈ 0.0735). The two numbers are **not** on equal footing;
> comparisons below are directional, not numeric. The sampling is deliberately kept
> as-is for comparability with the paper (see project memory).

### 1.2 Current architecture (`RetweetGNN`, `gnn_models.py`)

```
frozen pretrained MagNet embeddings  +  per-node retweet_flag
        │
        ▼
     FF layer
        │
        ▼
  MagNetConv  (q=0.25, K=1, trainable_q=True; directed/spectral)
        │
        ▼
  TransformerConv
        │
        ▼
  central-node head  ──┐
                       ├──  learned gate (sigmoid)  ──▶  prediction
  shortcut head  ──────┘
  (2 features: retweet fraction, neighborhood size)
```

- Node 0 is the central user; `retweet_flag` is active iff the node retweeted.
- `edge_attr = retweet_flag[edge_index[1]]`; directed `edge_index` is passed to **both**
  `magnet1` and `transformer`.
- **Edge convention:** `A → B` means **A follows B**. So an **IN-neighbor of central = a
  follower**; an **OUT-neighbor = a followee**.
- `--gate-mode {learned, shortcut_only, gnn_only}`: `shortcut_only` forces gate=0 (pure
  shortcut head), `gnn_only` forces gate=1 (pure GNN branch), `learned` = sigmoid(gate_param).

### 1.3 Dataset construction (SIMBIG 2023)

- Target set `T(u) = ⋃_{x ∈ {u} ∪ followed(u)} timeline(x) − {t | author(t)=u}`.
  Note the **`{u}` term**: targets include the central user's own timeline.
- `timeline` = tweets **written OR retweeted** (authorship is included; verified in
  `tw_dataset/dbmodels.py:171`).
- Features are computed over `E_u` = the **2-hop neighborhood of the pruned K=50 `ig`
  graph** (`experiments/utils.py:get_level2_neighbours`), which includes the 1-hop set.

---

## 2. Diagnostics

### 2.1 Gate behavior & per-branch ablation

| Configuration            | Gate            | AP (val)        | Notes                                   |
|--------------------------|-----------------|-----------------|-----------------------------------------|
| `v3_full_ap_ema`         | ~0.034 (learned)| —               | **Gate collapsed to ~97% shortcut**     |
| `shortcut_only` (gate=0) | 0.0000 (forced) | **≈ 0.438**     | 2-feature head alone matches blended best |
| `gnn_only` (gate=1)      | 1.0000 (forced) | **≈ 0.027–0.032** | Full run: crawls from 0.0272 init to 0.0322 peak; no real ranking signal |

`gnn_only` training (job 1202391, full run — 4 epochs, ~43 h, cancelled after epoch 3
since the answer was settled; warmup = 2 epochs):

| Stage                     | Val Loss | AP        | Val F1 | Best AP | No-improve |
|---------------------------|----------|-----------|--------|---------|------------|
| init (pretrained)         | 2.84     | 0.0272    | 0.053  | 0.0272  | —          |
| step 4000 (µbatch 16k)    | 2.63     | 0.0272    | 0.055  | 0.0272  | warmup     |
| step 8000 (µbatch 32k)    | 1.90     | 0.0275    | 0.054  | 0.0272  | warmup     |
| ~end epoch 2              | 0.64     | 0.0314    | 0.059  | 0.0272  | —          |
| step 32000 (epoch 3)      | 0.66     | 0.0320    | 0.058  | 0.0272  | 1/4        |
| step 36000 (epoch 3)      | **0.66** | **0.0322**| 0.057  | 0.0272  | 2/4        |

**Read:** the pure-GNN branch learns to *calibrate* — val loss collapses **2.84 → 0.64**
(it matches the base rate) — but gains **essentially zero ranking power**: AP crawls only
**0.0272 → 0.0322** across the whole run. That ~0.005 total rise sits right at the
`min_delta` threshold, so **"Best AP" never updated past the initialization value** and
model selection counted 2/4 non-improving checkpoints before we cancelled. This holds
*well past warmup*, so it is **not** an under-training or warmup artifact: in isolation the
directed MagNet branch carries no rank-discriminative signal on this graph — which is
exactly why the learned gate collapsed onto the shortcut. F1/recall wobble (R 0.31 → 0.19
→ 0.24) is just the decision threshold sliding over a flat ranking. Against shortcut's
AP ≈ 0.438, this is a clean negative result for the current architecture.

### 2.2 Edge homophily / assortativity (`edge_homophily.py`, 20k val samples)

- Node activation rate p ≈ **0.0019**; P(y=1) ≈ **0.0735**; ~435M edges.
- **Assortativity ≈ 0.0010** — effectively no homophily at the node-activation level.
- Directional lift: forward ×1.47 / backward ×1.56 — **symmetric**, i.e. no useful
  directional asymmetry for a spectral filter to exploit.
- Central-adjacency (coverage in parentheses):
  - ≥1 active **follower** → P(y=1) = **0.42** (0.15% coverage)
  - **reciprocal** active neighbor → **0.50** (0.10% coverage)
  - active followee / any → **0.10** (12% coverage)
  - **0 active adjacent → 0.07 (88% of cases)**

### 2.3 Learned phase `q` (`learned_q.py`, on `v3_full_ap_ema`)

- `q`: **0.2325** (best) / **0.2296** (checkpoint) vs **0.25** init — **barely moved**.
  Consistent with no asymmetric homophilous structure to exploit (confounded further by
  the gate starving the branch of gradient).

### 2.4 Local reproduction (notebook `4.3 graph structural signal diagnostics.ipynb`, 12k samples / 8 users)

- P(y=1) = 0.0552.
- **Count is non-monotonic / partly anti-correlated:** P(y=1 | 0 active) = **1.0**;
  1 active → 0.01 (90% of cases); 3–5 → 0.20; 6+ → 0.73. Pooled corr(#active, y) = **−0.147**
  (within-user ≈ −0.5).
  - The `0 active → ~1.0` artifact is **intended by construction** — driven by the `{u}`
    term in `T(u)` plus `E_u` being the *pruned* graph's 2-hop set (real retweet sources
    frequently fall **outside** `E_u`). Kept for paper comparability; **not a bug**.
- Degree structure: out ≈ **47.1**, in ≈ 0.9, reciprocal ≈ 0.6.
- **Count-controlled structural test (the key positive result):** at a *fixed* active count,
  proximity to central gives large lift —
  - k=1: adjacent **0.050** vs non-adjacent 0.005 (**10.1×**)
  - k=2: **0.121** vs 0.023 (**5.3×**)
  - k≥3: **0.506** vs 0.079 (**6.4×**)
- Active-node placement: **1-hop 11.9% / 2-hop 87.9%**.

### 2.5 Synthesis

The predictive signal is **local, identity-dependent, and relational-to-central**:
- Almost all of it is captured by simple aggregates (the 2-feature shortcut) plus
  *who* is active relative to central (1-hop followers / reciprocal links).
- Homophily ≈ 0 and symmetric ⇒ MagNet's spectral/directed machinery has little to exploit.
- The current GNN **smooths this away**: it averages frozen position-embeddings over a
  degree-~47, mostly-inactive 2-hop ego-net, then reads out only the central node — diluting
  the local needle and discarding each active node's relation to central.

---

## 3. Literature anchors

- **MagNet** — magnetic Laplacian phase `q` encodes directionality; q=0 undirected,
  q=0.25 fully antisymmetric.
- **Dir-GNN** (Rossi et al., LoG 2023) — direction helps **only when it raises effective
  homophily** (heterophilic graphs); recommends separate in/out aggregation. Our graph is
  ~homophily-neutral and directionally symmetric, so plain directed spectral conv is a poor fit.
- **DeepInf** (Qiu et al.) — attention (GAT) over the ego-network with the **central node
  explicitly marked**; influence prediction from the active neighbor set.
- **Social-influence-locality** (Zhang et al.) — retweet influence **decays sharply with
  structural distance**; 1-hop vs 2-hop placement matters. Matches our count-controlled result.

---

## 4. Proposed improvement directions (ranked)

### Direction 1 — Encode each node's relation *to the central user* (highest payoff)

The count-controlled test localizes the signal to proximity-to-central, and the current
model discards it (it has `retweet_flag` but no notion of *where* an active node sits
relative to central). Add per-node features:
- hop-distance to central (1 vs 2),
- edge-type-to-central (follower / followee / reciprocal / none),
- active × relation interaction.

This injects exactly the 5–10× proximity lift we measured. Cheap, directly addresses the
measured gap. Anchored in social-influence-locality and DeepInf's marked ego node.

### Direction 2 — Rebuild the paper's winning representation: attention-pooled *active-neighborhood* readout

The paper won with a dedicated active-neighborhood embedding + central embedding. We
currently fold activity into `edge_attr` and read out only the central node. Add a second
readout branch: **DeepInf/GAT-style attention pooling over only the active neighbors**,
concatenated with the central representation. Lets the model weight *which* active users
matter (identity) — the one thing the shortcut provably cannot do.

### Direction 3 — Learnable node identity instead of frozen MagNet embeddings

`q` didn't move and the frozen embeddings encode graph *position*, not retweet *propensity*
(unlike the paper's task-tuned embeddings). Options: learnable per-user identity embeddings,
a learnable per-user retweet-propensity term, or end-to-end fine-tuning of MagNet instead of
freezing it. Likely a core reason the branch is stuck: its inputs don't carry the identity
signal the paper exploited. (7.8M samples over a bounded user set make learnable embeddings
feasible.)

### Direction 4 — Train the GNN on the residual (fix gate collapse)

The gate collapses because the shortcut is an easier path to the same loss, so the GNN never
receives gradient to specialize. Freeze the shortcut head (or use a boosting frame where the
GNN predicts what the shortcut's probability *misses*) so the GNN must explain only the
variance proximity/identity can add. A training-procedure fix, but the enabler that lets
1–3 show up in the blended model rather than being gated out.

### Lower priority / likely dead ends

- Pushing harder on MagNet's directed spectral machinery (tuning `q`, more hops, deeper
  layers). Homophily ≈ 0 ⇒ spectral smoothing has nothing to exploit; deeper/wider
  aggregation only dilutes the local needle further.
- If anything, **shrink the receptive field**: 1-hop + only-active 2-hop nodes, dropping the
  inactive 2-hop majority (pure noise at degree ~47). Prefer attention that can ignore them
  over spectral conv that smooths over them.

### Recommended single bet

**Direction 1 + Direction 2 together** — a central-relative, identity-aware attention pooling
over active neighbors. This reconstructs the paper's proven signal *and* adds what a GNN can
do that flat embeddings cannot: model relations *among* the active neighbors.

---

## 5. Reproducibility pointers

- `edge_homophily.py` — base rates, degree structure, homophily/assortativity, directional
  asymmetry, central-adjacency coverage/recall.
- `learned_q.py` — reads `magnet1.q` from checkpoints vs the 0.25 init.
- `4.3 graph structural signal diagnostics.ipynb` — local reproduction (count distribution,
  Point-2 coverage, edge pass, count-controlled structural test).
- `--gate-mode {learned, shortcut_only, gnn_only}` in `train_gnn.py` — per-branch ablation.
