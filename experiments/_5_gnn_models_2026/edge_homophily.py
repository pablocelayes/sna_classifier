"""Edge-homophily / directional-signal diagnostic for the retweet ego-nets.

Motivation (Rossi et al., Dir-GNN, LoG 2023): keeping edge direction helps a
GNN only when it raises the *effective homophily* of the label along edges.
Here the per-tweet "label" of a node is its activation (did it retweet this
tweet): neighbours are active iff their id is in retweeted_ids; the central
node's activation is the sample label y.

Edge convention in this graph (tw_users_subgraph_from_univ.py): an edge A -> B
means "A follows B". Relative to the central node (local index 0):
  * OUT-neighbour  central -> v  : someone the central user FOLLOWS (a followee).
  * IN-neighbour   u -> central  : someone who FOLLOWS the central user (a follower).
The feature-neighbours (X columns) are the central user's followees, so a node
that is also an IN-neighbour is a followee who follows back -> a RECIPROCAL
(mutual-follow) tie.

We measure, over many real val ego-nets:
  (A) activation edge-homophily & assortativity (all edges);
  (B) directional asymmetry of influence (fwd vs bwd activation lift);
  (C) task-relevant central locality: how well active followers / followees /
      reciprocal ties / any-neighbours predict the central label y, with
      coverage and recall for each;
  (D) ego-net degree structure (sanity on who the neighbours are).

Run in the gnn_cluster venv. Env: MAX_SAMPLES (default 20000), N_USERS (cap).
"""
import sys, os, json, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_HOME = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
for p in (SCRIPT_DIR, PROJECT_HOME):
    if p not in sys.path:
        sys.path.insert(0, p)

import networkx as nx
from tw_dataset.settings import IG_GRAPH_PATH
import utils

MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "20000"))
N_USERS = int(os.environ.get("N_USERS", "0"))  # 0 = no cap
SAMPLE_USER_JSON = os.environ.get(
    "SAMPLE_USER_JSON",
    os.path.join(SCRIPT_DIR, "experiments/v3_full_ap_ema/user_sample.json"),
)

print("loading graph...", flush=True)
t = time.time()
graph = nx.read_graphml(IG_GRAPH_PATH)
print(f"graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges "
      f"({time.time()-t:.0f}s)", flush=True)
gi = utils.build_graph_index(graph)

samp = json.load(open(SAMPLE_USER_JSON))
uids = []
for grp in ("u_train", "au_train", "u_test", "au_test", "test_users", "train_users"):
    uids += list(samp.get(grp, []))
seen = set()
uids = [u for u in uids if not (u in seen or seen.add(u))]
if N_USERS:
    uids = uids[:N_USERS]
print(f"users available: {len(uids)}", flush=True)

samples = []
for u in uids:
    if len(samples) >= MAX_SAMPLES:
        break
    d = utils.load_dataframe_raw(u, sparse=True)
    if d is None:
        continue
    X_tr, X_te, y_tr, y_te = d
    _tr, te = utils.create_gnn_train_val_samples(u, graph, X_tr, y_tr, X_te, y_te,
                                                 graph_index=gi)
    samples += te
samples = samples[:MAX_SAMPLES]
print(f"val samples collected: {len(samples)}", flush=True)

t = time.time()

# --- edge-level directed accumulators (vectorised per sample) --------------
e_n = 0
e_equal = 0
e_src_active = 0
e_tgt_active = 0
e_both_active = 0
s_sum = t_sum = st_sum = 0.0  # a_s, a_t are 0/1 so sum of squares == sum

# --- per-sample central-locality arrays ------------------------------------
N = len(samples)
Y = np.zeros(N, dtype=np.int8)
act_in = np.zeros(N, dtype=np.int32)    # active FOLLOWERS (edge u->central)
act_out = np.zeros(N, dtype=np.int32)   # active FOLLOWEES (edge central->v)
act_recip = np.zeros(N, dtype=np.int32)  # active RECIPROCAL (both directions)
act_any = np.zeros(N, dtype=np.int32)   # active neighbours adjacent either way
deg_in = np.zeros(N, dtype=np.int32)
deg_out = np.zeros(N, dtype=np.int32)
deg_recip = np.zeros(N, dtype=np.int32)
n_neighbours = np.zeros(N, dtype=np.int32)
central_leak = 0
n_nodes_total = 0
n_nodes_active = 0

for k, s in enumerate(samples):
    central = s["central_user_id"]
    nbr = list(s["neighbor_ids"])
    n_nb = len(nbr)
    n_neighbours[k] = n_nb
    rt = set(s["retweeted_ids"])
    y = int(s["label"])
    Y[k] = y
    # activation bit per local node: node 0 = central (=y), 1.. = neighbours
    active = np.empty(n_nb + 1, dtype=np.int8)
    active[0] = y
    if n_nb:
        active[1:] = np.fromiter((1 if uid in rt else 0 for uid in nbr),
                                 dtype=np.int8, count=n_nb)
    if central in rt:
        central_leak += 1
    n_nodes_total += n_nb + 1
    n_nodes_active += int(active.sum())

    edges = s["edge_index"]
    if not edges:
        continue
    E = np.asarray(edges, dtype=np.int64)        # (num_edges, 2): [src, tgt]
    src, tgt = E[:, 0], E[:, 1]
    a_s = active[src].astype(np.int64)
    a_t = active[tgt].astype(np.int64)

    e_n += E.shape[0]
    e_equal += int(np.count_nonzero(a_s == a_t))
    e_src_active += int(a_s.sum())
    e_tgt_active += int(a_t.sum())
    both = a_s & a_t
    e_both_active += int(both.sum())
    s_sum += float(a_s.sum()); t_sum += float(a_t.sum()); st_sum += float(both.sum())

    # central-incident edges
    in_mask = tgt == 0            # u -> central  (followers)
    out_mask = src == 0           # central -> v  (followees)
    in_src = src[in_mask]         # follower local indices
    out_tgt = tgt[out_mask]       # followee local indices
    deg_in[k] = in_src.size
    deg_out[k] = out_tgt.size
    act_in[k] = int(active[in_src].sum()) if in_src.size else 0
    act_out[k] = int(active[out_tgt].sum()) if out_tgt.size else 0
    # reciprocal = nodes that are both a follower and a followee of central
    recip = np.intersect1d(in_src, out_tgt, assume_unique=False)
    deg_recip[k] = recip.size
    act_recip[k] = int(active[recip].sum()) if recip.size else 0
    # any-neighbour (union of in/out adjacency)
    adj = np.union1d(in_src, out_tgt)
    act_any[k] = int(active[adj].sum()) if adj.size else 0

print(f"edge/locality pass: {time.time()-t:.1f}s\n", flush=True)

p_node = n_nodes_active / max(n_nodes_total, 1)
p_central = Y.mean()
n_pos = int(Y.sum())


def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def block(name, cond):
    """Conditional positive rate, coverage and recall for a boolean condition."""
    cond = np.asarray(cond, bool)
    cov = int(cond.sum())
    rate = float(Y[cond].mean()) if cov else float("nan")
    recall = float(Y[cond].sum()) / n_pos if n_pos else float("nan")
    print(f"  {name:34s} P(y=1)={rate:6.4f}  covers {cov:6d} "
          f"({100*cov/N:5.2f}% samples)  recall={recall:5.3f}")


print("=" * 78)
print("BASE RATES")
print(f"  node activation rate p            = {p_node:.4f}")
print(f"  central positive rate P(y=1)      = {p_central:.4f}  ({n_pos}/{N})")
print(f"  central-in-retweeted leaks        = {central_leak}/{N}  (expect 0)")

print("\n(D) EGO-NET DEGREE STRUCTURE (mean per sample)")
print(f"  #neighbours (feature cols)        = {n_neighbours.mean():8.1f}")
print(f"  out-deg central->followee         = {deg_out.mean():8.1f}")
print(f"  in-deg  follower->central         = {deg_in.mean():8.1f}")
print(f"  reciprocal (mutual) ties          = {deg_recip.mean():8.1f}")
print(f"  (out-deg / #neighbours            = {deg_out.mean()/max(n_neighbours.mean(),1e-9):.3f}"
      f"  -> ~1.0 means neighbours ARE the followees)")

print("\n(A) ACTIVATION EDGE-HOMOPHILY (all directed edges)")
n = max(e_n, 1)
print(f"  edges                              = {e_n}")
print(f"  edge homophily  P(a_s==a_t)        = {e_equal / n:.4f}")
cov = st_sum / n - (s_sum / n) * (t_sum / n)
var_s = s_sum / n - (s_sum / n) ** 2
var_t = t_sum / n - (t_sum / n) ** 2
assort = cov / np.sqrt(var_s * var_t) if var_s > 0 and var_t > 0 else float("nan")
print(f"  endpoint activation assortativity  = {assort:.4f}  (0 = none)")

print("\n(B) DIRECTIONAL INFLUENCE ASYMMETRY (all edges)")
fwd = e_both_active / max(e_src_active, 1)
bwd = e_both_active / max(e_tgt_active, 1)
print(f"  P(tgt active | src active)         = {fwd:.4f}   lift x{fwd/max(p_node,1e-9):.2f}")
print(f"  P(src active | tgt active)         = {bwd:.4f}   lift x{bwd/max(p_node,1e-9):.2f}")
print(f"  asymmetry |fwd-bwd|                = {abs(fwd-bwd):.4f}")

print("\n(C) CENTRAL LOCALITY: predicting y from active neighbours")
print(f"  corr(#active FOLLOWERS   , y)      = {corr(act_in,    Y):.4f}")
print(f"  corr(#active FOLLOWEES   , y)      = {corr(act_out,   Y):.4f}")
print(f"  corr(#active RECIPROCAL  , y)      = {corr(act_recip, Y):.4f}")
print(f"  corr(#active ANY-neighbour, y)     = {corr(act_any,   Y):.4f}   (undirected)")
print()
print(f"  {'baseline':34s} P(y=1)={p_central:6.4f}  covers {N:6d} (100.00% samples)  recall=1.000")
block(">=1 active FOLLOWER   (in)",   act_in >= 1)
block(">=1 active FOLLOWEE   (out)",  act_out >= 1)
block(">=1 active RECIPROCAL (both)", act_recip >= 1)
block(">=1 active ANY neighbour",     act_any >= 1)
block("0 active neighbours",          act_any == 0)
print("=" * 78)
print("\nREADING IT (weigh the conditional rate BY its coverage/recall):")
print("  * A high P(y=1) slice with tiny coverage/recall cannot move aggregate")
print("    AP -- it is a rare high-precision cue, not a lever.")
print("  * If most positives fall in '0 active neighbours' (high recall there),")
print("    the graph carries little of the retweet signal: no conv operator or")
print("    direction choice can propagate activation that is not on its edges;")
print("    the fix is upstream (graph coverage/alignment, node features), not")
print("    the layer. Expect a gnn_only run to land near the pretrained AP.")
