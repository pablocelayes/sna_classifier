from tw_dataset.settings import DATAFRAMES_FOLDER
import os
import numpy as np
import pandas as pd
from os.path import join

import logging

# logging.basicConfig(level=logging.DEBUG)

def load_dataframe_raw(uid, tag="", sparse=False):
    """
        Creates a splitted featurized dataset (social features)
        around a given user.
            target (y): whether uid retweets or not given tweets
            features (X): whether the each user in the 2nd order neighborhood retweeted or not

    """
    logging.debug(f"Processing {uid}")
    if tag:
        tag = f"_{tag}"

    if sparse:
        Xytrain_fname = join(DATAFRAMES_FOLDER, f"raw_sparse/dfXtrain{tag}_{uid}.pickle")
        Xytest_fname = join(DATAFRAMES_FOLDER, f"raw_sparse/dfXtest{tag}_{uid}.pickle")
    else:
        Xytrain_fname = join(DATAFRAMES_FOLDER, f"raw/dfXtrain{tag}_{uid}.pickle")
        Xytest_fname = join(DATAFRAMES_FOLDER, f"raw/dfXtest{tag}_{uid}.pickle")

    exists = False
    if os.path.exists(Xytrain_fname):
        logging.debug("Path exists, trying to load")
        try:
            Xy_train = pd.read_pickle(Xytrain_fname)
            Xy_test = pd.read_pickle(Xytest_fname)
            exists = True
            logging.debug("OK")
        except Exception as e:
            logging.debug(f"Error loading {Xytrain_fname}: {e}")
            pass

    if not exists:
        return None

    feat_col_names = [c for c in Xy_train.columns if c != 'y']
    X_train = Xy_train[feat_col_names]
    y_train = Xy_train["y"]
    X_test = Xy_test[feat_col_names]
    y_test = Xy_test["y"]

    return X_train, X_test, y_train, y_test

def Xy_to_GNN_samples(central_user_id, neighbor_ids, global_inds_map, subgraph_edges, X, y):
    Xy = X.copy()
    Xy["label"] = y
    gnn_samples = []
    for _, r in Xy.iterrows():
        label = r["label"]
        retweeted_ids = [ni for ni in neighbor_ids if r[int(ni)] == 1]

        # Create a sample for the GNN
        sample = {
            "central_user_id": global_inds_map[central_user_id],
            "label": label,
            "neighbor_ids": [global_inds_map[ni] for ni in neighbor_ids],
            "retweeted_ids": [global_inds_map[ri] for ri in retweeted_ids],
            "edge_index": subgraph_edges,
        }
        gnn_samples.append(sample)

    return gnn_samples

def build_graph_index(graph):
    """Build the two whole-graph maps once, so per-user sample generation never rescans the graph.

    Returns (global_inds_map, twid_to_node): twid -> global node index, and twid -> node id.
    Matches the enumeration order create_gnn_train_val_samples used to build global_inds_map
    inline (last occurrence wins on duplicate twids), so sample indices are unchanged.
    """
    global_inds_map = {}
    twid_to_node = {}
    for i, (node, attrs) in enumerate(graph.nodes(data=True)):
        twid = attrs["twid"]
        global_inds_map[twid] = i
        twid_to_node[twid] = node
    return global_inds_map, twid_to_node


def build_user_structure(central_user_id, neighbor_cols, graph, global_inds_map, twid_to_node):
    """Per-user neighborhood structure shared by all of that user's samples and both splits.

    Only depends on (user, graph), so it is computed once per user and reused every epoch.
    Uses the precomputed twid_to_node map instead of scanning every graph node (the old hot path).
    """
    neighbor_ids = [str(ni) for ni in neighbor_cols]
    central_user_id = str(central_user_id)
    neighborhood_ids = [central_user_id] + neighbor_ids

    neighborhood_nodes = [twid_to_node[ni] for ni in neighborhood_ids]
    for i, node in enumerate(neighborhood_nodes):
        graph.nodes[node]["local_ind"] = i

    node_set = set(neighborhood_nodes)  # O(1) lookup
    subgraph_edges = [
        (graph.nodes[u]["local_ind"], graph.nodes[v]["local_ind"]) for u, v in graph.edges(neighborhood_nodes)
        if u in node_set and v in node_set
    ]
    return {
        "central_global": global_inds_map[central_user_id],
        "neighbor_global": [global_inds_map[ni] for ni in neighbor_ids],
        "neighbor_ids": neighbor_ids,
        "subgraph_edges": subgraph_edges,
    }


def samples_from_structure(structure, X, y):
    """GNN sample dicts for rows (X, y), reusing a prebuilt user structure.

    Produces exactly the dicts Xy_to_GNN_samples returned (central index, label, global neighbor
    indices, global retweeted indices, subgraph edges), but with no per-row graph lookups.
    """
    neighbor_ids = structure["neighbor_ids"]
    neighbor_global = structure["neighbor_global"]
    central_global = structure["central_global"]
    subgraph_edges = structure["subgraph_edges"]

    cols = [int(ni) for ni in neighbor_ids]        # == X.columns order (neighbor_ids come from it)
    X_vals = X[cols].to_numpy()                    # densify the selected columns once (rows x neighbors)
    # Align labels to X's rows by index, matching the old `Xy["label"] = y` join, then go positional.
    if hasattr(y, "reindex") and hasattr(X, "index"):
        y_vals = y.reindex(X.index).to_numpy()
    else:
        y_vals = np.asarray(y)

    n_neighbors = len(neighbor_global)
    samples = []
    for i in range(X_vals.shape[0]):
        row = X_vals[i]
        retweeted_ids = [neighbor_global[j] for j in range(n_neighbors) if row[j] == 1]
        samples.append({
            "central_user_id": central_global,
            "label": y_vals[i],
            "neighbor_ids": neighbor_global,
            "retweeted_ids": retweeted_ids,
            "edge_index": subgraph_edges,
        })
    return samples


def create_gnn_train_val_samples(central_user_id, graph, X_tr, y_tr, X_te, y_te, graph_index=None):
    """Train/val GNN samples for a user. Pass a prebuilt graph_index (from build_graph_index) to
    skip the whole-graph rescan; without it the index is built here, matching the old behaviour."""
    if graph_index is None:
        graph_index = build_graph_index(graph)
    global_inds_map, twid_to_node = graph_index
    structure = build_user_structure(central_user_id, X_tr.columns, graph, global_inds_map, twid_to_node)
    return samples_from_structure(structure, X_tr, y_tr), samples_from_structure(structure, X_te, y_te)
