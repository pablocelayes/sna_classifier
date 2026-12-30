"""Read the learned MagNet phase parameter q from saved checkpoints.

q is initialised at 0.25 (fully antisymmetric across a one-way edge) and is
trainable (MagNetConv(trainable_q=True)). After training:
  - q drifted toward 0  -> the model found direction unhelpful (~undirected).
  - q stayed near 0.25   -> the directed/spectral signal is being exploited.
Caveat: if the learned gate collapsed onto the shortcut head, the GNN branch
(and hence q) gets almost no gradient, so an unmoved q is uninformative. Read
q from a gnn_only run (gate forced to 1) for an honest signal.

Usage:  python learned_q.py [<experiment_dir> ...]
Default: experiments/v3_full_ap_ema next to this script. No GPU needed.
"""
import sys, os
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_NAMES = ["best_retweet_gnn_general.pt", "training_checkpoint.pt"]
# nested dicts that may hold a model state_dict inside a training checkpoint
NESTED_KEYS = ["model_state_dict", "state_dict", "ema_state_dict",
               "ema_model_state_dict", "model", "ema"]


def iter_state_dicts(obj, prefix=""):
    """Yield (label, state_dict) pairs found in a loaded checkpoint object."""
    if not isinstance(obj, dict):
        return
    if any(isinstance(k, str) and "." in k and torch.is_tensor(v)
           for k, v in obj.items()):
        yield (prefix or "state_dict", obj)
    for k in NESTED_KEYS:
        if k in obj and isinstance(obj[k], dict):
            yield from iter_state_dicts(obj[k], prefix=f"{prefix}{k}/")


def q_entries(sd):
    """Return [(key, value_float)] for params that look like a MagNet q."""
    out = []
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        base = k.rsplit(".", 1)[-1]
        if base == "q":
            out.append((k, float(v.reshape(-1)[0].item()) if v.numel() else float("nan")))
    return out


def main(dirs):
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        print(f"\n=== {tag} ===")
        found_any = False
        for name in CKPT_NAMES:
            path = os.path.join(d, name)
            if not os.path.exists(path):
                continue
            try:
                obj = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                obj = torch.load(path, map_location="cpu", weights_only=False)
            seen = set()
            for label, sd in iter_state_dicts(obj):
                for k, val in q_entries(sd):
                    sig = (k, round(val, 6))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    found_any = True
                    print(f"  {name} [{label}] {k} = {val:.4f}  "
                          f"(init 0.25, delta={val - 0.25:+.4f})")
            if not seen:
                print(f"  {name}: no 'q' parameter in state_dict "
                      f"(trainable_q may have been False)")
        if not found_any:
            print("  (no checkpoints with a q parameter found)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [os.path.join(SCRIPT_DIR, "experiments", "v3_full_ap_ema")]
    main(args)
