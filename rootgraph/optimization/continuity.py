"""Supervised root-fragment association with globally exclusive endpoint matching.

Feature extraction and decoding do not read reference root IDs. References are
accepted only by the separate training-target function. Predicted ownership is
merged along admissible continuations without editing foreground or state maps.
"""

from pathlib import Path
import json
import pickle
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.special import expit, logit
import networkx as nx
from ..common import write_json, sha256

FEATURES = [
    "neural_connection_logit",
    "gap_over_20px",
    "opposed_direction_alignment",
    "endpoint_facing",
    "absolute_log_width_ratio",
    "RGB_mean_distance",
    "embedding_cosine",
    "foreground_bridge_support",
    "temporal_support_difference",
]


def load_context(work):
    """Load immutable graph evidence and decoded axes; no annotation input."""
    work = Path(work)
    snapshots = pickle.loads((work / "axis/root_axis_snapshots.pkl").read_bytes())
    periods = list(snapshots)
    return dict(
        work=work,
        snapshots=snapshots,
        periods=periods,
        nodes=dict(np.load(work / "local/data/graph/ownership.npz")),
        raw=np.load(work / "raw_graph.npz")["features"],
        embedding=np.load(work / "joint/joint_inference.npz")["embedding"],
        rgb={
            t: np.array(Image.open(work / "base/data/upper" / f"{t}_RGB.png")) / 255.0
            for t in periods
        },
        support={
            t: maximum_filter(
                np.array(Image.open(work / "junction/full" / f"{t}_classes.png")) > 0, size=5
            )
            for t in periods
        },
    )


def endpoint_body(context, candidate, side):
    """Return the proximal axis body without its ambiguous endpoint core."""
    p = context["snapshots"][candidate["period"]]["points"][candidate[f"axis_{side}"]]
    p = p if candidate[f"end_{side}"] == 0 else p[::-1]
    return p[2 : min(24, len(p))]


def features(context, candidates):
    """Compute nine reference-free features for each geometric continuation."""
    rows = []
    for v in candidates:
        t = v["period"]
        color, width, embedding, history = [], [], [], []
        for side in ["a", "b"]:
            body = endpoint_body(context, v, side)
            n = np.unique(context["nodes"][t][body[:, 1], body[:, 0]])
            n = n[n >= 0]
            if not len(n):
                raise ValueError("A continuation endpoint lacks graph-node evidence.")
            color.append(context["rgb"][t][body[:, 1], body[:, 0]].mean(0))
            width.append(float(context["raw"][n, 6].mean()))
            z = context["embedding"][n].mean(0)
            embedding.append(z / max(np.linalg.norm(z), 1e-8))
            history.append(
                [
                    float(context["support"][tt][body[:, 1], body[:, 0]].mean())
                    for tt in context["periods"]
                ]
            )
        p = np.clip(v["same_root_probability"], 1e-6, 1 - 1e-6)
        line = np.rint(
            np.linspace(v["point_a"], v["point_b"], max(2, int(v["distance_px"]) + 1))
        ).astype(int)
        rows.append(
            [
                float(logit(p)),
                v["distance_px"] / 20,
                v["alignment"],
                v["facing"],
                abs(np.log((width[0] + 0.1) / (width[1] + 0.1))),
                np.linalg.norm(color[0] - color[1]),
                float(embedding[0] @ embedding[1]),
                float(context["support"][t][line[:, 1], line[:, 0]].mean()),
                float(np.mean(np.abs(np.array(history[0]) - history[1]))),
            ]
        )
    return np.asarray(rows, dtype=float).reshape(-1, len(FEATURES))


def training_targets(context, candidates, reference):
    """Derive local same-root labels; both endpoint bodies must share a partition.

    At least four known skeleton samples and 95% root-ID/partition purity are
    required at each endpoint. Unknown references are ignored, including cores.
    """
    ref = dict(np.load(reference))
    targets, splits = [], []
    for v in candidates:
        root_ids, partitions = [], []
        for side in ["a", "b"]:
            q = endpoint_body(context, v, side)
            ids = ref[v["period"] + "_root_id"][q[:, 1], q[:, 0]]
            ss = ref["spatial_split"][q[:, 1], q[:, 0]]
            known = ids >= 0
            rid, split = -1, -1
            if known.sum() >= 4:
                u, n = np.unique(ids[known], return_counts=True)
                su, sn = np.unique(ss[known], return_counts=True)
                if n.max() / n.sum() >= 0.95 and sn.max() / sn.sum() >= 0.95:
                    rid, split = int(u[n.argmax()]), int(su[sn.argmax()])
            root_ids.append(rid)
            partitions.append(split)
        valid = min(root_ids) >= 0 and partitions[0] == partitions[1]
        targets.append(int(root_ids[0] == root_ids[1]) if valid else -1)
        splits.append(partitions[0] if valid else -1)
    return np.asarray(targets), np.asarray(splits)


def fit(x, target, split):
    """Fit a regularized balanced logistic association head on split 0 only."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    train = (split == 0) & (target >= 0)
    if len(np.unique(target[train])) != 2:
        raise ValueError("Training requires both same-root and different-root endpoints.")
    scaler = StandardScaler().fit(x[train])
    model = LogisticRegression(C=1, class_weight="balanced", random_state=20261203)
    model.fit(scaler.transform(x[train]), target[train])
    return dict(
        features=FEATURES,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coefficient=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        training_candidates=int(train.sum()),
        training_positive=int(target[train].sum()),
        regularization_C=1,
        class_weight="balanced",
        seed=20261203,
        score_interpretation="Balanced association score, not a calibrated population probability.",
    )


def predict(x, model):
    """Evaluate the compact learned head without a scikit-learn estimator file."""
    if model.get("family") == "histogram_gradient_boosting":
        from .association import predict as predict_association

        return predict_association(x, model)
    if model["features"] != FEATURES:
        raise ValueError("Continuation feature schema mismatch.")
    return expit(
        ((x - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["coefficient"])
        + model["intercept"]
    )


def match_period(naxes, period, candidates, scores, threshold, prior):
    """Maximum-weight endpoint matching followed by cycle-free component unions."""
    parent = np.arange(naxes)
    used = set()

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return int(a)

    # Preserve existing admissible joins and reserve their physical endpoints.
    for key, ids in prior.get("groups", {}).get(period, {}).items():
        for i in ids:
            parent[i] = int(key)
    for v in prior.get("accepted", []):
        if v["period"] == period:
            used.update([(v["axis_a"], v["end_a"]), (v["axis_b"], v["end_b"])])
    graph = nx.Graph()
    for i, (v, score) in enumerate(zip(candidates, scores)):
        if v["period"] != period or score < threshold:
            continue
        a, b = int(v["axis_a"]), int(v["axis_b"])
        ea, eb = (a, int(v["end_a"])), (b, int(v["end_b"]))
        if ea in used or eb in used or find(a) == find(b):
            continue
        weight = float(
            logit(np.clip(score, 1e-9, 1 - 1e-9)) - logit(threshold) + 0.1 * v["alignment"]
        )
        graph.add_edge(ea, eb, weight=weight, index=i)
    matched = nx.max_weight_matching(graph)
    edges = sorted(
        [graph.edges[a, b] for a, b in matched], key=lambda e: (-e["weight"], e["index"])
    )
    accepted = []
    for e in edges:
        i = e["index"]
        v = candidates[i]
        a, b = find(v["axis_a"]), find(v["axis_b"])
        if a == b:
            continue
        parent[b] = a
        accepted.append(dict(v, continuity_score=float(scores[i]), matching_weight=e["weight"]))
    return np.array([find(i) for i in range(naxes)]), accepted


def mappings(context, candidates, scores, threshold):
    """Decode every period using one sequence-wide learned scoring rule."""
    prior_path = context["work"] / "ownership_association.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    result, accepted = {}, []
    for t, snapshot in context["snapshots"].items():
        result[t], links = match_period(
            len(snapshot["points"]), t, candidates, scores, threshold, prior
        )
        accepted.extend(links)
    return result, accepted


def refine(work, model_path, threshold):
    """Apply learned, endpoint-exclusive associations without reference access."""
    context = load_context(work)
    model = json.loads(Path(model_path).read_text())
    if sha256(Path(work) / "joint/joint_best.pt") != model["source_sha256"]["neural_checkpoint"]:
        raise ValueError("The continuity head requires its bound neural checkpoint.")
    if "candidate_config" in model:
        from .ownership_refinement import score_candidates

        candidates = score_candidates(
            work,
            Path(work) / "joint/joint_best.pt",
            **model["candidate_config"],
            use_inference_cache=True,
        )
        write_json(Path(work) / "continuity_candidates.json", candidates)
    else:
        candidates = json.loads((Path(work) / "ownership_candidates.json").read_text())
    scores = predict(features(context, candidates), model)
    mapping, accepted = mappings(context, candidates, scores, threshold)
    for t, m in mapping.items():
        path = Path(work) / "junction/ownership" / f"{t}_axis_owner.npz"
        owner = np.load(path)["axis"]
        known = owner >= 0
        owner[known] = m[owner[known]]
        np.savez_compressed(path, axis=owner)
    write_json(
        Path(work) / "continuity_association.json",
        dict(
            threshold=threshold,
            candidates=len(candidates),
            accepted=accepted,
            groups={
                t: {str(int(k)): np.flatnonzero(m == k).tolist() for k in np.unique(m)}
                for t, m in mapping.items()
            },
            foreground_pixels_changed=0,
            semantic_pixels_changed=0,
            scope="Period-local root ownership; not a persistent cross-period track identifier.",
        ),
    )
    return accepted
