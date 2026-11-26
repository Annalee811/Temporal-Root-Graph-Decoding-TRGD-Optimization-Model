"""Graph nodes, 28-dimensional features, 8-channel frames and candidate edges."""

import os, json, pickle, shutil
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from PIL import Image
from .nodes import partition
from ..common import ROOT, write_json


def immutable_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def normalization():
    """Read feature scaling statistics associated with the supplied graph weights."""
    return dict(np.load(ROOT / "weights/normalization.npz"))


def cues(mask):
    """Compute endpoint, junction, degree and distance features from root support."""
    sk = skeletonize(mask)
    degree = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sk
    end = sk & (degree == 1)
    jun = sk & (degree >= 3)
    d, near = (
        ndi.distance_transform_edt(~jun, return_indices=True)
        if jun.any()
        else (np.full(mask.shape, 1000.0), np.zeros((2, *mask.shape), int))
    )
    ec = (
        np.exp(-ndi.distance_transform_edt(~end) ** 2 / 128).astype(np.float32)
        if end.any()
        else np.zeros(mask.shape, np.float32)
    )
    return (sk, degree, ec, np.exp(-d * d / 128).astype(np.float32), d, near)


def build(position, frames, segmentation, classification, out):
    rows = frames
    periods = [r["period"] for r in rows]
    os.environ["ROOTGRAPH_WORK"] = str(out)
    os.environ["ROOTGRAPH_PERIODS"] = ",".join(periods)
    from .core.topology import build as topology

    nrm = normalization()
    raws = []
    stats = []
    geo = []
    centers = []
    phases = []
    natives = []
    jflags = []
    owners = {}
    frames = []
    topos = {}
    offset = 0
    ngoffset = 0
    prev = None
    for ti, r in enumerate(rows):
        t = r["period"]
        rgbpath = r["path"]
        rgb = np.array(Image.open(rgbpath).convert("RGB")).astype(np.float32) / 255
        p = np.load(segmentation / (t + "_probability.npz"))["probability"]
        cl = np.array(Image.open(classification / "evidence" / (t + "_anchor.png")))
        mask = np.array(Image.open(segmentation / (t + "_mask.png"))) > 0
        assert np.array_equal(cl > 0, mask)
        if not mask.any():
            raise ValueError(f"Graph decoding requires nonempty root support: {position}/{t}")
        pr = np.load(classification / "evidence" / (t + "_latent.npz"))["probability"].astype(
            np.float32
        )
        h, w = mask.shape
        pts, ng, jun, ow, sk = partition(mask)
        N = len(pts)
        c = np.array([v.mean(0) for v in pts])
        owner = ow.copy()
        owner[mask] += offset
        owners[t] = owner
        topos[t] = topology(mask)
        cs, degree, ec, jc, jd, jnear = cues(mask)
        width = ndi.distance_transform_edt(mask).astype(np.float32)
        pdist = (
            np.zeros(mask.shape, np.float32)
            if prev is None
            else ndi.distance_transform_edt(~prev[1]).astype(np.float32)
        )
        delta = np.zeros_like(rgb) if prev is None else rgb - prev[0]
        pfexp = pr.transpose(1, 2, 0)
        ff = np.dstack([rgb, p, mask, width / 8, ec, jc])
        frames.append(
            np.stack(
                [
                    np.array(
                        Image.fromarray(ff[:, :, k].astype(np.float32)).resize(
                            (int(np.ceil(w / 8)), int(np.ceil(h / 8))), Image.Resampling.BILINEAR
                        )
                    )
                    for k in range(8)
                ]
            ).astype(np.float16)
        )
        valid = ow >= 0
        lab = ow[valid]
        count = np.bincount(lab, minlength=N).clip(1)
        pixmeans = lambda v: np.bincount(lab, weights=v[valid], minlength=N) / count
        meanrgb = np.stack([pixmeans(rgb[:, :, j]) for j in range(3)], 1)
        stdrgb = np.sqrt(
            np.maximum(np.stack([pixmeans(rgb[:, :, j] ** 2) for j in range(3)], 1) - meanrgb**2, 0)
        )
        diff = np.stack([pixmeans(delta[:, :, j]) for j in range(3)], 1)
        pm = np.stack([pixmeans(pfexp[:, :, j]) for j in range(3)], 1)
        ps = np.sqrt(
            np.maximum(np.stack([pixmeans(pfexp[:, :, j] ** 2) for j in range(3)], 1) - pm**2, 0)
        )
        ent = -(pm * np.log(pm.clip(1e-06))).sum(1)
        chord = np.array([np.linalg.norm(v[-1] - v[0]) for v in pts])
        arc = np.array([np.linalg.norm(np.diff(v, axis=0), axis=1).sum() for v in pts])
        tangent = np.array([(v[-1] - v[0]) / max(np.linalg.norm(v[-1] - v[0]), 1e-08) for v in pts])
        one = np.tile(np.eye(4)[int(t[1:]) - 1], (N, 1))
        raw = np.c_[
            c[:, 0] / w,
            c[:, 1] / h,
            chord / 12,
            arc / 16,
            tangent,
            pixmeans(width) / 10,
            pixmeans(pdist) / 32,
            meanrgb,
            stdrgb,
            diff,
            one,
        ].astype(np.float32)
        cc = c.round().astype(int)
        yy, xx = (cc[:, 1], cc[:, 0])
        near_degree = degree[tuple(jnear)][yy, xx].astype(np.float32) / 4
        near_degree *= jd[yy, xx] <= 15
        ge = np.c_[
            near_degree,
            np.exp(-jd[yy, xx] ** 2 / 72) * (jd[yy, xx] <= 15),
            ec[yy, xx],
            np.minimum(pdist[yy, xx] / 32, 1),
        ].astype(np.float32)
        raws.append(raw)
        stats.append(np.c_[pm, ps, ent].astype(np.float32))
        geo.append(ge)
        centers.append(c)
        phases.extend([ti] * N)
        natives.extend(ng + ngoffset)
        jflags.extend(jun)
        offset += N
        ngoffset += int(ng.max()) + 1
        prev = (rgb, mask, ec)
        (out / "base/foreground_masks").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            segmentation / (t + "_mask.png"), out / "base/foreground_masks" / f"{t}_root_mask.png"
        )
        (out / "base/data/upper").mkdir(parents=True, exist_ok=True)
        immutable_copy(rgbpath, out / "base/data/upper" / f"{t}_RGB.png")
        for sub in ["base/prior/full", "local/full"]:
            (out / sub).mkdir(parents=True, exist_ok=True)
            Image.fromarray(cl).save(out / sub / (t + "_classes.png"))
    raw = np.concatenate(raws)
    features = np.c_[raw, np.concatenate(stats)].astype(np.float32)
    ge = np.concatenate(geo)
    c = np.concatenate(centers)
    phase = np.array(phases, np.int64)
    native = np.array(natives)
    pairs = set()
    for ti in range(len(periods)):
        ids = np.flatnonzero(phase == ti)
        tree = cKDTree(c[ids])
        dd, ix = tree.query(c[ids], k=min(9, len(ids)), distance_upper_bound=32)
        for ii, near in enumerate(ix):
            for jj in near:
                if jj >= len(ids) or jj == ii:
                    continue
                a, b = sorted([int(ids[ii]), int(ids[jj])])
                pairs.add((a, b))
        for tj in range(ti):
            old = np.flatnonzero(phase == tj)
            dd, ix = cKDTree(c[old]).query(c[ids], k=min(4, len(old)), distance_upper_bound=32)
            if ix.ndim == 1:
                ix = ix[:, None]
            for ii, near in enumerate(ix):
                for jj in near:
                    if jj < len(old):
                        pairs.add((int(old[jj]), int(ids[ii])))
    pairs = np.array(sorted(pairs), np.int64)
    a, b = pairs.T
    delta = c[b] - c[a]
    dist = np.linalg.norm(delta, axis=1)
    actual = np.array([int(periods[v][1:]) for v in phase])
    attrs = np.c_[
        dist / 32,
        delta / 32,
        np.abs((raw[a, 4:6] * raw[b, 4:6]).sum(1)),
        np.abs(actual[b] - actual[a]),
        (native[a] == native[b]) & (phase[a] == phase[b]),
        np.abs(raw[a, 6] - raw[b, 6]),
        np.minimum(dist, 100) / 100,
    ].astype(np.float32)
    dest = out / "local/data/graph"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest / "graph.npz",
        x=((features - nrm["mean"]) / nrm["std"]).astype(np.float32),
        pairs=pairs,
        attrs=attrs,
        phase=phase,
        centers=c.astype(np.float32),
    )
    np.savez_compressed(
        dest / "extra.npz",
        geometry=((ge - nrm["geometry_mean"]) / nrm["geometry_std"]).astype(np.float32),
    )
    np.savez_compressed(dest / "frames.npz", frames=np.stack(frames))
    np.savez_compressed(dest / "ownership.npz", **owners)
    np.savez_compressed(out / "raw_graph.npz", features=raw)
    import pickle

    (out / "joint/data").mkdir(parents=True, exist_ok=True)
    with open(out / "joint/data/topology.pkl", "wb") as f:
        pickle.dump(dict(topos=topos, groups=[], arms={}), f)
    shutil.copy2(ROOT / "weights/trgd_optimizer.pt", out / "joint/joint_best.pt")
    write_json(
        out / "graph_metadata.json",
        dict(
            position=position,
            periods=periods,
            native_width=w,
            native_height=h,
            graph_nodes=len(c),
            graph_edges=len(pairs),
        ),
    )
    return dict(position=position, periods=periods, native_width=w, native_height=h)
