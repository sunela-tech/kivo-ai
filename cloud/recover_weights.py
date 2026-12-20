"""Rebuild a Pro model's installed weights from the graphs INKOS Cloud serves.

  CLOUDFLARE_API_TOKEN=... CLOUDFLARE_ACCOUNT_ID=... python cloud/recover_weights.py inkos1_pro [inkos1_1_pro ...]
  python cloud/recover_weights.py --from DIR inkos1_pro      graphs already downloaded to DIR/<id>/

The Pro weights (models/<id>/weights.pt, over 100 MB each) are not in the
repository, so the copy in the WEIGHTS KV namespace (written by
upload_files.py) may be the only one left. This downloads it, turns the
three ONNX graphs back into a PyTorch state dict, checks it against the
graphs (cloud/pro_onnx.py's check), and installs models/<id>/weights.pt and
manifest.json with the training record the graphs were exported with.
`python -m inkos train` then continues from them (the optimiser starts cold).

pro_onnx.py stores weights as float16, and so does `inkos export`, so the
rebuilt weights.pt holds the same numbers as the original; the script
reports whether it is byte-identical (the manifest keeps its sha256).

How the graphs are read: the model is built from its config with a
different random value in every tensor and exported with the same wrappers.
Each initializer of that export is identified with a parameter (as is,
transposed by constant folding, or reshaped as GroupNorm's [C,1,1] scale
and shift) and with the nodes that read it. Readers do not depend on the
weights, so the deployed initializer with the same readers holds that
parameter's trained value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pro_onnx as PO  # noqa: E402
from inkos import __version__, paths  # noqa: E402
from inkos.config import load_config, model_fingerprint  # noqa: E402
from inkos.engine import build_model  # noqa: E402
from inkos.export import MANIFEST_FORMAT  # noqa: E402
from inkos.models import inkos1_pro as P  # noqa: E402
from inkos.models.inkos1_pro import PAD_ID  # noqa: E402

GRAPHS = ("text", "step", "refiner")


# ---------------------------------------------------------------------------
# download

def download(mid: str, out: Path):
    token, account = os.environ.get("CLOUDFLARE_API_TOKEN"), os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    if not token or not account:
        raise SystemExit("set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID, or pass --from DIR")
    ns = re.search(r'"binding"\s*:\s*"WEIGHTS"\s*,\s*"id"\s*:\s*"([0-9a-f]+)"', (HERE / "wrangler.jsonc").read_text()).group(1)
    base = f"https://api.cloudflare.com/client/v4/accounts/{account}/storage/kv/namespaces/{ns}"

    def get(path: str) -> bytes:
        req = urllib.request.Request(base + path, headers={"authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    def value(key: str) -> bytes:
        return get("/values/" + urllib.parse.quote(key, safe=""))

    d = out / mid
    d.mkdir(parents=True, exist_ok=True)
    man = json.loads(value(f"weights/{mid}/manifest.json"))
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    for f in man["files"]:
        key = f"weights/{mid}/{f['name']}"
        meta = json.loads(get("/metadata/" + urllib.parse.quote(key, safe=""))).get("result") or {}
        parts = int(meta.get("parts") or 1)                      # see upload_files.py: <key>, <key>#1 ...
        data = b"".join([value(key)] + [value(f"{key}#{k}") for k in range(1, parts)])
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise SystemExit(f"{key}: downloaded bytes do not match the manifest's sha256")
        (d / f["name"]).write_bytes(data)
        print(f"  downloaded {key} ({len(data) / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# graphs -> state dict

def _export(model, out: Path):
    """The same three graphs as pro_onnx.export_graphs, without float16 storage."""
    pc = model.cfg
    R, C, L = pc.base_resolution, pc.planes, pc.max_prompt + 1
    ids = torch.full((2, L), PAD_ID, dtype=torch.long)
    ids[:, 0] = 96
    ids[0, 1:12] = torch.arange(40, 51)
    frames = int(getattr(pc, "frames", 0) or 0)
    x = torch.randn(1, C, frames, R, R) if frames else torch.randn(1, C, R, R)
    one = torch.ones(1)
    kw = dict(opset_version=PO.OPSET, do_constant_folding=True, dynamo=False)
    original = P._Attention.forward
    P._Attention.forward = PO._plain_attention
    try:
        with torch.no_grad():
            text, mask, pooled = PO.TextGraph(model)(ids)
            torch.onnx.export(PO.TextGraph(model), (ids,), out / "text.onnx", input_names=["ids"],
                              output_names=["text", "mask", "pooled"], **kw)
            torch.onnx.export(PO.StepGraph(model), (x, torch.zeros_like(x), one, one * 0.9, one * 3, text, mask, pooled),
                              out / "step.onnx",
                              input_names=["x", "self_cond", "t", "ratio", "guidance", "text", "mask", "pooled"],
                              output_names=["x_next", "x0"], **kw)
        with torch.no_grad():
            torch.onnx.export(PO.RefinerGraph(model), (torch.ones(1, C, 64, 64),), out / "refiner.onnx",
                              input_names=["x"], output_names=["logits"],
                              dynamic_axes={"x": {2: "h", 3: "w"}, "logits": {2: "h2", 3: "w2"}}, **kw)
    finally:
        P._Attention.forward = original


def _readers(graph) -> dict[str, tuple]:
    out = defaultdict(list)
    for n in graph.node:
        for k, i in enumerate(n.input):
            out[i].append((n.name, n.op_type, k))
    return {k: tuple(sorted(v)) for k, v in out.items()}


def graphs_to_state(mid: str, gdir: Path) -> dict:
    import onnx
    from onnx import numpy_helper

    model = build_model(load_config(mid)).eval()
    sd = model.state_dict()
    gen = torch.Generator().manual_seed(123)
    probe = {k: (torch.randn(v.shape, generator=gen) * 0.05 if v.is_floating_point() else v.clone()) for k, v in sd.items()}
    model.load_state_dict(probe)
    floats = [k for k, v in probe.items() if v.is_floating_point()]
    arrays = {k: probe[k].numpy() for k in floats}

    def which(a: np.ndarray):
        for k, v in arrays.items():
            if v.shape == a.shape and np.array_equal(a, v):
                return k, None
            if v.ndim == 2 and v.T.shape == a.shape and np.array_equal(a, v.T):
                return k, "T"
            if v.size == a.size and v.shape != a.shape and np.array_equal(a.reshape(-1), v.reshape(-1)):
                return k, "reshape"
        return None, None

    got: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as td:
        _export(model, Path(td))
        for g in GRAPHS:
            fg = onnx.load(str(Path(td) / f"{g}.onnx")).graph
            dg = onnx.load(str(gdir / f"{g}.onnx")).graph
            fr, dr = _readers(fg), _readers(dg)
            dinit = {i.name: i for i in dg.initializer}
            deployed = {}                      # readers -> value; float16 weights are read through a Cast to the old name
            for n in dg.node:
                if n.op_type == "Cast" and n.input[0].endswith("__f16"):
                    deployed[dr.get(n.output[0], ())] = numpy_helper.to_array(dinit[n.input[0]]).astype(np.float32)
            for i in dg.initializer:
                if not i.name.endswith("__f16"):
                    deployed[dr.get(i.name, ())] = numpy_helper.to_array(i).astype(np.float32)
            for init in fg.initializer:
                a = numpy_helper.to_array(init)
                if a.dtype != np.float32:
                    continue
                k, how = which(a)
                if k is None:
                    continue                   # a constant of the graph, not a parameter
                key = fr.get(init.name, ())
                if key not in deployed:
                    raise SystemExit(f"{mid} {g}.onnx: nothing in the deployed graph is read like {init.name} ({k})")
                v = deployed[key]
                got[k] = (v.T if how == "T" else v).reshape(sd[k].shape)
    missing = [k for k in floats if k not in got]
    if missing:
        raise SystemExit(f"{mid}: {len(missing)} tensors are not in the graphs, e.g. {missing[:5]}")
    return {k: (torch.from_numpy(np.ascontiguousarray(got[k])).to(v.dtype) if k in got else v) for k, v in sd.items()}


# ---------------------------------------------------------------------------

def install(mid: str, gdir: Path, state: dict) -> dict:
    cfg = load_config(mid)
    dep = json.loads((gdir / "manifest.json").read_text())
    if dep["fingerprint"] != model_fingerprint(cfg):
        raise SystemExit(f"{mid}: the deployed graphs were made with a different configs/{mid}.yaml")
    out = paths.model_dir(mid)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "weights.pt.tmp"
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    os.replace(tmp, out / "weights.pt")
    man = {"format": MANIFEST_FORMAT, "model": mid, "name": cfg.name, "architecture": cfg.architecture,
           "fingerprint": dep["fingerprint"], "config": cfg.plain(), "params": int(dep["params"]), "dtype": "float16",
           "file": "weights.pt", "bytes": (out / "weights.pt").stat().st_size, "sha256": digest,
           "training": dep["training"], "source_checkpoint": "recovered from the INKOS Cloud graphs (cloud/recover_weights.py)",
           "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "inkos_version": __version__, "torch_version": torch.__version__}
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    return {"identical_to_original": digest == dep.get("sha256_pt"), "samples_seen": dep["training"].get("samples_seen")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--from", dest="src", help="graphs already downloaded to DIR/<id>/")
    a = ap.parse_args()
    for mid in a.models:
        with tempfile.TemporaryDirectory() as td:
            base = Path(a.src) if a.src else Path(td)
            if not a.src:
                download(mid, base)
            gdir = base / mid
            state = graphs_to_state(mid, gdir)
            model = build_model(load_config(mid)).eval()
            model.load_state_dict(state)
            PO.load_model, PO.OUT = (lambda m, model=model: (model, None, None)), base
            report = PO.check(mid, steps=2)
            if report["picture_agreement"] < 0.999 or report["x0_max_abs"] > 1e-3:
                raise SystemExit(f"{mid}: the rebuilt weights do not reproduce the graphs: {report}")
            print(mid, json.dumps({**install(mid, gdir, state), "check": report}))


if __name__ == "__main__":
    main()
