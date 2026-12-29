"""Fit the compact FFNs of Pi0.5 Lite with actual SM110 or SM120 operands.

Use the paired --frames and --rows files and metrics.json from fit_pi05_selector.py.
Each frame carries the demonstration manifest digest, its episode ID and
the validation flag shared with the selector. The camera images, prompt
tokens and per-row importance weights stay in their original order.

The output is a weights_only-compatible store. It contains a checkpoint
digest, the selector and retained FFN indices, the exact packed Down weights
selected on held-out calibration frames, and the fit metrics. --pruned-out
keeps only the same channel choices as a no-refit control. No examples or
actions are packaged. Both files support 'rows', 'body' and 'a' at load time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.frontends.torch import _pi05_fused_lite_weights as weights
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as A


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for buf in iter(lambda: file.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def save(path, data):
    """Never replace a finished calibration or expose partial writes."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            if path.suffix == ".json":
                f.write((json.dumps(data, allow_nan=False, indent=2) + "\n").encode())
            else:
                torch.save(data, f)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
        finally:
            os.unlink(f.name)
    print("SAVED", path, digest(path), flush=True)


def split(frames):
    """Keep every demonstration on the same side of the selector and FFN split."""
    manifests = {item.get("demo_manifest_sha256") for item in frames}
    if not frames or len(manifests) != 1 or not frames[0].get("demo_manifest_sha256"):
        raise ValueError("missing or mixed demonstration manifests")
    train, valid = [], []
    episodes, pictures = {}, {}
    for i, item in enumerate(frames):
        image = item["pictures"]
        ids = item["ids"]
        if image.dtype != torch.uint8 or image.shape != (P.VIEWS, P.SIDE, P.SIDE, 3):
            raise ValueError("expected two uint8 RGB pictures per frame")
        if (ids.ndim != 1 or not 1 <= ids.numel() <= P.MAX_TOKENS
                or ids.dtype not in (torch.int64, torch.int32, torch.uint32) or ids.long().min() < 0):
            raise ValueError("expected 1..200 nonnegative integer prompt tokens")
        if "importance" in item:
            s = item["importance"]
            if (s.ndim != 1 or s.numel() not in (P.IMAGE_TOKENS, P.IMAGE_TOKENS + len(ids))
                    or s.min() < 0 or not torch.isfinite(s).all()):
                raise ValueError("invalid original-position row importance")
        held, episode = item.get("demo_validation"), item.get("demo_episode")
        if type(held) is not bool or type(episode) is not int:
            raise ValueError("missing demonstration split")
        if episodes.setdefault(episode, held) != held:
            raise ValueError("one episode appears in both demonstration splits")
        key = hashlib.sha256(image.contiguous().numpy()).digest()
        if pictures.setdefault(key, held) != held:
            raise ValueError("expected disjoint training and validation images")
        (valid if held else train).append(i)
    if not train or not valid:
        raise ValueError("expected both training and validation demonstrations")
    return train, valid


def channel_indices(hidden, down, keep, *, group=16, importance=None):
    """Rank groups by the weighted energy of their projected contribution.

    tr((H_g' D H_g) (W_g' W_g)) includes all within-group cross terms. A
    group of 16 preserves the FP4 scale boundaries on mildly pruned layers.
    At the last FFN we can select individual channels before regrouping them.
    """
    rows, width = hidden.shape
    if (down.ndim != 2 or down.size(1) != width or not 0 < keep <= width
            or group < 1 or width % group or keep % group):
        raise ValueError("invalid input, output or group width")
    x = hidden if importance is None else hidden * importance.sqrt().reshape(rows, 1)
    if group == 1:
        scores = x.square().sum(0) * down.square().sum(0)
    else:
        def gram(a):
            chunks = a.reshape(-1, width // group, group).transpose(0, 1)
            return torch.bmm(chunks.transpose(1, 2), chunks)
        scores = (gram(x) * gram(down)).sum(dim=(1, 2))
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite channel sensitivities")
    best = torch.argsort(scores, descending=True, stable=True)[:keep // group].sort().values
    return (best[:, None] * group + torch.arange(group, device=best.device)).flatten()


class Ridge:
    """Factor the smaller of X'X and XX' for a ridge toward W0.

    The target is Y = X W' in [samples, outputs] order. The returned W has
    checkpoint orientation [outputs, inputs]. Damping is in multiples of the
    mean diagonal of X'X, independent of sample count.
    """

    def __init__(self, x, y, w0, importance=None):
        if (x.ndim != 2 or w0.ndim != 2 or y.shape != (x.size(0), w0.size(0))
                or w0.size(1) != x.size(1) or not x.numel()):
            raise ValueError("mismatched regression matrices")
        error = y - F.linear(x, w0)
        if importance is not None:
            scale = importance.sqrt().reshape(len(x), 1)
            x, error = x * scale, error * scale
        self.dual = len(x) < x.size(1)
        self.w0 = w0
        self.x = x if self.dual else None
        self.gram = x @ x.T if self.dual else x.T @ x
        self.rhs = error if self.dual else x.T @ error
        self.unit = self.gram.trace() / x.size(1)

    def solve(self, damping):
        if damping <= 0 or not math.isfinite(damping):
            raise ValueError("positive finite damping required")
        if self.unit == 0:
            return self.w0
        g = self.gram.clone()
        g.diagonal().add_(self.unit * damping)
        delta = torch.cholesky_solve(self.rhs, torch.linalg.cholesky(g))
        if self.dual:
            delta = self.x.T @ delta
        return (self.w0 + delta.T).contiguous()


def operand(data, rows, width, selected=None):
    """Decode packed FFN inputs, not weights. Shape follows place_in_input."""
    tiles = -(-rows // P.TILE)
    u = data[:P._operand(tiles, width)].view(width // 128, tiles, 2, 576)
    c = u[..., :512].reshape(width // 128, tiles, 2, 2, 16, 16).permute(1, 4, 0, 2, 3, 5).reshape(-1, width // 2)
    s = u[..., 512:].reshape(width // 128, tiles, 2, 16, 4).permute(1, 3, 0, 2, 4).reshape(-1, width // 16)
    selected = slice(0, rows) if selected is None else selected
    return weights._decode(c[selected], s[selected])


def residual(data, rows, width=P.L_WIDTH):
    """Recover true-scale FP32 rows from the stored FP16 eighths."""
    tiles = -(-rows // P.TILE)
    x = data[:tiles * 16 * width * 2].view(torch.float16).view(width // 16, tiles, 8, 4, 2, 2, 2)
    return x.permute(1, 4, 2, 0, 5, 3, 6).reshape(-1, width)[:rows].float() * 8


def dense_target(x, layer):
    """FP32 full FFN on the very same post-attention residuals as the student."""
    def ffn(rows):
        z = rows * layer["norm2"] * fused._rms_scale(rows)
        h = fused._gelu(F.linear(z, layer["gate"])) * F.linear(z, layer["up"])
        return F.linear(h, layer["down"])
    return torch.cat([ffn(block) for block in x.split(512)])


def row_weights(frame, kept, rows, device):
    if "importance" not in frame:
        return torch.ones(rows, dtype=torch.float32, device=device)
    w = frame["importance"].to(device=device, dtype=torch.float32)
    if len(w) == P.IMAGE_TOKENS:
        w = torch.cat([w, w.mean().expand(rows - sum(A.KEEP))])
    w = w[kept[:rows].long()]
    # A nonzero floor keeps text rows, quiet frames and motion reversals in
    # the objective. Cap the influence of one very large saliency value.
    return 0.25 + 0.75 * (w / w.mean().clamp_min(1.0e-20)).clamp_max(8.0)


class _Prefix(weights.Weights):
    """Only the products needed for calibration. FFNs are packed as we go."""

    def _expert_model(self, checkpoint, grid):
        return {}

    def _language_layer(self, layer, index=None):
        layer = self._store.attention_layer(layer, index)
        return {"qkv": self._wide(torch.cat([layer[c] for c in "qkv"])), "o": self._wide(layer["o"]),
                "up": (0, 1.), "down": (0, 1.), "norm1": layer["norm1"], "norm2": layer["norm2"]}


class Replay:
    """Layer-wise replay on real kernels, with temporary state for each frame.

    The current stream serializes calls while fitting. Each observation keeps
    its own residual, packed operand, sums and compact RoPE table. Scratch
    storage, including split-K partials, is shared across observations.
    """

    persistent = ("l_residual", "l_operand", "l_ffn_squares", "l_attention_squares", "l_turns", "v_kept")

    def __init__(self, checkpoint, store, frames, fit, held, options):
        self.device = checkpoint.device
        self.stream = torch.cuda.current_stream(self.device).cuda_stream
        torch.empty(1, device=self.device)  # establish a CUDA context before resolving handles
        self.kernels = A.load_kernels()
        self.prefix = _Prefix(checkpoint, (), store)
        chosen = fit[:options.gain_frames]
        self.gains = weights.measure(checkpoint, [(frames[i]["pictures"], frames[i]["ids"]) for i in chosen], store)
        self.w = self.prefix.arguments(self.gains)
        self.workspace = {k: torch.zeros(size, dtype=torch.uint8, device=self.device) for k, size in A.BUFFERS.items()}
        self.b = {key: x.data_ptr() for key, x in self.workspace.items()}
        self.tables, self.states = {}, []
        self.frames = frames
        self.counts = []
        self.fit, self.held = fit, held
        self._start(options.max_rows, options.seed)

    def tables_for(self, length, stage):
        key = (length, stage)
        if key not in self.tables:
            layout = A.Layout(length, stage)
            tensors = weights.prompt_tables(layout, self.device)
            self.tables[key] = (layout, {k: x.data_ptr() for k, x in tensors.items()}, tensors)
        return self.tables[key][:2]

    def launch(self, layout, kinds=None):
        def add(name, after, *, grid=None, **kwargs):
            if kinds and name not in kinds:
                return
            self.kernels[name].launch(self.stream, grid=grid or layout.grids.get(name), **kwargs)
        return add

    def _start(self, max_rows, seed):
        if max_rows < len(self.frames):
            raise ValueError("--max-rows should allow at least one row per frame")
        generator = torch.Generator().manual_seed(seed)
        data = self.workspace["inputs"]
        per_frame = max_rows // len(self.frames)
        for frame in self.frames:
            length = len(frame["ids"])
            if frame["ids"].long().max() >= self.prefix.vocabulary:
                raise ValueError("prompt id exceeds vocabulary")
            layout, prompt = self.tables_for(length, "a")
            for image in range(P.VIEWS):
                at = P._OFFSETS[image]
                data[at:at + P.PICTURE_BYTES].copy_(frame["pictures"][image].flatten())
            data[P.TOKENS_AT:P.TOKENS_AT + 4 * length].view(torch.int32).copy_(frame["ids"].int())
            own = {name: torch.zeros_like(self.workspace[name]) for name in self.persistent}
            addr = {**self.b, **{k: x.data_ptr() for k, x in own.items()}}
            P._ends_of_vision(self.launch(layout), addr, self.w, prompt, layout, None, A._project_vision)
            kept = own["v_kept"].view(torch.int32)[:layout.rows]
            ids = torch.randperm(layout.rows, generator=generator)[:per_frame].sort().values.to(self.device)
            importance = row_weights(frame, kept, layout.rows, self.device)
            self.states.append((own, addr, ids, importance[ids]))
            self.counts.append(len(ids))

    def positions(self, sample, *, selected=True):
        """Compact -> teacher row number, including text at its original position."""
        own, _, ids, _ = self.states[sample]
        rows = sum(A.KEEP) + len(self.frames[sample]["ids"])
        positions = own["v_kept"].view(torch.int32)[:rows].long()
        return positions[ids] if selected else positions

    def qkv_input(self, index, sample, *, selected=True):
        """Read *before* attention clears the sums. Undo gain and apply RowNorms.

        Packed l_operand already contains norm1. RowNorms sees the actual
        accumulated squares, stores the reciprocal RMS times 1024 in FP16
        and applies it after the multiply. Here it is folded into the input
        for a linear fit (torch.rsqrt approximates the device rsqrt.approx).
        """
        own, _, ids, _ = self.states[sample]
        rows = sum(A.KEEP) + len(self.frames[sample]["ids"])
        square = own["l_attention_squares"].view(torch.int64)[:rows]
        if selected:
            square = square[ids]
        x = operand(own["l_operand"], rows, P.L_WIDTH, ids if selected else None)
        inv = torch.rsqrt(square.float() / (P.L_WIDTH * 2**20) + P.EPS)
        inv = (inv * 1024).half().float() / 1024
        return x * (inv[:, None] / self.gains["language"][index]["qkv"])

    def o_input(self, index, sample, *, selected=True):
        """Read immediately after this sample's attention, before scratch reuse."""
        rows = sum(A.KEEP) + len(self.frames[sample]["ids"])
        ids = self.states[sample][2] if selected else None
        return operand(self.workspace["l_hidden"], rows, P.L_WIDTH, ids) / self.gains["language"][index]["o"]

    def _ffn(self, index, sample, stage, *, output=False, down=False, shadow=False):
        """Use production dispatch and layouts, selectively replaying substeps."""
        own, addr, ids, _ = self.states[sample]
        layout, prompt = self.tables_for(len(self.frames[sample]["ids"]), stage)
        shape = layout.ffn[index]
        names = {layout.up if shape is None else f"lite_ffn_up_{shape.up[0]}"}
        if shadow:
            # Candidates must all see the same residual. Work in scratch and
            # discard the sums, operand and residual produced by validation.
            for key in self.persistent:
                self.workspace[key].copy_(own[key])
            own, addr = self.workspace, self.b
        if output:
            A._attention_of_language(self.launch(layout), addr, self.w["language"][index], prompt, layout, index, None)
            names.add(layout.output)
        if down:
            names.add(layout.down)
        A._rest_of_language_layer(self.launch(layout, names), addr, self.w["language"], prompt, layout, index, None)
        return own, ids, layout

    def _up(self, index, layer, kept=None):
        g = self.gains["language"][index]
        gate, up = layer["gate"], layer["up"]
        if kept is not None:
            gate, up = gate.index_select(0, kept), up.index_select(0, kept)
        packed, unit = fused.wide_weight(fused._in_turns(gate, up))
        self.w["language"][index]["up"].update(weight=packed.data_ptr(), alpha=unit / g["up"],
                                              alpha_up=unit / g["up"] * g["down"])
        self.up_bytes = packed  # lifetime of the raw pointer

    def _down(self, index, packed, unit):
        gain = unit / self.gains["language"][index]["down"] / 8
        self.w["language"][index]["down"].update(weight=packed.data_ptr(), gain=gain)
        self.down_bytes = packed

    def hidden(self, index, samples, *, stage, output=False):
        width = A.STAGES[stage][index]
        values, inputs = [], []
        for j in samples:
            own, ids, layout = self._ffn(index, j, stage, output=output)
            values.append(operand(self.workspace["l_hidden"], layout.rows, width, ids))
            if output:
                inputs.append(residual(own["l_residual"], layout.rows)[ids])
        h = torch.cat(values).div_(self.gains["language"][index]["down"])
        return h, torch.cat(inputs) if output else None

    def ff_result(self, index, samples, stage):
        out = []
        for j in samples:
            own, ids, layout = self._ffn(index, j, stage, down=True, shadow=True)
            out.append(residual(own["l_residual"], layout.rows)[ids])
        return torch.cat(out)


def fit_layer(replay, index, layer, options):
    samples = replay.fit + replay.held
    n = sum(replay.counts[j] for j in replay.fit)
    importance = torch.cat([replay.states[j][3] for j in samples])
    replay._up(index, layer)
    full, x = replay.hidden(index, samples, stage="rows", output=True)
    width = A.STAGES["a"][index]
    group = 16 if options.group == "auto" and index < 16 else 1 if options.group == "auto" else int(options.group)
    kept = channel_indices(full[:n], layer["down"], width, group=group, importance=importance[:n])
    del full
    if options.target == "fused":
        replay._down(index, *fused.wide_weight(layer["down"]))
        target = replay.ff_result(index, samples, "rows") - x
    else:
        target = dense_target(x, layer)
    if not torch.isfinite(target).all():
        raise ValueError(f"nonfinite layer-{index} target")
    replay._up(index, layer, kept)
    h, _ = replay.hidden(index, replay.fit, stage="a")
    w0 = layer["down"].index_select(1, kept)
    fit = Ridge(h, target[:n], w0, importance[:n]) if options.ridge else None
    del h
    val = target[n:]
    rw = importance[n:, None]
    denom = (rw * val.square()).sum().clamp_min(1.0e-30)
    losses, best, chosen = [], math.inf, None
    for damping in (0.0, *options.ridge):
        candidate = w0 if not damping else fit.solve(damping)
        if not torch.isfinite(candidate).all():
            raise ValueError(f"nonfinite layer-{index} regression")
        packed, unit = fused.wide_weight(candidate)
        replay._down(index, packed, unit)
        y = replay.ff_result(index, replay.held, "a") - x[n:]
        score = float(torch.sqrt((rw * (y - val).square()).sum() / denom))
        if not math.isfinite(score):
            raise ValueError(f"nonfinite L{index} validation error")
        losses.append({"ridge": damping, "relative_error": score})
        if score < best:
            best, chosen = score, (packed, unit, damping)
    packed, unit, damping = chosen
    replay._down(index, packed, unit)
    for j in samples:
        replay._ffn(index, j, "a", down=True)
    entry = {"kept": kept.int().cpu(), "down": packed.cpu(), "unit": unit}
    report = {"layer": index, "width": width, "group": group, "fit_rows": n, "val_rows": len(x) - n,
              "candidates": losses, "chosen": damping, "relative_error": best}
    return entry, report


def selector_inputs(rows_path, frames_path, limit):
    """Reject a stale selector or frame archive before loading the checkpoint."""
    metrics = json.loads(rows_path.with_name("metrics.json").read_bytes())
    hashes = {"frames_sha256": digest(frames_path), "selector_sha256": digest(rows_path)}
    for key, value in hashes.items():
        if metrics.get(key) != value:
            raise ValueError(f"selector {key} mismatch, regenerate the selector and frames together")
    frames = torch.load(frames_path, map_location="cpu", weights_only=True)[:limit]
    train, valid = split(frames)
    if frames[0]["demo_manifest_sha256"] != metrics.get("demo_manifest_sha256"):
        raise ValueError("selector and FFN frames use different demonstration manifests")
    return frames, train, valid, hashes


@torch.no_grad()
def run(args):
    started = time.monotonic()
    frames, train, valid, hashes = selector_inputs(args.rows, args.frames, args.limit)
    ck = args.checkpoint / "model.safetensors" if args.checkpoint.is_dir() else args.checkpoint
    checkpoint = fused.Checkpoint(str(ck), torch.device(args.device))
    store = weights.Store(args.rows, args.device, stage="rows")
    fingerprint = weights.fingerprint(checkpoint)
    report = {**hashes, "checkpoint": fingerprint,
              "source": args.source, "target": args.target, "seed": args.seed, "max_rows": args.max_rows,
              "fit_frames": train, "val_frames": valid, "gain_frames": train[:args.gain_frames], "layers": []}
    report["demo_manifest_sha256"] = frames[0]["demo_manifest_sha256"]
    result = {"format": weights.FORMAT, "checkpoint": fingerprint, "rows": store.rows, "scored_in": A.SCORE_LAYER,
              "quotas": A.KEEP, "attention": store.attention, "ffn": {}}
    print("READY", len(train), len(valid), "checkpoint", fingerprint, flush=True)
    from pi05_lite_fit.runtime import is_thor

    if is_thor(args.use_fa4):
        from pi05_lite_fit.thor import ThorReplay
        replay = ThorReplay(checkpoint, store, frames, train, valid, args, row_weights)
        report.update(backend="thor", use_fa4=args.use_fa4)
    else:
        replay = Replay(checkpoint, store, frames, train, valid, args)
    for i in range(P.LAYERS - 1):
        if (args.out.parent / "STOP").exists():
            raise InterruptedError("calibration stop requested")
        layer = checkpoint.language_layer(i)
        entry, metrics = fit_layer(replay, i, layer, args)
        report["layers"].append(metrics)
        result["ffn"][i] = entry
        print("FIT", round(time.monotonic() - started, 2), json.dumps(metrics),
              "peak_MiB", torch.cuda.max_memory_allocated() >> 20, flush=True)
        del layer
    report["peak_mib"] = torch.cuda.max_memory_allocated() >> 20
    result["fit"] = report
    save(args.out, result)
    if args.pruned_out:
        indices = {i: {"kept": entry["kept"]} for i, entry in result["ffn"].items()}
        save(args.pruned_out, {**result, "ffn": indices, "fit": {**report, "control": "indices_only"}})
    save(args.out.with_suffix(".json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pruned-out", type=Path)
    parser.add_argument("--use-fa4", action="store_true", help="Run the Thor prefix with FA4")
    parser.add_argument("--source", default="cuda", choices=("cuda",))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=192)
    parser.add_argument("--max-rows", type=int, default=16384, help="Total rows across fit and selection frames")
    parser.add_argument("--gain-frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=381136)
    parser.add_argument("--target", choices=("fp32", "fused"), default="fp32")
    parser.add_argument("--group", choices=("auto", "1", "16"), default="auto")
    parser.add_argument("--ridge", nargs="*", type=float, default=[0.03, 0.3, 2.0],
                        help="Positive damping factors tested beside direct pruning. Empty for pruning only.")
    args = parser.parse_args()
    paths = [args.out, args.out.with_suffix(".json")] + ([args.pruned_out] if args.pruned_out else [])
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        parser.error("choose distinct, unused output paths for the stores and metrics")
    if (args.max_rows < 2 or args.gain_frames < 1 or args.limit < 2
            or any(not math.isfinite(d) or d <= 0 for d in args.ridge)):
        parser.error("invalid row, sample or damping parameters")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with torch.cuda.device(args.device):
        if torch.cuda.get_device_capability() not in ((11, 0), (12, 0)):
            parser.error("actual Lite FFN fitting needs SM110 or SM120")
        run(args)


if __name__ == "__main__":
    main()
