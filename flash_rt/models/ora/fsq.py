"""Ora FSQ action decoder: 5 action tokens -> normalized [5, 20] chunk (FP32, the official codec's operations).

code_i = token_i - action offset; FSQ digits (levels 8,8,8,8; radix 512,64,8,1) shifted by -3.5 -> out_proj (4 -> 512)
-> decoder: [frame queries (5) | latents + latent position embeddings (5)] through 4 pre-norm blocks
(nn.MultiheadAttention 8 heads, GELU (erf) MLP 512 -> 2048 -> 512), final LayerNorm, Linear(512 -> 20) on the 5
query rows -> per arm: motion 4 tanh(y / 4), inverse mu-law (mu 30, limit 4); gripper sigmoid.
The same torch modules as the official codec, so the same kernels and bits; one CUDA graph per decode.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def drop_blas_workspaces():
    """Right before a CUDA graph is captured of torch operations that run on cuBLAS (nn.Linear, addmm). Where
    PyTorch hands cuBLAS a workspace from its allocator it keeps one per stream -- its streams are a pool of 32, so
    a capture's stream is an earlier capture's too -- and frees it when a graph captured on that stream is
    destroyed. A graph captured on a stream that has one already (a run before the capture made it, in ordinary
    memory) keeps that address: once it is freed and another tensor's, every replay writes its scratch there. With
    none left, the capture allocates the workspace itself, in the graph's own pool, which is the graph's for as
    long as it lives."""
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()


class _Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        n = self.norm_attention(x)
        x = x + self.attention(n, n, n, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class FsqDecoder(nn.Module):
    def __init__(self, ckpt_path, action_offset: int, device="cuda"):
        super().__init__()
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        a = ck["arguments"]
        if a["architecture"] != "h32_conv_fsq" or a["fsq_groups"] != 1 or a["factored_gripper"] \
                or a["tangent_rotation"]:
            raise ValueError(f"FSQ codec {a['architecture']} / options not supported")
        W, self.L = int(a["width"]), int(a["latent_positions"])
        self.H, self.mu, self.clip = int(a["chunk_length"]), float(a["mu_law"]), float(a["clip_value"])
        self.levels = tuple(a["fsq_levels"])
        sd = ck["model"]
        self.radix = sd["quantizer.radix"].clone()
        self.half_span = sd["quantizer.half_span"].clone()
        self.out_proj = nn.Linear(len(self.levels), W)
        self.latent_positions_embed = nn.Parameter(torch.zeros(self.L, W))
        self.frame_queries = nn.Parameter(torch.zeros(self.H, W))
        self.blocks = nn.ModuleList(_Block(W, int(a["heads"])) for _ in range(int(a["decoder_depth"])))
        self.norm = nn.LayerNorm(W)
        self.output = nn.Linear(W, 20)
        own = {"out_proj.weight": sd["quantizer.out_proj.weight"], "out_proj.bias": sd["quantizer.out_proj.bias"]}
        own.update({k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")})
        self.load_state_dict(own, strict=True)
        self.action_offset = action_offset
        self.dev = torch.device(device)
        self.to(self.dev).eval()
        self.radix, self.half_span = self.radix.to(self.dev), self.half_span.to(self.dev)
        self.levels_t = torch.tensor(self.levels, device=self.dev)
        self.tokens = torch.zeros(self.L, dtype=torch.int64, device=self.dev)   # input: action token ids
        self.chunk = torch.zeros(self.H, 20, dtype=torch.float32, device=self.dev)
        self.graph = None

    @torch.no_grad()
    def _decode(self):
        code = (self.tokens - self.action_offset).view(1, self.L, 1)
        digits = (code.unsqueeze(-1) // self.radix) % self.levels_t
        feat = self.out_proj((digits.float() - self.half_span).flatten(-2))          # [1, L, W]
        x = torch.cat((self.frame_queries.expand(1, -1, -1), feat + self.latent_positions_embed), 1)
        for b in self.blocks:
            x = b(x)
        y = self.output(self.norm(x[:, : self.H]))                                    # [1, H, 20]
        arms = y.reshape(1, self.H, 2, 10)
        motion = 4.0 * torch.tanh(arms[..., :9] / 4.0)
        grip = arms[..., 9:].sigmoid()
        scaled = motion.abs() / self.clip
        motion = torch.sign(motion) * torch.expm1(scaled * math.log1p(self.mu)) / self.mu * self.clip
        self.chunk.copy_(torch.cat((motion, grip), -1).reshape(self.H, 20))

    @torch.no_grad()
    def capture(self, stream=None):
        s = stream or torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._decode()
            g = torch.cuda.CUDAGraph()
            drop_blas_workspaces()
            with torch.cuda.graph(g, stream=s):
                self._decode()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = g

    def decode(self):
        """self.tokens (device int64 [5]) -> self.chunk (device FP32 [5, 20], normalized) on the current stream."""
        if self.graph is None:
            self._decode()
        else:
            self.graph.replay()
        return self.chunk
