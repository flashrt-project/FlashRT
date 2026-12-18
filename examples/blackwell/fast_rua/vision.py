"""Keep a bounded, pressure-sensitive set of SAM3 blocks resident on the 5090."""

import os
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(os.environ["RUA_HARNESS"]) / "services"))
import sam3_server as server


class Block:
    """The single SAM3 GPU thread owns both residency and execution."""

    def __init__(self, module):
        self.host = [
            (p, p.detach().cpu().pin_memory()) for p in module.parameters() if p.numel() > 1000
        ]
        self.bytes = sum(t.nbytes for _, t in self.host)
        self.resident = False
        self.original = module.forward
        self.evict()
        module.forward = self.run

    def evict(self):
        for p, t in self.host:
            p.data = t
        self.resident = False

    def load(self):
        for p, t in self.host:
            p.data = t.to("cuda", non_blocking=True)

    def run(self, *args, **kwargs):
        if self.resident:
            return self.original(*args, **kwargs)
        try:
            self.load()
            return self.original(*args, **kwargs)
        finally:
            self.evict()


class ElasticEngine(server.Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blocks = [Block(block) for block in self.tap.trunk.blocks]
        for group in self.model.backbone.language_backbone.modules():
            if isinstance(group, nn.ModuleList) and len(group) >= 8:
                self.blocks.extend(Block(block) for block in group)
                break
        self.kept = 0
        torch.cuda.empty_cache()

    def trim(self, slack_mb):
        # Called on the service GPU thread at the end of each image/segment request.
        # Shrink first, grow by at most one block per request with hysteresis.
        free = torch.cuda.mem_get_info()[0] // 2**20
        before = self.kept
        if free < 512:
            for block in self.blocks[: self.kept]:
                block.evict()
            self.kept = 0
        super().trim(0 if free < 512 else min(slack_mb, 48) if free < 850 else slack_mb)
        if free > 980 and self.kept < min(len(self.blocks), 4):
            block = self.blocks[self.kept]
            if free - block.bytes / 2**20 > 880:
                try:
                    block.load()
                    block.resident = True
                    self.kept += 1
                except torch.cuda.OutOfMemoryError:
                    block.evict()
                    torch.cuda.empty_cache()
        if before != self.kept:
            print("SAM3 residency", before, self.kept, "free MiB", free, flush=True)


if __name__ == "__main__":
    server.Engine = ElasticEngine
    raise SystemExit(server.main())
