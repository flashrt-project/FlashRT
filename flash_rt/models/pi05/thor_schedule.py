"""Capture-time side streams for the fixed Pi0.5 NVFP4 decoder."""


def prefetch_units(weights, rows, step):
    """Enumerate next consumers, including the first layer of the next step."""
    stride = (rows + 10) * 512
    units = []
    for index in range(step * 18 + 1, step * 18 + 19):
        if index == 180:
            units.append([])
            break
        layer = index % 18
        regions = []
        for key in ("sa", "qw", "Kc", "Vc", "ow", "sf", "gwil", "dw"):
            if key in ("sa", "sf"):
                regions.append((weights[key] + index * 61440, 61440))
            elif key in ("Kc", "Vc"):
                # Keep the allocation pitch, excluding the mutable suffix.
                regions.append((weights[key] + layer * stride, rows * 512))
            else:
                for kind, size in zip(("fp4", "sfb"), weights["fp4_bytes"][key]):
                    regions.append((weights[key + "_" + kind][layer], size))
        units.append(regions)
    return units


class ThorSchedule:
    """Own streams and progress storage for the lifetime of the captured graph."""

    def __init__(self, rows, action_horizon=10):
        if action_horizon not in (10, 50):
            raise ValueError("Expected 10 or 50 action rows")
        self.replay_io = _ReplayIO(action_horizon)
        self.decoder = _TenRowDecoderSchedule(rows) if action_horizon == 10 else None


class _TenRowDecoderSchedule:
    """The prefetch layout and the cuBLASLt plan both assume 80 queries."""

    def __init__(self, rows):
        import torch
        from .thor_kernels import _optimized

        self.rows = rows
        self.ops = _optimized
        self.attention_plan = _optimized.pi05_attention_plan()
        self.nine_pairs = rows == 782
        self.progress = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.pump = torch.cuda.Stream()
        self.signal = torch.cuda.Stream()

    def begin(self, stream, weights):
        import torch

        self.main = torch.cuda.ExternalStream(stream) if stream else torch.cuda.default_stream()
        self.weights = weights
        # Order the reset before *both* side streams, including on graph replay.
        with torch.cuda.stream(self.main):
            self.progress.zero_()

    def prefetch(self, step, layer):
        side = self.pump if layer == 0 else self.signal
        side.wait_stream(self.main)
        word = self.progress.data_ptr()
        if layer == 0:
            self.ops.pi05_prefetch(prefetch_units(self.weights, self.rows, step),
                                   word, step, self.rows, side.cuda_stream)
        else:
            self.ops.pi05_signal(word, step * 18 + layer, side.cuda_stream)

    def join(self):
        self.main.wait_stream(self.signal)
        self.main.wait_stream(self.pump)


class _ReplayIO:
    """Pinned staging for one in-flight request on the fixed Thor schedule."""

    def __init__(self, action_horizon=10):
        import torch

        self._host_noise = torch.empty((action_horizon, 32), dtype=torch.float16, pin_memory=True)
        self._noise_array = self._host_noise.numpy()
        self._host_actions = torch.empty_like(self._host_noise, pin_memory=True)
        self._action_array = self._host_actions.numpy()

    def replay(self, graph, noise, samples):
        """Keep input, graph and readback ordered on the caller's stream."""
        import torch

        self._noise_array[:] = samples
        noise.copy_(self._host_noise, non_blocking=True)
        graph.replay()
        self._host_actions.copy_(noise, non_blocking=True)
        torch.cuda.current_stream(noise.device).synchronize()

    def actions(self):
        """Widen on the host and return storage independent of the next call."""
        return self._action_array.astype("float32")
