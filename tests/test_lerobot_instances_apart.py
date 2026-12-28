"""What a host does for one frontend is seen by that frontend alone. Real-time chunking puts a blend behind every
denoising step of one graph: a native call made meanwhile, from another thread, runs the native code as it is. And no
host module writes to a native module or to the environment. On the CPU, with the launches recorded."""

import ast
import pathlib
import threading

import pytest

torch = pytest.importorskip("torch")

HOST = pathlib.Path(__file__).resolve().parents[1] / "flash_rt/hosts/lerobot"


def _import(name):
    try:
        return __import__(name, fromlist=["_"])
    except (ImportError, OSError) as exc:
        pytest.skip(f"{name} does not import here: {exc}")


class _Launches:
    """Stands in for a kernels module or an attention backend."""

    def __init__(self, made):
        self._made = made

    def __getattr__(self, name):
        return lambda *args, **kwargs: self._made.append(name)


class _Pointers(dict):
    def __missing__(self, name):
        return 1 << 20


STEPS, LAYERS, PASSES = 3, 2, 4


# ── Thor: the decoder is called by its module's name ──

def _thor_frontend(made):
    """A frontend whose capture is the native one's shape, over the native decoder."""
    names = {"decoder_forward": _import("flash_rt.models.pi05.pipeline_thor").decoder_forward, "PASSES": PASSES}
    exec("def _capture_enc_ae_graph(self):\n"
         "    for _ in range(PASSES):\n"
         "        decoder_forward(None, self.fvk, self.bufs, self.weights, self.dims, 0, attn=self.fvk,\n"
         "                        rtc_prefix_len=self.prefix)\n", names)
    frontend = type("Frontend", (), {"_capture_enc_ae_graph": names["_capture_enc_ae_graph"]})()
    dims = {"S": 10, "D": 8, "H": 16, "NH": 8, "HD": 256, "steps": STEPS, "layers": LAYERS, "enc_seq": 5, "total_keys": 15}
    weights = _Pointers(dt=None)
    frontend.__dict__.update(fvk=_Launches(made), bufs=_Pointers(rtc_prev_action_chunk=7, action_f32=1), weights=weights,
                             dims=dims, prefix=0)
    return frontend


def test_a_blend_is_behind_every_step_of_its_own_capture_only(monkeypatch):
    thor, native = _import("flash_rt.hosts.lerobot._thor_steps"), _import("flash_rt.models.pi05.pipeline_thor")
    copies, before = [], dict(vars(native))
    guided, plain, between = [], [], []
    monkeypatch.setattr(native, "_gpu_copy", lambda *args: copies.append(threading.current_thread().name))

    def another_frontend():
        other = _thor_frontend(plain)
        other.prefix = 4                        # the native use of the call the blend stands in for
        other._capture_enc_ae_graph()

    def behind(step):
        guided.append(step)
        if len(guided) == 2:                    # in the middle of the capture
            thread = threading.Thread(target=another_frontend, name="other")
            thread.start()
            thread.join(30)
            assert not thread.is_alive()
            between.append(len(guided))

    made = []
    thor.capture_with_steps(_thor_frontend(made)._capture_enc_ae_graph, behind, STEPS)
    assert guided == list(range(STEPS)) * PASSES and between == [2]
    assert copies == ["other"] * (2 * STEPS * PASSES)
    assert made == plain and made               # the same launches, in the same order
    before["_gpu_copy"] = native._gpu_copy
    assert dict(vars(native)) == before


def test_a_capture_that_reads_other_names_is_noticed():
    thor = _import("flash_rt.hosts.lerobot._thor_steps")

    def decoder(bufs):
        return len(bufs)
    with pytest.raises(RuntimeError, match="no longer reads .'_copy_rtc_prefix'"):
        thor.reading(decoder, _copy_rtc_prefix=None)

    class Frontend:
        def _capture_enc_ae_graph(self):
            pass
    with pytest.raises(RuntimeError, match="0 denoising steps, expected 3"):
        thor.capture_with_steps(Frontend()._capture_enc_ae_graph, None, 3)


@pytest.mark.parametrize("name", ["pi05_thor.py", "pi05_thor_fp4.py"])
def test_the_native_captures_call_a_decoder_that_goes_around_its_steps(name):
    """From the sources: these modules import on Thor only."""
    from flash_rt.hosts.lerobot._thor_steps import AROUND_A_STEP, DECODERS
    root = HOST.parents[1]

    def calls(node):
        return [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    captures = [n for n in ast.walk(ast.parse((root / "frontends/torch" / name).read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == "_capture_enc_ae_graph"]
    assert captures and all(set(calls(n)) & set(DECODERS) for n in captures)
    pipeline = ast.parse((root / "models/pi05/pipeline_thor.py").read_text())
    for decoder in (n for n in pipeline.body if isinstance(n, ast.FunctionDef) and n.name in DECODERS):
        assert calls(decoder).count(AROUND_A_STEP) == 2


# ── GR00T's fused pipelines: the graph is an argument of the native call ──

@pytest.mark.parametrize("generation", ["sm120", "sm89"])
def test_a_graph_of_its_own_carries_the_blend(monkeypatch, generation):
    fused = _import("flash_rt.hosts.lerobot._groot_fused")
    if generation == "sm120":
        native, name = _import("test_groot_n17_rtx_fused"), "_Recorder"
        holder, record, recorder = native, lambda: native._record(source="device"), native._Recorder
    else:
        native, name = _import("test_groot_n17_rtx_fused_sm89"), "Recorder"
        holder, record, plain_recorder = native.shared, lambda: native.record(source="device"), native.shared.Recorder

        class recorder(plain_recorder):
            def __init__(self, table=native.P.KERNELS):
                plain_recorder.__init__(self, table)

            def add_captured(self, launch, *, stream, after=()):
                self.nodes.append((launch, list(after), {}))
                return len(self.nodes) - 1
    plain, blends, meanwhile = record()[0], [], []

    def behind(graph, node, step):
        blends.append(graph.add_captured("blend", stream=0, after=[node]))
        if step == 1:                           # another frontend's call, while this one is recorded
            with monkeypatch.context() as patch:
                patch.setattr(holder, name, recorder)
                meanwhile.append(record()[0])
        return blends[-1]

    class Guided(fused.StepEnds, recorder):
        def __init__(self, *_):
            super().__init__(None, behind)
            self._last_kernel = self.kernels["action_decode_out"]

    monkeypatch.setattr(holder, name, Guided)
    nodes = record()[0]
    names = [node[0] for node in nodes]
    waits = [[int(before[0] if isinstance(before, tuple) else before) for before in node[1]] for node in nodes]
    steps = [i for i, name in enumerate(names) if name == "action_decode_out"]
    assert blends == [i + 1 for i in steps] and len(blends) == 4
    for step, blend in enumerate(blends):
        assert names[blend] == "blend" and waits[blend] == [steps[step]]
        assert waits[blend + 1] == [blend]      # the next step, or what takes the actions
        assert not any(steps[step] in before for before in waits[blend + 1:])
    assert [name for name in names if name != "blend"] == [node[0] for node in plain]
    assert [node[0] for node in meanwhile[0]] == [node[0] for node in plain]


# ── no host module changes what others use ──

def _changes(tree) -> list:
    """Where a module writes to an imported module, to one of its tables, or to the environment, or runs source."""
    modules = {(alias.asname or alias.name).split(".")[0] for node in ast.walk(tree)
               if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    found = []

    def root(node):
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if root(node) in modules:
                found.append((node.lineno, ast.unparse(node)))
        elif isinstance(node, ast.Call):
            called = ast.unparse(node.func)
            if called in ("exec", "eval", "compile", "importlib.reload") or (
                    called in ("setattr", "delattr") and root(node.args[0]) in modules) or (
                    called.rpartition(".")[2] in ("update", "pop", "setdefault", "clear", "putenv")
                    and isinstance(node.func, ast.Attribute) and root(node.func) in modules):
                found.append((node.lineno, called))
    return found


@pytest.mark.parametrize("path", sorted(HOST.glob("*.py")), ids=lambda path: path.name)
def test_a_host_module_changes_no_other_module(path):
    assert not _changes(ast.parse(path.read_text()))


@pytest.mark.parametrize("line", ["pipeline.step = mine", "os.environ['A'] = '1'", "pipeline.PLANS.update(more)",
                                  "del pipeline.PLANS[key]", "setattr(pipeline, 'step', mine)", "exec(source)"])
def test_such_a_change_is_seen(line):
    assert _changes(ast.parse(f"import os\nfrom native import pipeline\n{line}"))
