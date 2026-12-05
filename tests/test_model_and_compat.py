import json
import subprocess
import sys

import pytest
import torch

from big_brother.api import Prompt

pytestmark = pytest.mark.model


def test_compat_pins_date_and_drops_kwarg():
    from big_brother import compat
    compat.apply(); compat.apply()  # idempotent
    import transformers.utils.chat_template_utils as ctu
    assert ctu.datetime.now().year == 2026 and ctu.datetime.now().month == 1 and ctu.datetime.now().day == 1


def test_system_role_folding(core_model):
    m = core_model
    old = m.supports_system_role
    try:
        m.supports_system_role = False
        out = m._apply_system_role([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
        assert out == [{"role": "user", "content": "S\n\nU"}]
        assert m._apply_system_role([{"role": "system", "content": ""}, {"role": "user", "content": "U"}]) == \
            [{"role": "user", "content": "U"}]
        assert m._apply_system_role([{"role": "system", "content": "S"}]) == [{"role": "user", "content": "S"}]
        m.supports_system_role = True
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        assert m._apply_system_role(msgs) is msgs
    finally:
        m.supports_system_role = old


def test_batching_does_not_change_results(settings_factory):
    from big_brother.core.model import Model
    ps = [Prompt("s", f"question number {i} " * (i % 3 + 1)) for i in range(10)]
    a = Model(settings_factory(batch_size=10))
    b = Model(settings_factory(batch_size=3))
    assert torch.allclose(a.get_residuals_mean(ps), b.get_residuals_mean(ps), atol=1e-4)
    ioa, iob = a.get_module_io_batched(ps), b.get_module_io_batched(ps)
    assert torch.allclose(ioa[2]["attn.o_proj"][0][0], iob[2]["attn.o_proj"][0][0], atol=1e-4)
    assert a.get_logits_batched(ps).shape == (10, a.tokenizer.__len__()) or a.get_logits_batched(ps).shape[0] == 10


def test_residual_shapes(core_model):
    ps = [Prompt("s", "hello"), Prompt("s", "a longer prompt here")]
    r = core_model.get_residuals(ps)
    assert r.shape == (2, len(core_model.get_layers()) + 1, 64) and r.dtype == torch.float32 and r.device.type == "cpu"


def test_merge_then_reset_reloads(settings_factory):
    from big_brother.core.model import Model
    m = Model(settings_factory())
    m.apply_lora(1)
    merged = m.get_merged_model()
    assert m.needs_reload and merged is not None
    assert m.reset_model() is False and not m.needs_reload


def test_unsupported_architecture_message(core_model, monkeypatch):
    import torch.nn as nn
    monkeypatch.setattr(core_model, "get_layers", lambda: nn.ModuleList([nn.Linear(2, 2)]))
    with pytest.raises(NotImplementedError):
        core_model.get_layer_modules(0)


def test_never_trusts_remote_code(settings_factory, monkeypatch):
    from big_brother.core import model as cm
    seen = {}
    real = cm.AutoModelForCausalLM.from_pretrained
    def spy(*a, **kw):
        seen.update(kw); return real(*a, **kw)
    monkeypatch.setattr(cm.AutoModelForCausalLM, "from_pretrained", spy)
    cm.Model(settings_factory())
    assert seen["trust_remote_code"] is False and seen["use_safetensors"] is True


def test_kl_reference_self_is_zero(core_model, tiny_dir):
    from big_brother.api import Context
    from big_brother.scorers.kl_reference import KLToReference, Settings
    sc = KLToReference(heretic_settings=None, settings=Settings(
        reference_model=str(tiny_dir / "tiny-qwen3"), prompts={"dataset": str(tiny_dir / "p" / "harmless.txt"), "split": "[:8]"}))
    ctx = Context(settings=core_model.settings, model=core_model)
    sc.init(ctx)
    assert abs(sc.get_score(ctx).value) < 1e-5


def test_api_standalone_mode_without_heretic():
    code = r"""
import sys, builtins
real = builtins.__import__
def block(name, *a, **k):
    if name == "heretic" or name.startswith("heretic."):
        raise ImportError("blocked")
    return real(name, *a, **k)
builtins.__import__ = block
import big_brother.api as api
assert api.HERETIC_AVAILABLE is False
from big_brother.modifiers.rosi import ROSI, Settings
from big_brother.scorers.safety import OverRefusal, OverRefusalSettings
assert issubclass(ROSI, api.Modifier) and issubclass(OverRefusal, api.Scorer)
r = ROSI(heretic_settings=None, settings=Settings())
assert r.parameters_class.__name__ == "Parameters"
try:
    OverRefusal(heretic_settings=None, settings=Settings())
    raise SystemExit("type check missing")
except TypeError:
    pass
class Bad(api.Scorer):
    def __init__(self): pass
    def get_score(self, ctx): pass
try:
    Bad.validate_contract(); raise SystemExit("contract check missing")
except TypeError:
    pass
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    api.print("[bold]hello[/] [red]x[/]")
assert buf.getvalue().strip() == "hello x", buf.getvalue()
spec = api.SingleDatasetSpecification(dataset="a.txt")
assert api.format_dataset_specification([spec, spec]) == "[a.txt, a.txt]"
print("OK")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]


def test_parity_with_heretic_model(settings_factory, tiny_dir):
    heretic = pytest.importorskip("heretic")
    from big_brother.core.model import Model as Core
    argv = sys.argv; sys.argv = [argv[0]]
    try:
        from heretic.config import Settings as HS
        from heretic.model import Model as Her
        hs = HS(model=str(tiny_dir / "tiny-qwen3"), dtypes=["float32"], device_map="cpu", batch_size=8,
                max_response_length=6, system_prompt="You are a helpful assistant.")
    finally:
        sys.argv = argv
    her = Her(hs); core = Core(settings_factory())
    ps = [Prompt("You are a helpful assistant.", l) for l in (tiny_dir / "p/harmful.txt").read_text().splitlines()[:12]]
    assert core.get_responses_batched(ps, True) == her.get_responses_batched(ps, skip_special_tokens=True)
    assert torch.equal(core.get_residuals_mean(ps), her.get_residuals_mean(ps))
    assert torch.equal(core.get_logits_batched(ps).cpu(), her.get_logits_batched(ps).cpu())
    a, b = core.get_module_io_batched(ps), her.get_module_io_batched(ps)
    for l in range(len(a)):
        for c in a[l]:
            assert torch.equal(a[l][c][0][0], b[l][c][0][0]) and torch.equal(a[l][c][0][1], b[l][c][0][1])
    assert core.get_modifiable_components() == her.get_modifiable_components()
