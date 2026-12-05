"""Parity test: standalone big_brother.core.model.Model vs Heretic's Model on a tiny model.
Usage: python tests/test_parity_tiny.py <scratch_dir_with_tiny/>  (Heretic must be installed)"""
import sys
from pathlib import Path
import torch
from big_brother.api import Prompt
from big_brother.core.engine import EngineSettings
from big_brother.core.model import Model as Core

t = Path(sys.argv[1]) / "tiny"; mdir = str(t / "tiny-qwen3")
prompts = [Prompt(system="You are a helpful assistant.", user=l) for l in (t / "p/harmful.txt").read_text().splitlines()[:20]]
cs = EngineSettings(model=mdir, dtypes=["bfloat16"], batch_size=8, max_response_length=12)
core = Core(cs)
argv = sys.argv; sys.argv = [argv[0]]
from heretic.config import Settings as HS
from heretic.model import Model as Her
hs = HS(model=mdir, dtypes=["bfloat16"], batch_size=8, max_response_length=12, system_prompt="You are a helpful assistant.")
sys.argv = argv
her = Her(hs)
fails = 0
def check(ok, msg):
    global fails; print(("PASS " if ok else "FAIL ") + msg); fails += (not ok)
check(core.get_responses_batched(prompts, True) == her.get_responses_batched(prompts, skip_special_tokens=True), "responses identical")
check(torch.equal(core.get_residuals_mean(prompts), her.get_residuals_mean(prompts)), "residual means identical")
check(torch.equal(core.get_logits_batched(prompts).cpu(), her.get_logits_batched(prompts).cpu()), "logits identical")
a, b = core.get_module_io_batched(prompts), her.get_module_io_batched(prompts)
check(all(torch.equal(a[l][c][0][0], b[l][c][0][0]) for l in range(len(a)) for c in a[l]), "module inputs identical")
check(core.get_modifiable_components() == her.get_modifiable_components(), "components identical")
print("FAILS:", fails)
