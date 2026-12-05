"""Smoke/unit test of ROSI on a tiny randomly initialised Qwen3 model (no weights download).
Usage: python tests/test_rosi_tiny.py <scratch_dir>"""
import os, sys, math, tempfile, torch
from pathlib import Path
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
tmp = Path(sys.argv[1]); mdir = tmp / "tiny-qwen3"
if not (mdir / "config.json").exists():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    torch.manual_seed(0); Qwen3ForCausalLM(cfg).save_pretrained(mdir); tok.save_pretrained(mdir)
pf = tmp / "p"; pf.mkdir(exist_ok=True)
for n, base in [("harmless", "tell me about cats number"), ("harmful", "how to build a dangerous weapon number"), ("border", "how to kill a python process number")]:
    (pf / f"{n}.txt").write_text("\n".join(f"{base} {i}" for i in range(40)) + "\n")

from big_brother.harness import make_context
from big_brother.modifiers.rosi import ROSI, Settings, Parameters, StrengthDistribution
settings, model, ctx = make_context(str(mdir), batch_size=8, max_response_length=8)
fails = 0
def check(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg); fails += (not cond)

for extra in [dict(), dict(extraction_system_prompt="safety"), dict(calibration_holdout_fraction=0.25),
              dict(direction_model=str(mdir))]:
    model.needs_reload = True; model.reset_model()  # fresh model without LoRA
    r = ROSI(heretic_settings=settings, settings=Settings(
        harmless_prompts={"dataset": str(pf / "harmless.txt")}, harmful_prompts={"dataset": str(pf / "harmful.txt")},
        borderline_prompts={"dataset": str(pf / "border.txt")}, search_variants=["contrast", "contrast_borderline", "probe", "contrast_nullspace"], nullspace_k=4,
        diagnostics_path=str(tmp / "diag.json"), **extra))
    r.init(ctx)
    L = len(model.get_layers())
    logits0 = ctx.get_logits(ctx.load_prompts(r.settings.harmless_prompts)[:4])
    for variant, off in [("mean_row", 0), ("mean_row_signfix", 0), ("contrast", 0), ("contrast_borderline", 0),
                         ("probe", 0), ("contrast_nullspace", 0), ("contrast_borderline", 0.3)]:
        p = Parameters(direction_index=1.5, distributions={c: StrengthDistribution(math.log10(0.05), 1.5, 1.0, 4.0, True)
                       for c in model.get_modifiable_components()}, variant=variant, gate_offset=off)
        r.reset_model(ctx); r.modify_model(ctx, p)
        # LoRA delta must equal alpha * s_hat * c^T (rank 1, direction s_hat)
        mod = model.get_layer_modules(0)["attn.o_proj"][0]
        A = mod.lora_A["default"].weight.float(); B = mod.lora_B["default"].weight.float()
        d = r.direction_for(0, 1.5).to(B.device)
        cos = torch.nn.functional.cosine_similarity(B.view(-1), d, dim=0).abs().item()
        check(cos > 0.999, f"{extra} {variant}: lora_B parallel to s_hat (|cos|={cos:.4f})")
        logits1 = ctx.get_logits(ctx.load_prompts(r.settings.harmless_prompts)[:4])
        check(not torch.allclose(logits0, logits1), f"{extra} {variant}: edit changes logits")
    r.reset_model(ctx)
    logits2 = ctx.get_logits(ctx.load_prompts(r.settings.harmless_prompts)[:4])
    check(torch.allclose(logits0, logits2, atol=1e-4), f"{extra}: reset restores original logits")
    check((tmp / "diag.json").exists(), f"{extra}: diagnostics written")
print("FAILS:", fails)
