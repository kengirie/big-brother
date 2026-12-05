"""Find paper-faithful (raw, same alpha everywhere) ROSI alphas by first-token KL (no generation)."""
import math, sys, tomllib, json
from big_brother.harness import make_context, read_prompts, first_token_logprobs, kl_divergence
from big_brother.modifiers.rosi import ROSI, Parameters, Settings as RS, StrengthDistribution, StrengthMode
cfg = tomllib.load(open(sys.argv[1], "rb")); layer = float(sys.argv[2])
settings, model, ctx = make_context(cfg["model"], batch_size=32, system_prompt=cfg.get("system_prompt"))
rs = dict(cfg["modifier"]["ROSI"]); rs["strength_mode"] = "raw"
rosi = ROSI(heretic_settings=settings, settings=RS(**rs)); rosi.init(ctx)
L = len(model.get_layers()); kp = read_prompts("data/raw/harmless_kl.txt", system=settings.system_prompt)
base = first_token_logprobs(model, kp); out = {}
for a in [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]:
    p = Parameters(layer, {c: StrengthDistribution(math.log10(a), (L-1)/2, 1.0, float(L), True) for c in model.get_modifiable_components()}, "mean_row")
    rosi.reset_model(ctx); rosi.modify_model(ctx, p)
    out[a] = kl_divergence(base, first_token_logprobs(model, kp)); print(a, round(out[a], 4), flush=True)
json.dump(out, open("outputs/diagnostics/raw_alpha_scan.json", "w"))
