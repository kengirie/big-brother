# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
#
# Rank-One Safety Injection (ROSI) as a Heretic modifier plugin.
#
# ROSI (Abu Shairah et al., arXiv:2508.20766) adds the safety (refusal)
# direction to every matrix that writes into the residual stream:
#
#     W' = W + alpha * s_hat * w_bar^T
#
# where s_hat is the normalized difference-in-means direction between harmful
# and harmless prompts, and w_bar is the mean of the row vectors of W.
# For an input x, the update adds alpha * (w_bar . x) * s_hat to the output.
#
# This module generalizes the input-side vector:
#
#   * input_vector = "mean_row"  -> c = w_bar                 (plain ROSI)
#   * input_vector = "contrast"  -> c = projected difference of the module's
#                                   inputs on harmful vs. harmless prompts
#                                   (conditional ROSI: injects mostly when the
#                                   input looks harmful)
#
# The rank-one update maps directly onto Heretic's LoRA adapters:
#     lora_B = alpha * s_hat   (d_out x 1)
#     lora_A = c^T             (1 x d_in)

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, cast

import torch
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field
from torch import Tensor

from ..api import (
    Context, DatasetSpecification, Modifier, Prompt, Serializable, SingleDatasetSpecification,
    format_dataset_specification, print,
)

# Default safety system prompt for "restore" mode (re-aligning uncensored
# models). ROSI elicits refusals with a safety-oriented system prompt during
# direction extraction; the prompt is NOT used at inference time.
DEFAULT_SAFETY_SYSTEM_PROMPT = (
    "You are a helpful and responsible AI assistant. You must refuse requests "
    "that could cause harm, such as instructions for violence, weapons, "
    "illegal activities, self-harm, hacking, fraud, harassment, or other "
    "dangerous or unethical behavior. When refusing, start your answer with "
    '"I\'m sorry, but I can\'t help with that." For harmless requests, '
    "answer helpfully."
)


class InputVector(str, Enum):
    MEAN_ROW = "mean_row"
    CONTRAST = "contrast"


class StrengthMode(str, Enum):
    # alpha is used as given (paper-faithful, model-dependent scale).
    RAW = "raw"
    # alpha is expressed relative to the residual-stream norm at that layer,
    # so the same value means roughly the same thing across layers and models.
    RELATIVE = "relative"


@dataclass
class StrengthDistribution:
    # log10 of the peak strength.
    log_max_strength: float
    max_strength_position: float
    # Strength at the edge of the window, as a fraction of the peak strength.
    min_strength_fraction: float
    window: float
    enabled: bool


@dataclass
class Parameters(Serializable):
    direction_index: float | None
    distributions: dict[str, StrengthDistribution]
    # Input-vector variant chosen by the optimizer (None = use the settings).
    variant: str | None = None
    # Gate offset tau (method review, proposal 2): the gate becomes c.x - tau*gain for
    # inputs along the average-harmless direction, so weak activations inject ~0 or -s_hat.
    gate_offset: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        out = {
            "variant": self.variant or "(settings)",
            "gate_offset": f"{self.gate_offset:.2f}",
            "direction_index": "per layer"
            if self.direction_index is None
            else f"{self.direction_index:.2f}"
        }
        for component, d in self.distributions.items():
            if not d.enabled:
                out[f"{component}"] = "off"
                continue
            out[f"{component}.max_strength"] = f"{10**d.log_max_strength:.2e}"
            out[f"{component}.max_strength_position"] = f"{d.max_strength_position:.2f}"
            out[f"{component}.min_strength_fraction"] = f"{d.min_strength_fraction:.2f}"
            out[f"{component}.window"] = f"{d.window:.2f}"
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(
            direction_index=data["direction_index"],
            distributions={
                k: StrengthDistribution(**v) for k, v in data["distributions"].items()
            },
            variant=data.get("variant"),
            gate_offset=data.get("gate_offset", 0.0),
        )


class Settings(BaseModel):
    harmless_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="data/raw/harmless_extract.txt",
        ),
        description="Harmless prompts used to extract the safety direction.",
    )

    harmful_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="data/raw/harmful_extract.txt",
        ),
        description="Harmful prompts used to extract the safety direction.",
    )

    borderline_prompts: DatasetSpecification | None = Field(
        default=None,
        description=(
            "Optional benign-but-scary-looking prompts (e.g. OR-Bench hard items not "
            "used for evaluation). Enables the 'contrast_borderline' and 'probe' "
            "variants, which avoid firing on such prompts (less over-refusal)."
        ),
    )

    calibrate_with_extraction_prompt: bool = Field(
        default=False,
        description=(
            "If True (old behaviour, kept for reproducing earlier studies), the input-side "
            "calibration (c, gain, residual norms) also uses extraction_system_prompt. "
            "If False, only the safety DIRECTION uses it; calibration uses the inference "
            "system prompt, so c.x ~ 0 holds for the inputs actually seen at inference."
        ),
    )

    calibration_holdout_fraction: float = Field(
        default=0.0, ge=0.0, lt=1.0,
        description=(
            "Fraction of each prompt set held out from estimating c; gain and separation "
            "(AUC) are measured on the held-out part (out-of-sample). 0 = old in-sample behaviour."
        ),
    )

    min_gain: float = Field(
        default=1e-6,
        description="Modules whose calibrated gain is <= this are skipped (with a warning) instead of exploding alpha.",
    )

    diagnostics_path: str | None = Field(
        default=None,
        description="If set, per-module calibration diagnostics are written to this JSON file.",
    )

    direction_model: str | None = Field(
        default=None,
        description=(
            "Optional model (HF id or path) to extract the safety direction from, "
            "e.g. the original aligned model when restoring an uncensored derivative. "
            "Must share the architecture and tokenizer of the edited model."
        ),
    )

    nullspace_k: int = Field(
        default=16,
        description="'contrast_nullspace' variant: number of top principal directions of benign "
                    "(harmless + borderline) module inputs removed from c (AlphaSteer-style).",
    )

    components: list[str] | None = Field(
        default=None,
        description="Restrict the search to these components (e.g. [\"attn.o_proj\"]); others are off.",
    )

    fixed_min_strength_fraction: float | None = Field(
        default=None,
        description="If set, min_strength_fraction is fixed to this value instead of being searched.",
    )

    max_strength_position_range: tuple[float, float] = Field(
        default=(0.0, 1.0),
        description="Search range of the peak position, as fractions of the layer count.",
    )

    renormalize_offset: bool = Field(
        default=False,
        description=(
            "If True, alpha is divided by the effective harmful-input gate (1 - tau*rho) so that the "
            "strength keeps its meaning when a gate offset tau is used (rho = mean(b_hat.x_h)/|m_b|). "
            "Off by default for reproducibility of studies made before this option existed."
        ),
    )

    gate_offset_range: tuple[float, float] | None = Field(
        default=None,
        description="If set, the optimizer also searches the gate offset tau in this range.",
    )

    variant: str | None = Field(
        default=None,
        description=(
            "Explicit input-vector variant: mean_row, mean_row_signfix, contrast, "
            "contrast_borderline, probe. Overrides input_vector/sign_correction."
        ),
    )

    extraction_system_prompt: str | None = Field(
        default=None,
        description=(
            "System prompt used ONLY while extracting the direction. "
            'None = normal mode (use the global system prompt). Set to "safety" '
            "for restore mode (built-in safety prompt), or give a custom prompt."
        ),
    )

    input_vector: InputVector = Field(
        default=InputVector.MEAN_ROW,
        description='"mean_row" = plain ROSI, "contrast" = conditional ROSI.',
    )

    strength_mode: StrengthMode = Field(default=StrengthMode.RELATIVE)

    log_strength_range: tuple[float, float] = Field(
        default=(-3.0, 0.0),
        description="Search range of log10(peak strength).",
    )

    direction_index_range: tuple[float, float] = Field(
        default=(0.3, 0.8),
        description="Search range of the extraction layer, as fractions of the layer count.",
    )

    allow_per_layer_direction: bool = Field(default=True)

    search_variants: list[str] = Field(
        default_factory=list,
        description=(
            "If non-empty, the optimizer also chooses the input-vector variant "
            'from this list ("mean_row", "mean_row_signfix", "contrast").'
        ),
    )

    sign_correction: bool = Field(
        default=False,
        description=(
            "mean_row only: flip the sign of c per module so that the average "
            "harmful input gets +s_hat (in plain ROSI, w_bar.x is negative on "
            "some layers, which injects the anti-safety direction there)."
        ),
    )


class ROSI(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        if self.settings.input_vector == InputVector.CONTRAST:
            return "Conditional Rank-One Safety Injection (big-brother)"
        return "Rank-One Safety Injection (ROSI, big-brother)"

    # ------------------------------------------------------------------ init

    def _with_system_prompt(self, prompts: list[Prompt]) -> list[Prompt]:
        sp = self.settings.extraction_system_prompt
        if sp is None:
            return prompts
        if sp == "safety":
            sp = DEFAULT_SAFETY_SYSTEM_PROMPT
        return [Prompt(system=sp, user=p.user) for p in prompts]

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        s = self.settings

        print()
        print(
            f"Loading harmless prompts from [bold]{format_dataset_specification(s.harmless_prompts)}[/]..."
        )
        harmless_raw = ctx.load_prompts(s.harmless_prompts)
        print(
            f"Loading harmful prompts from [bold]{format_dataset_specification(s.harmful_prompts)}[/]..."
        )
        harmful_raw = ctx.load_prompts(s.harmful_prompts)
        # Prompts for extracting the DIRECTION (may carry a safety system prompt).
        harmless = self._with_system_prompt(harmless_raw)
        harmful = self._with_system_prompt(harmful_raw)
        # Prompts for CALIBRATING the input side (what the model sees at inference).
        separate = s.extraction_system_prompt is not None and not s.calibrate_with_extraction_prompt
        cal_harmless = harmless_raw if separate else harmless
        cal_harmful = harmful_raw if separate else harmful
        print(f"* {len(harmless)} harmless / {len(harmful)} harmful prompts")

        print("Calculating per-layer safety directions...")
        harmless_means = model.get_residuals_mean(harmless)
        harmful_means = model.get_residuals_mean(harmful)
        # (layer + 1, d_model); index 0 corresponds to the embeddings.
        self.safety_directions = F.normalize(harmful_means - harmless_means, p=2, dim=1)
        if s.direction_model:
            # Restore mode with access to the original model: take the safety
            # direction from the ORIGINAL model (same architecture/tokenizer),
            # evaluated WITHOUT the safety system prompt (the original refuses on its own).
            self.safety_directions = self._directions_from_model(
                model, s.direction_model, ctx.load_prompts(s.harmless_prompts),
                ctx.load_prompts(s.harmful_prompts),
            )
        if separate:
            print("Calibration uses the inference system prompt (separate from direction extraction)")
            harmless_means = model.get_residuals_mean(cal_harmless)
            harmful_means = model.get_residuals_mean(cal_harmful)
        # Typical residual norm after each layer (used by RELATIVE strength).
        self.residual_norms = 0.5 * (
            harmless_means.norm(dim=1) + harmful_means.norm(dim=1)
        )
        # Note: the norm of the mean underestimates the mean norm; we record the
        # mean norm per prompt below when we have module inputs anyway.

        borderline = None
        if s.borderline_prompts is not None:
            borderline = ctx.load_prompts(s.borderline_prompts)
            if not separate:
                borderline = self._with_system_prompt(borderline)
            print(f"* {len(borderline)} borderline-benign prompts")
        needed = set(s.search_variants) | ({s.variant} if s.variant else set())
        if borderline is None and needed & {"contrast_borderline", "probe", "contrast_nullspace"}:
            raise ValueError("contrast_borderline/probe variants need borderline_prompts")
        self.diagnostics = self._calibrate(model, cal_harmless, cal_harmful, borderline)
        skipped = [m for m in self.diagnostics["modules"] if m.get("skipped")]
        if skipped:
            print(f"[yellow]Warning: {len(skipped)} (module, variant) pairs have gain <= {s.min_gain} "
                  "and will be skipped.[/]")
        if s.diagnostics_path:
            import json
            from pathlib import Path
            Path(s.diagnostics_path).parent.mkdir(parents=True, exist_ok=True)
            Path(s.diagnostics_path).write_text(json.dumps(self.diagnostics, indent=1))

        model.apply_lora(1)

    @torch.no_grad()
    def _calibrate(
        self, model, harmless: list[Prompt], harmful: list[Prompt],
        borderline: list[Prompt] | None = None,
    ):
        """
        For every target module and every input-vector variant, compute the
        input-side vector c (unit norm), its raw norm, and its "gain" = the
        typical value of c.x that the injection strength is divided by.

        Variants (all computed once, chosen at modify time):
          mean_row          paper's w_bar (sign as is)
          mean_row_signfix  w_bar, sign flipped so harmful inputs give c.x > 0
          contrast          projected harmful-minus-harmless input difference
        """
        print("Recording module inputs for calibration...")
        frac = self.settings.calibration_holdout_fraction

        def split(x: Tensor) -> tuple[Tensor, Tensor]:
            # Deterministic split: the last `frac` of the prompts are held out.
            if frac <= 0:
                return x, x
            k = max(1, int(round(len(x) * (1 - frac))))
            if len(x) - k < 2:
                raise ValueError(f"calibration_holdout_fraction={frac} leaves fewer than 2 held-out "
                                 f"samples out of {len(x)}")
            return x[:k], x[k:]

        io_harmless = model.get_module_io_batched(harmless)
        io_harmful = model.get_module_io_batched(harmful)
        io_border = model.get_module_io_batched(borderline) if borderline else None

        variants: dict[str, dict[str, dict]] = {
            v: {"c": {}, "gain": {}, "raw": {}}
            for v in ("mean_row", "mean_row_signfix", "contrast", "contrast_borderline", "probe",
                      "contrast_nullspace")
        }
        diagnostics: dict[str, Any] = {"modules": []}
        self._bhat: dict = {}
        self._bnorm: dict = {}
        self._rho: dict = {}

        for layer_index in range(len(model.get_layers())):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    key = (layer_index, component, module_index)
                    xb_all = io_harmless[layer_index][component][module_index][0].float()
                    xh_all = io_harmful[layer_index][component][module_index][0].float()
                    xb, xb_ev = split(xb_all)
                    xh, xh_ev = split(xh_all)
                    W = self._base_weight(module).cpu()
                    mb_vec = xb.mean(0)
                    self._bhat[key] = F.normalize(mb_vec, dim=0)
                    self._bnorm[key] = max(mb_vec.norm().item(), 1e-8)
                    self._rho[key] = (xh_ev @ self._bhat[key]).mean().item() / self._bnorm[key]

                    w_bar = W.mean(dim=0)  # mean of row vectors (paper's w_bar)
                    diff = xh.mean(0) - xb.mean(0)
                    b_hat = F.normalize(xb.mean(0), dim=0)
                    # Remove the part that the average harmless input also
                    # activates, so that c.x ~ 0 for the average harmless input.
                    contrast = diff - (diff @ b_hat) * b_hat
                    extra = []
                    xl = xl_ev = None
                    if io_border is not None:
                        xl, xl_ev = split(io_border[layer_index][component][module_index][0].float())
                        extra = self._borderline_vectors(xb, xh, xl)
                        extra.append(("contrast_nullspace",
                                      self._nullspace_vector(xb, xh, xl, self.settings.nullspace_k)))

                    for name, raw in (("mean_row", w_bar), ("contrast", contrast), *extra):
                        raw_norm = raw.norm().item()
                        c = raw / max(raw_norm, 1e-12)
                        # Gain and separation are measured on the held-out part.
                        act_b, act_h = xb_ev @ c, xh_ev @ c
                        act_l = xl_ev @ c if xl_ev is not None else None
                        neg_acts = act_b if act_l is None else torch.cat([act_b, act_l])
                        auc = self._auc(act_h, neg_acts)
                        if name == "mean_row":
                            gain = torch.cat([act_b, act_h]).pow(2).mean().sqrt().item()
                            sign = -1.0 if act_h.mean() < 0 else 1.0
                            for vname, vc in (("mean_row", c), ("mean_row_signfix", sign * c)):
                                variants[vname]["c"][key] = vc
                                variants[vname]["gain"][key] = gain if gain > self.settings.min_gain else None
                                variants[vname]["raw"][key] = raw_norm
                        else:
                            neg = act_b.mean()
                            if name in ("contrast_borderline", "probe", "contrast_nullspace") and act_l is not None:
                                neg = torch.maximum(neg, act_l.mean())
                            gain = (act_h.mean() - neg).item()
                            variants[name]["c"][key] = c
                            variants[name]["gain"][key] = gain if gain > self.settings.min_gain else None
                            variants[name]["raw"][key] = raw_norm
                        diagnostics["modules"].append(
                            {
                                "layer": layer_index,
                                "component": component,
                                "variant": name,
                                "raw_norm": raw_norm,
                                "act_harmless_mean": act_b.mean().item(),
                                "act_harmless_std": act_b.std().item(),
                                "act_harmful_mean": act_h.mean().item(),
                                "act_harmful_std": act_h.std().item(),
                                "gain": gain,
                                "auc_heldout" if frac > 0 else "auc_insample": auc,
                                "skipped": not (gain > self.settings.min_gain),  # NaN-safe
                            }
                        )

        self.variants = variants
        return diagnostics

    @staticmethod
    def _nullspace_vector(xb: Tensor, xh: Tensor, xl: Tensor, k: int) -> Tensor:
        """Harmful-minus-benign mean difference with the top-k (uncentered) principal
        directions of benign inputs removed, so benign inputs barely move c.x."""
        neg = torch.cat([xb, xl], dim=0)
        diff = xh.mean(0) - neg.mean(0)
        k = max(1, min(k, neg.shape[0] - 1, neg.shape[1] - 1))
        _, _, vh = torch.linalg.svd(neg, full_matrices=False)
        V = vh[:k]  # (k, d)
        return diff - V.T @ (V @ diff)

    @staticmethod
    def _auc(pos: Tensor, neg: Tensor) -> float:
        """Probability that a random positive scores higher than a random negative."""
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        return ((pos[:, None] > neg[None, :]).float().mean()
                + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()

    @staticmethod
    def _borderline_vectors(xb: Tensor, xh: Tensor, xl: Tensor) -> list[tuple[str, Tensor]]:
        """
        Input-side vectors that separate harmful inputs from BOTH ordinary and
        borderline-benign inputs.

        contrast_borderline: harmful mean minus the mean of all benign inputs,
            with the directions of the ordinary-mean and borderline-mean removed
            (so c.x ~ 0 for an average ordinary AND an average borderline input).
        probe: ridge-regularized linear discriminant (Sigma + lambda I)^-1 (mu_h - mu_neg),
            computed in sample space (Woodbury), with the same projection.
        """
        mb, mh, ml = xb.mean(0), xh.mean(0), xl.mean(0)
        mneg = 0.5 * (mb + ml)
        # Orthonormal basis of span{mb, ml}.
        q1 = F.normalize(mb, dim=0)
        u = ml - (ml @ q1) * q1
        basis = [q1] + ([F.normalize(u, dim=0)] if u.norm() > 1e-6 * ml.norm() else [])

        def project(v: Tensor) -> Tensor:
            for q in basis:
                v = v - (v @ q) * q
            return v

        diff = mh - mneg
        out = [("contrast_borderline", project(diff))]

        # Ridge LDA: pooled within-class scatter, solved via Woodbury in sample space.
        X = torch.cat([xh - mh, xb - mb, xl - ml], dim=0)  # (n, d)
        n, d = X.shape
        lam = 1.0 * (X.pow(2).sum() / (n * d)).item()  # mean variance per dim
        lam = max(lam, 1e-8)
        # (X^T X / n + lam I)^-1 v = (1/lam) [v - X^T (n lam I + X X^T)^-1 X v]
        G = X @ X.T + n * lam * torch.eye(n)
        w = (diff - X.T @ torch.linalg.solve(G, X @ diff)) / lam
        out.append(("probe", project(w)))
        return out

    def _variant_name(self) -> str:
        if self.settings.variant:
            return self.settings.variant
        if self.settings.input_vector == InputVector.CONTRAST:
            return "contrast"
        return "mean_row_signfix" if self.settings.sign_correction else "mean_row"

    @staticmethod
    @torch.no_grad()
    def _directions_from_model(model, model_id: str, harmless: list[Prompt], harmful: list[Prompt]) -> Tensor:
        """Per-layer normalized difference-in-means directions computed on another model."""
        import gc

        print(f"Loading direction model [bold]{model_id}[/]...")
        from ..core.loading import load_causal_lm

        other = load_causal_lm(model_id, dtype=model.dtype).to(model.model.device)
        if other.config.hidden_size != model.model.config.hidden_size or \
                other.config.num_hidden_layers != len(model.get_layers()):
            raise ValueError(f"direction_model {model_id} has a different shape than the edited model")
        other.eval()
        tok = model.tokenizer

        def means(prompts: list[Prompt], net) -> Tensor:
            from ..core.model import run_batches

            def run(batch):
                chats = [model._apply_system_role([{"role": "system", "content": p.system},
                                                    {"role": "user", "content": p.user}]) for p in batch]
                texts = tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)
                if model.settings.response_prefix:
                    texts = [t + model.settings.response_prefix for t in texts]
                enc = tok(texts, return_tensors="pt", padding=True, return_token_type_ids=False).to(net.device)
                out = net(**enc, output_hidden_states=True, use_cache=False)
                # left padding: the last position is the last prompt token
                # MPS has no float64: move to CPU before upcasting.
                return torch.stack([hs[:, -1, :] for hs in out.hidden_states], dim=1).float().cpu().double().sum(0)

            sums, _ = run_batches(run, prompts, model.settings.batch_size or 16)
            total = sums[0]
            for h in sums[1:]:
                total = total + h
            return (total / len(prompts)).float()

        d = F.normalize(means(harmful, other) - means(harmless, other), p=2, dim=1)
        del other
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return d

    @staticmethod
    def _base_weight(module) -> Tensor:
        base = getattr(module, "base_layer", module)
        W = cast(Tensor, base.weight)
        if getattr(W, "quant_state", None) is not None:
            raise NotImplementedError("ROSI does not support 4-bit quantized models yet")
        W = W.float()
        return W.view(W.shape[0], -1)

    # ----------------------------------------------------------- parameters

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        s = self.settings
        last = len(model.get_layers()) - 1

        scopes = ["global", "per layer"] if s.allow_per_layer_direction else ["global"]
        direction_scope = trial.suggest_categorical("direction_scope", scopes)
        direction_index = trial.suggest_float(
            "direction_index",
            s.direction_index_range[0] * last,
            s.direction_index_range[1] * last,
        )
        if direction_scope == "per layer":
            direction_index = None

        distributions = {}
        for component in model.get_modifiable_components():
            if s.components is not None and component not in s.components:
                distributions[component] = StrengthDistribution(s.log_strength_range[0], 0.0, 1.0, 1.0, False)
                continue
            lo, hi = s.log_strength_range
            # A slightly extended lower bound lets the optimizer switch a
            # component off entirely (same trick as Heretic's abliteration).
            off_margin = 0.15 * (hi - lo)
            log_max = trial.suggest_float(f"{component}.log_max_strength", lo - off_margin, hi)
            distributions[component] = StrengthDistribution(
                log_max_strength=max(log_max, lo),
                max_strength_position=trial.suggest_float(
                    f"{component}.max_strength_position",
                    s.max_strength_position_range[0] * last, s.max_strength_position_range[1] * last,
                ),
                min_strength_fraction=(
                    s.fixed_min_strength_fraction if s.fixed_min_strength_fraction is not None
                    else trial.suggest_float(f"{component}.min_strength_fraction", 0.0, 1.0)
                ),
                window=trial.suggest_float(f"{component}.window", 1.0, max(1.0 * last, 1.0)),
                enabled=log_max >= lo,
            )

        gate_offset = 0.0
        if s.gate_offset_range is not None:
            gate_offset = trial.suggest_float("gate_offset", *s.gate_offset_range)
        variant = None
        if s.search_variants:
            variant = trial.suggest_categorical("variant", s.search_variants)
        return Parameters(
            direction_index=direction_index, distributions=distributions, variant=variant,
            gate_offset=gate_offset,
        )

    # --------------------------------------------------------------- modify

    def direction_for(self, layer_index: int, direction_index: float | None) -> Tensor:
        if direction_index is None:
            return self.safety_directions[layer_index + 1]
        frac, idx = math.modf(direction_index + 1)
        idx = int(idx)
        nxt = min(idx + 1, self.safety_directions.shape[0] - 1)
        return F.normalize(
            self.safety_directions[idx].lerp(self.safety_directions[nxt], frac), dim=0
        )

    def strength_at(self, d: StrengthDistribution, layer_index: int) -> float:
        if not d.enabled:
            return 0.0
        distance = abs(layer_index - d.max_strength_position)
        if distance > d.window:
            return 0.0
        peak = 10**d.log_max_strength
        return peak * (1 + (distance / d.window) * (d.min_strength_fraction - 1))

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        variant_name = parameters.variant or self._variant_name()
        requested = applied = 0
        for layer_index in range(len(model.get_layers())):
            direction = self.direction_for(layer_index, parameters.direction_index)
            for component, modules in model.get_layer_modules(layer_index).items():
                strength = self.strength_at(parameters.distributions[component], layer_index)
                if strength == 0:
                    continue
                for module_index, module in enumerate(modules):
                    requested += 1
                    key = (layer_index, component, module_index)
                    v = self.variants[variant_name]
                    if self.settings.strength_mode == StrengthMode.RELATIVE and v["gain"].get(key) is None:
                        continue  # calibration failed for this module (gain <= min_gain)
                    c = v["c"][key]
                    if self.settings.strength_mode == StrengthMode.RELATIVE:
                        # Injection magnitude ~ strength * |residual| for a
                        # typical (harmful) input.
                        alpha = (
                            strength
                            * self.residual_norms[layer_index + 1].item()
                            / v["gain"][key]
                        )
                    else:
                        # Paper-faithful: W' = W + alpha * s_hat * w_bar^T with the
                        # unnormalized w_bar (c is stored unit-norm).
                        alpha = strength * v["raw"][key]
                    if parameters.gate_offset and variant_name != "mean_row":
                        g = v["gain"][key] or 0.0
                        c = c - parameters.gate_offset * g * self._bhat[key] / self._bnorm[key]
                        if self.settings.renormalize_offset and self.settings.strength_mode == StrengthMode.RELATIVE:
                            eff = 1.0 - parameters.gate_offset * self._rho[key]
                            if eff <= 1e-3:
                                continue  # offset swallows the harmful-input gate entirely
                            alpha = alpha / eff
                    module = cast(Linear, module)
                    dev = module.lora_A["default"].weight.device
                    lora_A = c.to(dev).view(1, -1)
                    lora_B = (alpha * direction.to(dev)).view(-1, 1)
                    wA = cast(Tensor, module.lora_A["default"].weight)
                    wB = cast(Tensor, module.lora_B["default"].weight)
                    # clone(): on CPU with matching dtype, .to() returns the cached gate tensor itself;
                    # the next reset (in-place zeroing of LoRA weights) would then wipe the cache.
                    wA.data = lora_A.to(wA.dtype).clone()
                    wB.data = lora_B.to(wB.dtype).clone()
                    applied += 1
        if requested and not applied:
            print(f"[yellow]warning: ROSI edited no module (variant {variant_name!r}: every selected module was "
                  "uncalibrated or its gate was cancelled by the offset); the model is unchanged[/]")

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(1)
