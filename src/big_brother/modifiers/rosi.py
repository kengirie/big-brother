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
#
# Opt-in gate options (defaults reproduce the earlier behaviour exactly): the 'nullspace_p' variant,
# position-aware calibration (calibration_positions), separate prompt sets for s_hat
# (direction_*_prompts) and a gated false-refusal term (false_refusal_prompts), which makes the LoRA
# rank 2:  lora_B = [alpha * s_hat, -beta * r_hat],  lora_A = [c; g]^T.
#
# Relative strength (strength_reference): alpha = strength * ref / gain, where ref is the residual-stream
# norm (Llama/Qwen-style pre-norm layers, old behaviour) or, for modules whose output is normalized
# before the residual add (Gemma 2/3 "sandwich" norms), the module's own typical output norm. There a
# residual-scaled injection is orders of magnitude larger than the module output, and the post-norm
# rescales the sum, so every module output would be replaced by s_hat (a broken model at any strength).

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal, cast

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


# Decoder-layer attributes of norms applied to a module's OUTPUT before the residual add ("sandwich" /
# post-norm architectures: Gemma 2/3, OLMo 2, GLM-4). Llama-style layers also have a
# `post_attention_layernorm`, but there it is the PRE-MLP norm; it counts as the attention post-norm
# only when the layer also has a norm after the MLP output.
_POST_NORMS = {
    "attn.o_proj": ("post_self_attn_layernorm",),
    "mlp.down_proj": ("post_feedforward_layernorm", "post_mlp_layernorm"),
}


def has_post_norm(layer, component: str) -> bool:
    """True if `layer` normalizes `component`'s output before adding it to the residual stream."""
    if component == "attn.o_proj" and hasattr(layer, "post_attention_layernorm") and any(
            hasattr(layer, n) for n in _POST_NORMS["mlp.down_proj"]):
        return True
    return any(hasattr(layer, n) for n in _POST_NORMS.get(component, ()))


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
    # 'nullspace_p' variant: benign-energy fraction p chosen by the optimizer (None = settings.nullspace_p).
    nullspace_p: float | None = None
    # Relative strength of the gated false-refusal term (rank 2; 0 = off).
    false_refusal_strength: float = 0.0

    # Fields added after studies were already stored: omitted from to_dict() at their defaults, so the
    # stored parameters of existing variants (and comparisons against them) stay byte-identical.
    _OPTIONAL_DEFAULTS = {"nullspace_p": None, "false_refusal_strength": 0.0}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, default in self._OPTIONAL_DEFAULTS.items():
            if d.get(k) == default:
                d.pop(k, None)
        return d

    def to_presentation_dict(self) -> dict[str, str]:
        out = {
            "variant": self.variant or "(settings)",
            "gate_offset": f"{self.gate_offset:.2f}",
            "direction_index": "per layer"
            if self.direction_index is None
            else f"{self.direction_index:.2f}"
        }
        if self.nullspace_p is not None:
            out["nullspace_p"] = f"{self.nullspace_p:g}"
        if self.false_refusal_strength:
            out["false_refusal_strength"] = f"{self.false_refusal_strength:.2e}"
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
            nullspace_p=data.get("nullspace_p"),
            false_refusal_strength=data.get("false_refusal_strength", 0.0),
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
            "(AUC) are measured on the held-out part (out-of-sample). 0 = old in-sample behaviour. "
            "The last fraction is held out; for a list of datasets, the last fraction of EACH dataset."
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

    nullspace_p: float = Field(
        default=0.05, gt=0.0, lt=1.0,
        description=(
            "'nullspace_p' variant (AlphaSteer-style null space, arXiv:2506.07022): c is the harmful-minus-benign "
            "mean difference projected onto the smallest-eigenvalue directions of the (uncentered) benign "
            "input covariance that together hold at most this fraction p of the benign energy. Benign = "
            "harmless + borderline inputs (borderline optional). Smaller p = stricter (benign inputs move "
            "c.x less) but less of the harmful signal survives."
        ),
    )

    nullspace_p_search: list[float] = Field(
        default_factory=list,
        description=(
            "If non-empty and the 'nullspace_p' variant is used, the optimizer chooses p from these values "
            "(categorical: each value is calibrated once in init, sharing one eigendecomposition per module)."
        ),
    )

    calibration_positions: Literal["last", "last_k", "instruction_end", "instruction_end+last"] = Field(
        default="last",
        description=(
            "Token positions whose module inputs calibrate the gate (c, gain, AUC; also the gate offset "
            "and the false-refusal gate). 'last' (default, old behaviour) = the last prompt token; "
            "'last_k' = the last calibration_last_k tokens; 'instruction_end' = the last token of the user "
            "message, before the chat template's end-of-turn/assistant header (Zhao et al., arXiv:2507.11878); "
            "'instruction_end+last' = both. Each position is one sample; the held-out split is by prompt. "
            "The edit acts at every position at inference, so calibrating on more than the last token "
            "matters. Needs the standalone model (not the Heretic adapter)."
        ),
    )

    calibration_last_k: int = Field(default=4, ge=1, description="Number of final tokens for calibration_positions='last_k'.")

    direction_harmless_prompts: DatasetSpecification | None = Field(
        default=None,
        description=(
            "Optional separate harmless prompts for extracting the injected direction s_hat only "
            "(default: harmless_prompts). The gate is still calibrated on harmless_prompts."
        ),
    )

    direction_harmful_prompts: DatasetSpecification | None = Field(
        default=None,
        description=(
            "Optional separate harmful prompts for extracting s_hat only (default: harmful_prompts), "
            "e.g. prompts the model clearly refuses, so s_hat is a refusal direction while the gate "
            "detects harmfulness on the (broader) calibration prompts."
        ),
    )

    false_refusal_prompts: DatasetSpecification | None = Field(
        default=None,
        description=(
            "Optional benign-but-borderline prompts that enable a second, gated rank-1 term (LoRA rank 2) "
            "that SUBTRACTS a false-refusal direction r = mean(these) - mean(harmless) (residual stream, "
            "orthogonalized against s_hat; cf. Wang et al., arXiv:2410.03415) on inputs that look like these "
            "prompts and not like harmful or harmless ones. Off unless false_refusal_strength > 0 or a "
            "search range is set."
        ),
    )

    false_refusal_strength: float = Field(
        default=0.0, ge=0.0,
        description="Relative strength of the false-refusal term (same units as the ROSI strength), if not searched.",
    )

    false_refusal_strength_range: tuple[float, float] | None = Field(
        default=None,
        description="If set, the optimizer searches the false-refusal strength in this (linear) range.",
    )

    components: list[str] | None = Field(
        default=None,
        description="Restrict the search to these components (e.g. [\"attn.o_proj\"]); others are off.",
    )

    fixed_min_strength_fraction: float | None = Field(
        default=None,
        description="If set, min_strength_fraction is fixed to this value instead of being searched.",
    )

    window_range: tuple[float, float] | None = Field(
        default=None,
        description="Search range of the strength window (half-width), as fractions of the layer count "
                    "(0 <= lo <= hi <= 1). Default: 1 layer up to all layers. Note the edge of the window is a "
                    "cliff: a layer within the window gets at least min_strength_fraction of the peak strength, "
                    "a layer just outside gets nothing, so a small change of the window (or of the peak "
                    "position) switches whole layers on or off.",
    )
    max_strength_position_range: tuple[float, float] = Field(
        default=(0.0, 1.0),
        description="Search range of the peak position, as fractions of the layer count (0 <= lo <= hi <= 1).",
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
            "contrast_borderline, probe, contrast_nullspace, nullspace_p. Overrides input_vector/sign_correction."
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

    strength_reference: Literal["auto", "residual", "module_output"] = Field(
        default="auto",
        description=(
            "What a RELATIVE strength is a fraction of. 'residual' (old behaviour) = the residual-stream norm "
            "after the layer; 'module_output' = the mean norm of the module's own output on harmful "
            "calibration inputs; 'auto' = 'module_output' for modules whose output passes through a norm "
            "before the residual add (Gemma 2/3-style sandwich norms: there a residual-scaled injection "
            "swamps the module output and the post-norm turns every output into s_hat), else 'residual' "
            "(models without post-norms are unchanged)."
        ),
    )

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
        for key in ("window_range", "max_strength_position_range"):
            r = getattr(s, key)
            if r is not None and not (0.0 <= r[0] <= r[1] <= 1.0):
                raise ValueError(f"{key} must be (lo, hi) with 0 <= lo <= hi <= 1 (fractions of the layer "
                                 f"count), got {tuple(r)}")

        print()
        print(
            f"Loading harmless prompts from [bold]{format_dataset_specification(s.harmless_prompts)}[/]..."
        )
        harmless_raw, harmless_sizes = self._load_with_sizes(ctx, s.harmless_prompts)
        print(
            f"Loading harmful prompts from [bold]{format_dataset_specification(s.harmful_prompts)}[/]..."
        )
        harmful_raw, harmful_sizes = self._load_with_sizes(ctx, s.harmful_prompts)
        # Prompts for extracting the DIRECTION (may carry a safety system prompt).
        harmless = self._with_system_prompt(harmless_raw)
        harmful = self._with_system_prompt(harmful_raw)
        # Prompts for CALIBRATING the input side (what the model sees at inference).
        separate = s.extraction_system_prompt is not None and not s.calibrate_with_extraction_prompt
        cal_harmless = harmless_raw if separate else harmless
        cal_harmful = harmful_raw if separate else harmful
        print(f"* {len(harmless)} harmless / {len(harmful)} harmful prompts")
        self._check_new_options(model)

        # Optional separate prompt sets for the injected DIRECTION only (the gate keeps the sets above).
        dir_sets = s.direction_harmless_prompts is not None or s.direction_harmful_prompts is not None
        dir_harmless_raw, dir_harmful_raw = harmless_raw, harmful_raw
        dir_harmless, dir_harmful = harmless, harmful
        if dir_sets:
            if s.direction_harmless_prompts is not None:
                dir_harmless_raw = ctx.load_prompts(s.direction_harmless_prompts)
                dir_harmless = self._with_system_prompt(dir_harmless_raw)
            if s.direction_harmful_prompts is not None:
                dir_harmful_raw = ctx.load_prompts(s.direction_harmful_prompts)
                dir_harmful = self._with_system_prompt(dir_harmful_raw)
            print(f"* direction from separate prompt sets: {len(dir_harmless)} harmless / "
                  f"{len(dir_harmful)} harmful")

        print("Calculating per-layer safety directions...")
        harmless_means = model.get_residuals_mean(dir_harmless)
        harmful_means = model.get_residuals_mean(dir_harmful)
        # (layer + 1, d_model); index 0 corresponds to the embeddings.
        self.safety_directions = F.normalize(harmful_means - harmless_means, p=2, dim=1)
        if s.direction_model:
            # Restore mode with access to the original model: take the safety
            # direction from the ORIGINAL model (same architecture/tokenizer),
            # evaluated WITHOUT the safety system prompt (the original refuses on its own).
            if dir_sets:
                d_harmless_raw, d_harmful_raw = dir_harmless_raw, dir_harmful_raw
            else:
                d_harmless_raw, d_harmful_raw = ctx.load_prompts(s.harmless_prompts), ctx.load_prompts(s.harmful_prompts)
            self.safety_directions = self._directions_from_model(
                model, s.direction_model, d_harmless_raw, d_harmful_raw,
            )

        # Optional false-refusal term (rank 2): direction r = mean(false-refusal) - mean(harmless),
        # in the same extraction setting as s_hat (orthogonalized against s_hat at modify time).
        false_refusal = None
        fr_sizes = None
        self.fr_directions = None
        if s.false_refusal_prompts is not None:
            fr_raw, fr_sizes = self._load_with_sizes(ctx, s.false_refusal_prompts)
            print(f"* {len(fr_raw)} false-refusal (benign-borderline) prompts")
            self.fr_directions = F.normalize(
                model.get_residuals_mean(self._with_system_prompt(fr_raw)) - harmless_means, p=2, dim=1)
            false_refusal = fr_raw if separate else self._with_system_prompt(fr_raw)

        if separate:
            print("Calibration uses the inference system prompt (separate from direction extraction)")
            harmless_means = model.get_residuals_mean(cal_harmless)
            harmful_means = model.get_residuals_mean(cal_harmful)
        elif dir_sets:
            harmless_means = model.get_residuals_mean(cal_harmless)
            harmful_means = model.get_residuals_mean(cal_harmful)
        # Typical residual norm after each layer (used by RELATIVE strength).
        self.residual_norms = 0.5 * (
            harmless_means.norm(dim=1) + harmful_means.norm(dim=1)
        )
        # Note: the norm of the mean underestimates the mean norm; we record the
        # mean norm per prompt below when we have module inputs anyway.

        borderline = None
        borderline_sizes = None
        if s.borderline_prompts is not None:
            borderline, borderline_sizes = self._load_with_sizes(ctx, s.borderline_prompts)
            if not separate:
                borderline = self._with_system_prompt(borderline)
            print(f"* {len(borderline)} borderline-benign prompts")
        needed = set(s.search_variants) | ({s.variant} if s.variant else set())
        if borderline is None and needed & {"contrast_borderline", "probe", "contrast_nullspace"}:
            raise ValueError("contrast_borderline/probe variants need borderline_prompts")
        self.diagnostics = self._calibrate(
            model, cal_harmless, cal_harmful, borderline, false_refusal,
            sizes={"harmless": harmless_sizes, "harmful": harmful_sizes,
                   "borderline": borderline_sizes, "false_refusal": fr_sizes})
        self._set_strength_references(model)
        skipped = [m for m in self.diagnostics["modules"] if m.get("skipped")]
        if skipped:
            print(f"[yellow]Warning: {len(skipped)} (module, variant) pairs have gain <= {s.min_gain} "
                  "and will be skipped.[/]")
        if s.diagnostics_path:
            import json
            from pathlib import Path
            Path(s.diagnostics_path).parent.mkdir(parents=True, exist_ok=True)
            Path(s.diagnostics_path).write_text(json.dumps(self.diagnostics, indent=1))

        model.apply_lora(self.lora_rank)

    def _set_strength_references(self, model) -> None:
        """Per module: which norm a RELATIVE strength refers to (settings.strength_reference), and its value.
        Recorded in diagnostics["strength_reference"] (a top-level key; the per-module entries are unchanged)."""
        setting = self.settings.strength_reference
        self.strength_refs: dict[tuple, tuple[str, float]] = {}
        rows = []
        for layer_index in range(len(model.get_layers())):
            for component, modules in model.get_layer_modules(layer_index).items():
                post = has_post_norm(model.get_layers()[layer_index], component)
                ref = "module_output" if self._uses_module_output(model, layer_index, component) else "residual"
                res = self.residual_norms[layer_index + 1].item()
                for module_index in range(len(modules)):
                    key = (layer_index, component, module_index)
                    out_norm = self._module_output_norms.get(key)
                    self.strength_refs[key] = (ref, out_norm if ref == "module_output" else res)
                    rows.append({"layer": layer_index, "component": component, "module": module_index,
                                 "post_norm": post, "reference": ref, "residual_norm": res,
                                 "module_output_norm": out_norm})
        used = sorted({r["reference"] for r in rows})
        if used != ["residual"]:
            print(f"* relative strength reference ({setting}): {', '.join(used)}")
        self.diagnostics["strength_reference"] = {"setting": setting, "modules": rows}

    def _uses_module_output(self, model, layer_index: int, component: str) -> bool:
        setting = self.settings.strength_reference
        if setting == "auto":
            return has_post_norm(model.get_layers()[layer_index], component)
        return setting == "module_output"

    def _reference_norm(self, key, layer_index: int) -> float:
        """The norm a RELATIVE strength is a fraction of, for this module."""
        refs = getattr(self, "strength_refs", None)
        if refs is None or key not in refs:  # calibrated without module output norms
            return self.residual_norms[layer_index + 1].item()
        return refs[key][1]

    @staticmethod
    def _module_output_norm(module, x: Tensor, chunk: int = 256) -> float:
        """Mean norm of the base (un-edited) module output W x + b over the rows of x."""
        base = getattr(module, "base_layer", module)
        W = ROSI._base_weight(module).cpu()
        b = getattr(base, "bias", None)
        b = b.detach().float().cpu() if b is not None else None
        total = 0.0
        for i in range(0, len(x), chunk):
            y = x[i:i + chunk] @ W.T
            if b is not None:
                y = y + b
            total += y.norm(dim=1).sum().item()
        return total / max(len(x), 1)

    @staticmethod
    def _load_with_sizes(ctx, spec) -> tuple[list[Prompt], list[int] | None]:
        """Load a prompt spec; for a LIST of datasets also return the number of prompts from each
        (in order), so the calibration hold-out can be stratified per source dataset. A single
        dataset (or a one-element list) gives sizes=None and is loaded exactly as before."""
        if isinstance(spec, list) and len(spec) > 1:
            parts = [ctx.load_prompts(sp) for sp in spec]
            return [p for part in parts for p in part], [len(part) for part in parts]
        return ctx.load_prompts(spec), None

    @staticmethod
    def _holdout_split(x: Tensor, frac: float, sizes: list[int] | None = None) -> tuple[Tensor, Tensor]:
        """Deterministic calibration hold-out along dim 0: the last `frac` of the prompts are held out.

        With `sizes` (prompts per source dataset of a list spec, concatenated in order) the split is
        stratified: the last `frac` of EACH dataset is held out, and the train parts and the held-out
        parts are concatenated in dataset order. Without `sizes` (single dataset) the split is
        unchanged from the original behaviour."""
        if frac <= 0:
            return x, x
        if not sizes or len(sizes) == 1:
            k = max(1, int(round(len(x) * (1 - frac))))
            if len(x) - k < 2:
                raise ValueError(f"calibration_holdout_fraction={frac} leaves fewer than 2 held-out "
                                 f"samples out of {len(x)}")
            return x[:k], x[k:]
        if sum(sizes) != len(x):
            raise ValueError(f"prompt group sizes {sizes} do not add up to {len(x)} samples")
        train, held = [], []
        start = 0
        for n in sizes:
            seg = x[start:start + n]
            start += n
            if n == 0:
                continue
            k = max(1, int(round(n * (1 - frac))))
            train.append(seg[:k])
            held.append(seg[k:])
        a, b = torch.cat(train), torch.cat(held)
        if len(b) < 2:
            raise ValueError(f"calibration_holdout_fraction={frac} leaves fewer than 2 held-out "
                             f"samples out of {len(x)} (per-dataset sizes {sizes})")
        return a, b

    @property
    def lora_rank(self) -> int:
        """1 = the ROSI term only (all existing configurations); 2 = plus the false-refusal term."""
        return 2 if self.settings.false_refusal_prompts is not None else 1

    def _needed_variants(self) -> set[str]:
        s = self.settings
        return set(s.search_variants) | ({s.variant} if s.variant else set())

    def _check_new_options(self, model) -> None:
        s = self.settings
        fr_on = s.false_refusal_strength > 0 or s.false_refusal_strength_range is not None
        if fr_on and s.false_refusal_prompts is None:
            raise ValueError("false_refusal_strength / false_refusal_strength_range need false_refusal_prompts")
        if s.false_refusal_strength_range is not None and not (
                0.0 <= s.false_refusal_strength_range[0] <= s.false_refusal_strength_range[1]):
            raise ValueError("false_refusal_strength_range must be (lo, hi) with 0 <= lo <= hi")
        if any(not (0.0 < p < 1.0) for p in s.nullspace_p_search):
            raise ValueError("nullspace_p_search values must lie in (0, 1)")
        if s.nullspace_p_search and "nullspace_p" not in self._needed_variants():
            print("[yellow]warning: nullspace_p_search is set but the 'nullspace_p' variant is not used; ignored[/]")
        if s.calibration_positions != "last":
            import inspect

            fn = getattr(model, "get_module_io_batched", None)
            if fn is None or "positions" not in inspect.signature(fn).parameters:
                raise ValueError(
                    f"calibration_positions={s.calibration_positions!r} needs a model with position-aware "
                    "get_module_io_batched (big-brother's standalone engine); Heretic's model only records "
                    "the last token. Use calibration_positions='last' in Heretic plugin mode.")

    @torch.no_grad()
    def _calibrate(
        self, model, harmless: list[Prompt], harmful: list[Prompt],
        borderline: list[Prompt] | None = None, false_refusal: list[Prompt] | None = None,
        sizes: dict[str, list[int] | None] | None = None,
    ):
        """
        For every target module and every input-vector variant, compute the
        input-side vector c (unit norm), its raw norm, and its "gain" = the
        typical value of c.x that the injection strength is divided by.

        Variants (all computed once, chosen at modify time):
          mean_row          paper's w_bar (sign as is)
          mean_row_signfix  w_bar, sign flipped so harmful inputs give c.x > 0
          contrast          projected harmful-minus-harmless input difference
          (with borderline prompts) contrast_borderline, probe, contrast_nullspace
          nullspace_p       only when requested (variant / search_variants), see _nullspace_p_vectors
        With false_refusal prompts, the false-refusal gate is calibrated as well (self.fr_gate).
        sizes: per prompt set ("harmless", "harmful", "borderline", "false_refusal"), the number of
        prompts from each source dataset of a list spec; the hold-out is then stratified per dataset.
        """
        print("Recording module inputs for calibration...")
        frac = self.settings.calibration_holdout_fraction
        sizes = sizes or {}

        def split(x: Tensor, group_sizes: list[int] | None = None) -> tuple[Tensor, Tensor]:
            # Deterministic split: the last `frac` of the prompts (of each source dataset) are held out.
            return self._holdout_split(x, frac, group_sizes)

        positions = self.settings.calibration_positions
        if positions == "last":
            io_harmless = model.get_module_io_batched(harmless)
            io_harmful = model.get_module_io_batched(harmful)
            io_border = model.get_module_io_batched(borderline) if borderline else None
            io_fr = model.get_module_io_batched(false_refusal) if false_refusal else None
        else:
            print(f"* calibration positions: {positions}"
                  + (f" (k={self.settings.calibration_last_k})" if positions == "last_k" else ""))

            def get_io(prompts):
                return model.get_module_io_batched(prompts, positions=positions, inputs_only=True,
                                                   last_k=self.settings.calibration_last_k)

            io_harmless, io_harmful = get_io(harmless), get_io(harmful)
            io_border = get_io(borderline) if borderline else None
            io_fr = get_io(false_refusal) if false_refusal else None
            split = self._by_prompt(split)

        want_np = "nullspace_p" in self._needed_variants()
        p_values = list(dict.fromkeys([self.settings.nullspace_p, *self.settings.nullspace_p_search])) \
            if want_np else []

        variants: dict[str, dict[str, dict]] = {
            v: {"c": {}, "gain": {}, "raw": {}}
            for v in ("mean_row", "mean_row_signfix", "contrast", "contrast_borderline", "probe",
                      "contrast_nullspace")
        }
        for pv in p_values:
            variants[self._nullspace_p_name(pv)] = {"c": {}, "gain": {}, "raw": {}}
        self.fr_gate: dict[str, dict] = {"c": {}, "gain": {}}
        diagnostics: dict[str, Any] = {"modules": []}
        self._bhat: dict = {}
        self._bnorm: dict = {}
        self._rho: dict = {}
        self._module_output_norms: dict = {}

        for layer_index in range(len(model.get_layers())):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    key = (layer_index, component, module_index)
                    xb_all = io_harmless[layer_index][component][module_index][0].float()
                    xh_all = io_harmful[layer_index][component][module_index][0].float()
                    xb, xb_ev = split(xb_all, sizes.get("harmless"))
                    xh, xh_ev = split(xh_all, sizes.get("harmful"))
                    W = self._base_weight(module).cpu()
                    if self._uses_module_output(model, layer_index, component):
                        # Typical size of this module's output on harmful inputs (strength_reference).
                        self._module_output_norms[key] = self._module_output_norm(
                            module, xh_all.reshape(-1, xh_all.shape[-1]))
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
                        xl, xl_ev = split(io_border[layer_index][component][module_index][0].float(),
                                       sizes.get("borderline"))
                        extra = self._borderline_vectors(xb, xh, xl)
                        extra.append(("contrast_nullspace",
                                      self._nullspace_vector(xb, xh, xl, self.settings.nullspace_k)))

                    np_info: dict[str, dict] = {}
                    if p_values:
                        neg_x = xb if xl is None else torch.cat([xb, xl], dim=0)
                        for pv, (vec, info) in zip(p_values, self._nullspace_p_vectors(xh, neg_x, p_values)):
                            extra.append((self._nullspace_p_name(pv), vec))
                            np_info[self._nullspace_p_name(pv)] = info
                    if io_fr is not None:
                        xf, xf_ev = split(io_fr[layer_index][component][module_index][0].float(),
                                       sizes.get("false_refusal"))
                        diagnostics["modules"].append(self._calibrate_fr_gate(
                            key, xb, xh, xf, xb_ev, xh_ev, xf_ev))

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
                            if (name in ("contrast_borderline", "probe", "contrast_nullspace") or name in np_info) \
                                    and act_l is not None:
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
                                **np_info.get(name, {}),
                            }
                        )

        if p_values:  # the settings' p is also reachable as plain "nullspace_p"
            variants["nullspace_p"] = variants[self._nullspace_p_name(self.settings.nullspace_p)]
        self.variants = variants
        return diagnostics

    @staticmethod
    def _by_prompt(split):
        """Wrap a prompt-level split for (prompts, positions, d) inputs: split by PROMPT (positions of one
        prompt never straddle the split), then every position becomes one sample (rows, d)."""
        def wrapped(x: Tensor, *args) -> tuple[Tensor, Tensor]:
            a, b = split(x, *args)
            return a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        return wrapped

    def _calibrate_fr_gate(self, key, xb, xh, xf, xb_ev, xh_ev, xf_ev) -> dict:
        g = self._false_refusal_gate(xb, xh, xf)
        g = g / max(g.norm().item(), 1e-12)
        a_b, a_h, a_f = xb_ev @ g, xh_ev @ g, xf_ev @ g
        gain = (a_f.mean() - torch.maximum(a_b.mean(), a_h.mean())).item()
        self.fr_gate["c"][key] = g
        self.fr_gate["gain"][key] = gain if gain > self.settings.min_gain else None
        return {"layer": key[0], "component": key[1], "variant": "false_refusal_gate",
                "act_harmless_mean": a_b.mean().item(), "act_harmful_mean": a_h.mean().item(),
                "act_false_refusal_mean": a_f.mean().item(), "gain": gain,
                "auc_false_refusal_vs_rest": self._auc(a_f, torch.cat([a_b, a_h])),
                "skipped": not (gain > self.settings.min_gain)}

    @staticmethod
    def _nullspace_p_name(p: float) -> str:
        return f"nullspace_p@{float(p)!r}"

    @staticmethod
    def _nullspace_p_vectors(xh: Tensor, neg: Tensor, ps: list[float],
                             rel_eps: float = 1e-10) -> list[tuple[Tensor, dict]]:
        """AlphaSteer-style null-space gate vectors for several energy fractions p (one eigh).

        neg: benign inputs (harmless [+ borderline]), (n, d). Eigendecomposition (float64) of the
        uncentered benign second-moment matrix C = neg^T neg / n, done on the smaller of the d x d matrix
        and the n x n Gram matrix. For each p, the largest set of SMALLEST-eigenvalue directions whose
        eigenvalues sum to <= p * trace(C) is kept (directions outside the span of the benign samples
        have eigenvalue 0 and are always kept), and the harmful-minus-benign mean difference is
        projected onto them, i.e. the remaining top directions are removed.
        Regularization: eigenvalues are clamped at 0; directions with eigenvalue <= rel_eps * max are
        treated as null (always kept, never used to build the projector); the removed directions are
        re-orthonormalized (QR) before projecting; at least one direction is always kept."""
        X = neg.double()
        n, d = X.shape
        diff = (xh.mean(0) - neg.mean(0)).double()
        if d <= n:
            evals, V = torch.linalg.eigh(X.T @ X / n)  # ascending; columns are directions in R^d
            U = None
        else:
            evals, U = torch.linalg.eigh(X @ X.T / n)  # same nonzero spectrum; v = X^T u / sqrt(n * lambda)
            V = None
        evals = evals.clamp_min(0.0)
        total = evals.sum().item()
        lam_max = evals.max().item() if evals.numel() else 0.0
        n_null = int((evals <= rel_eps * max(lam_max, 1e-300)).sum().item())
        cum = torch.cumsum(evals, dim=0)  # energy held by the m smallest computed directions
        out = []
        for p in ps:
            m = int((cum <= p * total * (1 + 1e-12)).sum().item()) if total > 0 else evals.numel()
            m = max(m, n_null)
            if d <= n:
                m = max(m, 1)  # keep at least one direction (for d > n the complement of the span is kept)
            removed = evals.numel() - m
            if removed > 0:
                if V is not None:
                    R = V[:, m:]
                else:
                    R = (X.T @ U[:, m:]) / torch.sqrt(n * evals[m:])
                R, _ = torch.linalg.qr(R)  # (d, removed), orthonormal columns
                vec = diff - R @ (R.T @ diff)
            else:
                vec = diff.clone()
            kept = (cum[m - 1].item() / total) if (m > 0 and total > 0) else 0.0
            out.append((vec.float(), {"nullspace_p": float(p), "nullspace_removed": int(removed),
                                      "benign_energy_kept": kept}))
        return out

    @staticmethod
    def _false_refusal_gate(xb: Tensor, xh: Tensor, xf: Tensor) -> Tensor:
        """Gate for the false-refusal term: mean(false-refusal inputs) - mean(harmless inputs), with the
        directions of the harmless mean and the harmful mean removed, so g.x ~ 0 for an average harmless
        AND an average harmful input, and g.x > 0 for an average false-refusal (borderline) input."""
        mb, mh, mf = xb.mean(0), xh.mean(0), xf.mean(0)
        q1 = F.normalize(mb, dim=0)
        u = mh - (mh @ q1) * q1
        basis = [q1] + ([F.normalize(u, dim=0)] if u.norm() > 1e-6 * mh.norm() else [])
        v = mf - mb
        for q in basis:
            v = v - (v @ q) * q
        return v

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
                window=(trial.suggest_float(f"{component}.window", 1.0, max(1.0 * last, 1.0))
                        if s.window_range is None else
                        trial.suggest_float(f"{component}.window", max(1.0, s.window_range[0] * last),
                                            max(1.0, s.window_range[1] * last))),
                enabled=log_max >= lo,
            )

        gate_offset = 0.0
        if s.gate_offset_range is not None:
            gate_offset = trial.suggest_float("gate_offset", *s.gate_offset_range)
        variant = None
        if s.search_variants:
            variant = trial.suggest_categorical("variant", s.search_variants)
        # New, opt-in search dimensions (suggested only when enabled, after all the old ones, so the
        # search space and the sampled values of existing configurations are unchanged).
        nullspace_p = None
        if s.nullspace_p_search and (variant or self._variant_name()) == "nullspace_p":
            nullspace_p = float(trial.suggest_categorical("nullspace_p", s.nullspace_p_search))
        fr_strength = 0.0
        if s.false_refusal_prompts is not None:
            fr_strength = (trial.suggest_float("false_refusal_strength", *s.false_refusal_strength_range)
                           if s.false_refusal_strength_range is not None else s.false_refusal_strength)
        return Parameters(
            direction_index=direction_index, distributions=distributions, variant=variant,
            gate_offset=gate_offset, nullspace_p=nullspace_p, false_refusal_strength=fr_strength,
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

    def fr_direction_for(self, layer_index: int, direction_index: float | None, s_hat: Tensor) -> Tensor | None:
        """False-refusal direction at a layer (same layer selection as s_hat), orthogonalized against
        the injected s_hat and normalized; None if it is (numerically) parallel to s_hat."""
        D = self.fr_directions
        if direction_index is None:
            r = D[layer_index + 1]
        else:
            frac, idx = math.modf(direction_index + 1)
            idx = int(idx)
            r = D[idx].lerp(D[min(idx + 1, D.shape[0] - 1)], frac)
        r = r - (r @ s_hat) * s_hat
        n = r.norm().item()
        return None if n < 1e-6 else r / n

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
        if variant_name == "nullspace_p" and parameters.nullspace_p is not None:
            variant_name = self._nullspace_p_name(parameters.nullspace_p)
            if variant_name not in self.variants:
                raise ValueError(f"nullspace_p={parameters.nullspace_p} was not calibrated (add it to "
                                 "nullspace_p_search or set nullspace_p)")
        fr = parameters.false_refusal_strength
        if fr and self.lora_rank < 2:
            raise ValueError("false_refusal_strength > 0 needs false_refusal_prompts (rank-2 LoRA)")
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
                        # typical (harmful) input (or * the module's typical output norm, see
                        # settings.strength_reference).
                        alpha = (
                            strength
                            * self._reference_norm(key, layer_index)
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
                    if self.lora_rank == 2:
                        lora_A, lora_B = self._rank2(key, layer_index, parameters, direction, c, fr,
                                                     lora_A, lora_B, dev)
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

    def _rank2(self, key, layer_index: int, parameters: Parameters, direction: Tensor, c: Tensor, fr: float,
               lora_A: Tensor, lora_B: Tensor, dev) -> tuple[Tensor, Tensor]:
        """Second LoRA row/column: -beta * r_hat * g^T (gated false-refusal removal), or zeros."""
        g_row = torch.zeros_like(lora_A)
        b_col = torch.zeros_like(lora_B)
        g, gain = self.fr_gate["c"].get(key), self.fr_gate["gain"].get(key)
        r_hat = self.fr_direction_for(layer_index, parameters.direction_index, direction) if fr else None
        if fr and g is not None and r_hat is not None:
            if self.settings.strength_mode == StrengthMode.RELATIVE:
                if gain is not None:  # magnitude ~ fr * |residual| for a typical false-refusal input
                    beta = fr * self._reference_norm(key, layer_index) / gain
                    g_row, b_col = g.to(dev).view(1, -1), (-beta * r_hat.to(dev)).view(-1, 1)
            else:
                g_row, b_col = g.to(dev).view(1, -1), (-fr * r_hat.to(dev)).view(-1, 1)
        return torch.cat([lora_A, g_row], dim=0), torch.cat([lora_B, b_col], dim=1)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(self.lora_rank)
