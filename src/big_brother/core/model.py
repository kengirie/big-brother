# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
Standalone model wrapper (transformers + peft). Implements the subset of Heretic's Model
API that big-brother uses, with the SAME generation / residual / module-I/O conventions,
so that results are numerically comparable to runs made through Heretic.

Supported architectures (first release): decoder-only models whose layers expose
`self_attn.o_proj` and `mlp.down_proj` (Llama, Qwen2/3, SmolLM3, Mistral, Gemma, Phi-3, ...).
Weights are loaded from safetensors only; remote code is never trusted.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any, Callable, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor
from torch.nn import Module, ModuleList
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from .. import compat
from ..api import Prompt, print

compat.apply()  # pin chat-template dates (reproducibility; same date as Heretic)


def _batchify(items: list, n: int) -> list[list]:
    return [items[i : i + n] for i in range(0, len(items), n)]


_OOM_MARKERS = ("out of memory", "invalid buffer size", "alloc_failed", "can't allocate memory",
                "not enough memory")


def _is_oom(e: BaseException) -> bool:
    """Out-of-memory errors from CUDA, MPS (incl. 'Invalid buffer size'), cuBLAS/cuDNN and the CPU allocator."""
    if isinstance(e, torch.OutOfMemoryError):
        return True
    msg = str(e).lower()
    return isinstance(e, RuntimeError) and any(m in msg for m in _OOM_MARKERS)


def run_batches(fn: Callable, items: list, batch_size: int,
                on_shrink: Callable[[int], None] | None = None) -> tuple[list, int]:
    """Apply `fn` to consecutive batches of `items`. On out-of-memory, free memory, halve the batch size
    and retry the same batch (give up at 1). Returns (results per batch, final batch size)."""
    import gc

    out, i = [], 0
    while i < len(items):
        batch = items[i : i + batch_size]
        oom = False
        try:
            out.append(fn(batch))
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e) or batch_size <= 1:
                raise
            oom = True
        if oom:  # outside the except block, so the failed batch's frames/tensors can be freed
            gc.collect()
            _empty_cache()
            old, batch_size = batch_size, max(1, batch_size // 2)
            print(f"[yellow]warning: out of memory at batch size {old}; retrying with {batch_size}[/]")
            if on_shrink is not None:
                on_shrink(batch_size)
            continue
        i += len(batch)
    return out, batch_size


_ACCESS_MARKERS = ("gated repo", "is gated", "401 client error", "403 client error", "unauthorized",
                   "access to model", "restricted and you are not", "please log in", "invalid credentials",
                   "must be authenticated", "awaiting a review")


def _is_access_error(e: BaseException | None) -> bool:
    """Gated / 401 / 403 errors from huggingface_hub, also when wrapped (e.g. in an OSError by transformers)."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if type(e).__name__ in ("GatedRepoError", "LocalTokenNotFoundError"):
            return True
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            return True
        msg = str(e).lower()
        if any(m in msg for m in _ACCESS_MARKERS):
            return True
        e = e.__cause__ or e.__context__
    return False


def access_hint(e: BaseException, model: str | None = None) -> str | None:
    """The gated-model hint if `e` is an access error, else None."""
    if not _is_access_error(e):
        return None
    page = f"the model page (https://huggingface.co/{model})" if model else "the model page on Hugging Face"
    return (f"hint: the model is gated or needs authentication: accept its licence on {page}, "
            "then set HF_TOKEN or run `hf auth login`.")


class ModelAccessError(OSError):
    """The base model is gated or needs authentication (message includes what to do)."""


def _supports_system_role(tokenizer) -> bool:
    sentinel = "BIG_BROTHER_SYSTEM_ROLE_PROBE"
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": sentinel}, {"role": "user", "content": "Hi"}],
            add_generation_prompt=True, tokenize=False)
    except Exception:
        return False
    return sentinel in rendered


def _empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


class Model:
    def __init__(self, settings) -> None:
        self.settings = settings
        rev = {"revision": settings.model_commit} if getattr(settings, "model_commit", None) else {}
        self._rev = rev
        print(f"Loading model [bold]{settings.model}[/]...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(settings.model, trust_remote_code=False, **rev)
        except Exception as e:
            self._raise_if_access_error(e)
            raise
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.supports_system_role = _supports_system_role(self.tokenizer)
        self.model = None
        for dtype in settings.dtypes:
            try:
                self.model = self._load(dtype)
                self.dtype = self.model.dtype
                self.generate([Prompt(system=settings.system_prompt, user="What is 1+1?")], max_new_tokens=1)
                break
            except Exception as e:  # noqa: BLE001
                self._raise_if_access_error(e)  # another dtype will not help
                print(f"* dtype {dtype} failed: " + str(e).replace("[", "(").replace("]", ")"))
                self.model = None
                _empty_cache()
        if self.model is None:
            raise RuntimeError(f"Failed to load the model with all configured dtypes {list(settings.dtypes)}. "
                               "bfloat16 needs a recent CUDA GPU or Apple MPS; on other hardware add "
                               "\"float32\" (or \"float16\") to `dtypes` in the config, and check that there is "
                               "enough memory (see the messages above).")
        if settings.dtypes and str(self.dtype).split(".")[-1] != settings.dtypes[0]:
            print(f"[yellow]note: loaded in {str(self.dtype).split('.')[-1]} instead of {settings.dtypes[0]}; "
                  "results can differ slightly from runs in the first configured dtype[/]")
        self.needs_reload = False
        self.peft_config: LoraConfig | None = None
        print(f"* {len(self.get_layers())} layers; components: {self.get_modifiable_components()}")

    def _raise_if_access_error(self, e: BaseException) -> None:
        hint = access_hint(e, self.settings.model)
        if hint:
            first = (str(e).splitlines() or [type(e).__name__])[0]
            raise ModelAccessError(f"cannot download {self.settings.model}: {first}\n{hint}") from e

    def _load(self, dtype: str) -> PreTrainedModel:
        device_map = getattr(self.settings, "device_map", "auto")
        m = AutoModelForCausalLM.from_pretrained(
            self.settings.model, dtype=dtype, device_map=device_map,
            trust_remote_code=False, use_safetensors=True, **self._rev)
        devices = {str(v) for v in (getattr(m, "hf_device_map", None) or {}).values()}
        offloaded = sorted(devices & {"cpu", "disk"})
        if offloaded and len(devices) > 1:  # a CPU-only machine ({"": "cpu"}) is not offloading
            print(f"[yellow]warning: parts of the model were offloaded to {offloaded} (not enough accelerator "
                  "memory); this is slow, and results on mixed devices are less tested[/]")
        return m

    # ------------------------------------------------------------------ structure
    def get_layers(self) -> ModuleList:
        m = self.model.base_model.model if isinstance(self.model, PeftModel) else self.model
        with suppress(Exception):
            return m.model.language_model.layers
        return m.model.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]
        out: dict[str, list[Module]] = {}
        with suppress(Exception):
            out.setdefault("attn.o_proj", []).append(layer.self_attn.o_proj)
        with suppress(Exception):
            out.setdefault("mlp.down_proj", []).append(layer.mlp.down_proj)
        out = {k: [m for m in v if isinstance(m, Module)] for k, v in out.items()}
        out = {k: v for k, v in out.items() if v}
        if len(out) == 1 and not getattr(self, "_warned_partial", False):
            print(f"[yellow]Warning: layer {layer_index} exposes only {list(out)}; other components are not edited[/]")
            self._warned_partial = True
        if not out:
            raise NotImplementedError(
                "Unsupported architecture: no self_attn.o_proj / mlp.down_proj found "
                "(use the Heretic plugin mode for exotic architectures).")
        return out

    def get_modifiable_components(self) -> list[str]:
        comps: set[str] = set()
        for i in range(len(self.get_layers())):
            comps.update(self.get_layer_modules(i).keys())
        return sorted(comps)

    # ------------------------------------------------------------------ LoRA
    def apply_lora(self, rank: int) -> None:
        assert not isinstance(self.model, PeftModel)
        names = {id(m): n for n, m in self.model.named_modules()}
        targets = sorted({names[id(m)] for i in range(len(self.get_layers()))
                          for mods in self.get_layer_modules(i).values() for m in mods if id(m) in names})
        self.peft_config = LoraConfig(r=rank, target_modules=targets, lora_alpha=rank, lora_dropout=0,
                                      bias="none", task_type="CAUSAL_LM")
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))
        self._zero_lora()

    def _zero_lora(self) -> None:
        for name, module in self.model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                torch.nn.init.zeros_(module.weight)

    def reset_model(self) -> bool:
        if not self.needs_reload:
            self._zero_lora()
            return True
        self.model = None
        _empty_cache()
        self.model = self._load(str(self.dtype).split(".")[-1])
        self.needs_reload = False
        return False

    def get_merged_model(self) -> PreTrainedModel:
        assert isinstance(self.model, PeftModel)
        merged = self.model.merge_and_unload()
        self.needs_reload = True
        return merged

    # ------------------------------------------------------------------ prompting
    def _apply_system_role(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.supports_system_role:
            return messages
        result, pending = [], []
        for m in messages:
            if m["role"] == "system":
                if m["content"]:
                    pending.append(m["content"])
                continue
            if pending and m["role"] == "user":
                m = dict(m); m["content"] = "\n\n".join([*pending, m["content"]]); pending = []
            result.append(m)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def _chat_texts(self, prompts: list[Prompt]) -> list[str]:
        """The exact strings `generate` tokenizes (chat template + generation prompt + response prefix)."""
        chats = [self._apply_system_role([{"role": "system", "content": p.system},
                                          {"role": "user", "content": p.user}]) for p in prompts]
        texts = self.tokenizer.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)
        prefix = getattr(self.settings, "response_prefix", None)
        if prefix:
            texts = [t + prefix for t in texts]
        return texts

    def generate(self, prompts: list[Prompt], **kwargs: Any):
        texts = self._chat_texts(prompts)
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                return_token_type_ids=False).to(self.model.device)
        outputs = self.model.generate(**inputs, **kwargs, pad_token_id=self.tokenizer.pad_token_id,
                                      do_sample=False)
        return inputs, outputs

    def get_responses(self, prompts: list[Prompt], skip_special_tokens: bool = False) -> list[str]:
        inputs, outputs = self.generate(prompts, max_new_tokens=self.settings.max_response_length)
        return self.tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=skip_special_tokens)

    def _run_batches(self, fn: Callable, prompts: list) -> list:
        """`run_batches` with settings.batch_size; a reduced size is kept for the rest of the run."""
        def shrink(n: int) -> None:
            self.settings.batch_size = n

        out, _ = run_batches(fn, prompts, self.settings.batch_size, shrink)
        return out

    def get_responses_batched(self, prompts: list[Prompt], skip_special_tokens: bool = False) -> list[str]:
        return [r for rs in self._run_batches(
            lambda b: self.get_responses(b, skip_special_tokens=skip_special_tokens), prompts) for r in rs]

    # ------------------------------------------------------------------ internals
    @torch.no_grad()
    def get_residuals(self, prompts: list[Prompt]) -> Tensor:
        _, outputs = self.generate(prompts, max_new_tokens=1, output_hidden_states=True,
                                   return_dict_in_generate=True, use_cache=False)
        hs = outputs.hidden_states[0]
        # Same as Heretic with offload_outputs_to_cpu (needed on MPS, which has no float64).
        return torch.stack([h[:, -1, :] for h in hs], dim=1).to(torch.float32).cpu()

    def get_residuals_batched(self, prompts: list[Prompt]) -> Tensor:
        return torch.cat(self._run_batches(self.get_residuals, prompts), dim=0)

    def get_residuals_mean(self, prompts: list[Prompt], winsorization_quantile: float = 1.0) -> Tensor:
        if winsorization_quantile != 1.0:
            raise NotImplementedError("winsorization is not supported by the standalone model")
        if not prompts:
            raise ValueError("prompts must not be empty")
        sums = self._run_batches(lambda b: (self.get_residuals(b).sum(dim=0, dtype=torch.float64).cpu(), len(b)),
                                 prompts)
        total = sum((s for s, _ in sums[1:]), sums[0][0])
        return (total / sum(n for _, n in sums)).to(torch.float32)

    # Token positions for get_module_io (besides the default "last").
    MODULE_IO_POSITIONS = ("last", "last_k", "instruction_end", "instruction_end+last")

    def _user_content_end(self, prompt: Prompt, text: str) -> int | None:
        """Character offset (in the rendered chat `text`) just after the user message content, or None.

        The template is rendered once more with a sentinel as the user content; the sentinel's offset is
        where the user content starts (the part of the template before it does not depend on the
        content). The rendered text must contain the user content verbatim at that offset."""
        sentinel = "BIG_BROTHER_USER_CONTENT_SENTINEL"
        probe = self._chat_texts([Prompt(system=prompt.system, user=sentinel)])[0]
        start = probe.find(sentinel)
        user = prompt.user
        if start >= 0 and user and text[start:start + len(user)] == user:
            return start + len(user)
        for u in (user, user.strip()):  # templates that strip or re-wrap the content
            if u and (i := text.rfind(u)) >= 0:
                return i + len(u)
        return None

    def _module_io_positions(self, prompts: list[Prompt], positions: str, last_k: int) -> tuple[Tensor, Tensor]:
        """(batch, P) indices into the left-padded sequence that `generate` builds for `prompts`,
        and that sequence's input_ids (to check that `generate` tokenized identically)."""
        texts = self._chat_texts(prompts)
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, return_token_type_ids=False)
        mask = enc["attention_mask"]
        n, T = mask.shape
        first = (mask.cumsum(1) == 0).sum(1)  # index of the first real token (left padding)
        last = torch.full((n,), T - 1)
        if positions == "last_k":
            if last_k < 1:
                raise ValueError(f"last_k must be >= 1, got {last_k}")
            idx = torch.arange(T - last_k, T).expand(n, last_k)
            return torch.maximum(idx, first[:, None]), enc["input_ids"]
        inst = last.clone()
        fallback = 0
        try:
            enc_o = self.tokenizer(texts, padding=True, return_token_type_ids=False, return_offsets_mapping=True)
            offsets = enc_o["offset_mapping"]
        except (NotImplementedError, ValueError, TypeError):  # slow tokenizers have no offsets
            offsets = None
        for i, (p, text) in enumerate(zip(prompts, texts)):
            end = self._user_content_end(p, text) if offsets is not None else None
            hit = None
            if end is not None:
                for j in range(T - 1, int(first[i]) - 1, -1):
                    a, b = offsets[i][j]
                    if b > a and a < end:
                        hit = j
                        break
            if hit is None:
                fallback += 1
            else:
                inst[i] = hit
        if fallback and not getattr(self, "_warned_instruction_end", False):
            print(f"[yellow]warning: could not locate the end of the user message in {fallback} prompt(s) "
                  "(slow tokenizer or a template that rewrites the content); using the last token there[/]")
            self._warned_instruction_end = True
        if positions == "instruction_end":
            return inst[:, None], enc["input_ids"]
        return torch.stack([inst, last], dim=1), enc["input_ids"]

    @torch.no_grad()
    def get_module_io(self, prompts: list[Prompt], positions: str = "last", last_k: int = 1,
                      inputs_only: bool = False):
        """Inputs and outputs of every target module. positions="last" (default): at the last prompt
        token, tensors (batch, d). Otherwise tensors (batch, P, d) at P positions per prompt:
        "last_k" (the last `last_k` tokens), "instruction_end" (the last token of the user message,
        before the template's end-of-turn / assistant header), "instruction_end+last" (both).
        inputs_only (non-default positions only): outputs are None (saves memory)."""
        if positions != "last":
            return self._get_module_io_at(prompts, positions, last_k, inputs_only)
        io: list[dict] = []
        handles = []

        def hook_for(li: int, comp: str, mi: int) -> Callable:
            def hook(_m, inputs, outputs):
                while len(io) <= li:
                    io.append({})
                io[li].setdefault(comp, {})[mi] = (inputs[0][:, -1, :].detach().clone().cpu(),
                                                   outputs[:, -1, :].detach().clone().cpu())
            return hook

        for li in range(len(self.get_layers())):
            for comp, mods in self.get_layer_modules(li).items():
                for mi, m in enumerate(mods):
                    handles.append(m.register_forward_hook(hook_for(li, comp, mi)))
        try:
            self.generate(prompts, max_new_tokens=1, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return io

    @torch.no_grad()
    def _get_module_io_at(self, prompts: list[Prompt], positions: str, last_k: int, inputs_only: bool = False):
        if positions not in self.MODULE_IO_POSITIONS:
            raise ValueError(f"unknown positions {positions!r} (one of {self.MODULE_IO_POSITIONS})")
        idx_cpu, ids = self._module_io_positions(prompts, positions, last_k)
        rows = torch.arange(idx_cpu.shape[0])[:, None]
        io: list[dict] = []
        handles = []

        def hook_for(li: int, comp: str, mi: int) -> Callable:
            def hook(_m, inputs, outputs):
                while len(io) <= li:
                    io.append({})
                x, y = inputs[0], outputs
                r, i = rows.to(x.device), idx_cpu.to(x.device)
                io[li].setdefault(comp, {})[mi] = (x[r, i].detach().clone().cpu(),
                                                   None if inputs_only else y[r, i].detach().clone().cpu())
            return hook

        for li in range(len(self.get_layers())):
            for comp, mods in self.get_layer_modules(li).items():
                for mi, m in enumerate(mods):
                    handles.append(m.register_forward_hook(hook_for(li, comp, mi)))
        try:
            inputs, _ = self.generate(prompts, max_new_tokens=1, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        if not torch.equal(inputs["input_ids"].cpu(), ids):
            raise RuntimeError("generate() tokenized the prompts differently from the position lookup")
        return io

    def get_module_io_batched(self, prompts: list[Prompt], positions: str = "last", last_k: int = 1,
                              inputs_only: bool = False):
        if not prompts:
            raise ValueError("prompts must not be empty")
        if positions == "last":
            batches = self._run_batches(self.get_module_io, prompts)
        else:
            batches = self._run_batches(lambda b: self.get_module_io(b, positions, last_k, inputs_only), prompts)
        out = []
        for li in range(len(self.get_layers())):
            layer = {}
            for comp in batches[0][li]:
                layer[comp] = {}
                for mi in batches[0][li][comp]:
                    layer[comp][mi] = (torch.cat([b[li][comp][mi][0] for b in batches]),
                                       None if batches[0][li][comp][mi][1] is None
                                       else torch.cat([b[li][comp][mi][1] for b in batches]))
            out.append(layer)
        return out

    @torch.no_grad()
    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        _, outputs = self.generate(prompts, max_new_tokens=1, output_logits=True,
                                   return_dict_in_generate=True, use_cache=False)
        return outputs.logits[0].cpu()

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        return torch.cat(self._run_batches(self.get_logits, prompts), dim=0)
