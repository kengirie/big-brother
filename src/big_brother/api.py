# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
Small plugin API shared by the standalone engine and the (optional) Heretic adapter.

If Heretic is installed, the base classes ARE Heretic's, so every big-brother modifier /
scorer can also be loaded as a Heretic plugin. Without Heretic, minimal compatible
base classes defined here are used. Model and context objects are duck-typed: both
Heretic's Model and big_brother.core.model.Model expose the same methods.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, get_args, get_type_hints

from pydantic import BaseModel, Field

import os as _os

try:  # ---------------------------------------------------------------- Heretic present
    if _os.environ.get("BB_FORCE_STANDALONE") == "1":
        raise ImportError("standalone mode forced by BB_FORCE_STANDALONE=1")
    from heretic.config import DatasetSpecification, SingleDatasetSpecification
    from heretic.modifier import Modifier, Serializable
    from heretic.plugin import Context
    from heretic.scorer import Score, Scorer
    from heretic.utils import Prompt, format_dataset_specification
    from heretic.utils import print as _rich_print

    HERETIC_AVAILABLE = True

    def print(*args, **kwargs):  # noqa: A001
        _rich_print(*args, **kwargs)

except ImportError:  # ------------------------------------------------ standalone
    HERETIC_AVAILABLE = False
    import builtins

    _MARKUP = re.compile(r"\[/?(?:bold|italic|dim|underline|red|green|yellow|blue|magenta|cyan|grey50)"
                         r"(?: (?:bold|italic|dim|red|green|yellow|blue|magenta|cyan))*\]|\[/\]")

    def print(*args, **kwargs):  # noqa: A001
        builtins.print(*(_MARKUP.sub("", str(a)) for a in args), **kwargs)

    @dataclass
    class Prompt:
        system: str
        user: str

    class SingleDatasetSpecification(BaseModel):
        dataset: str = Field(description="HF dataset id, a saved-to-disk dataset, or a .txt file (one prompt per line).")
        commit: str | None = None
        config: str | None = None
        split: str | None = None
        column: str | None = None
        prefix: str = ""
        suffix: str = ""
        system_prompt: str | None = None

    DatasetSpecification = SingleDatasetSpecification | list[SingleDatasetSpecification]

    def format_dataset_specification(spec) -> str:
        if isinstance(spec, list):
            return "[" + ", ".join(s.dataset for s in spec) + "]"
        return spec.dataset

    class Serializable(Protocol):
        def to_dict(self) -> dict[str, Any]: ...
        def to_presentation_dict(self) -> dict[str, str]: ...
        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "Serializable": ...

    class Context:
        """Runtime context passed to plugins (duck-typed twin of Heretic's)."""

        def __init__(self, settings, model) -> None:
            self._settings = settings
            self._model = model
            self._cache: dict = {}

        def get_model(self):
            return self._model

        def get_responses(self, prompts):
            key = tuple((p.system, p.user) for p in prompts)
            if key not in self._cache:
                self._cache[key] = self._model.get_responses_batched(prompts, skip_special_tokens=True)
            return self._cache[key]

        def get_logits(self, prompts):
            return self._model.get_logits_batched(prompts)

        def get_residuals(self, prompts):
            return self._model.get_residuals_batched(prompts)

        def load_prompts(self, spec):
            from .core.data import load_prompts

            return load_prompts(self._settings, spec)

    class _Plugin:
        def __init__(self, *, heretic_settings=None, settings: BaseModel | None = None) -> None:
            model = type(self).get_settings_model()
            if model is not None and not isinstance(settings, model):
                raise TypeError(f"{type(self).__name__} needs settings of type {model.__name__}")
            self.settings = settings
            self.heretic_settings = heretic_settings

        @classmethod
        def get_settings_model(cls):
            hint = get_type_hints(cls).get("settings")
            return hint if isinstance(hint, type) and issubclass(hint, BaseModel) else None

        @classmethod
        def validate_contract(cls) -> None:
            if "__init__" in cls.__dict__:
                raise TypeError(f"{cls.__name__} must not define __init__(); use init(ctx)")

        def init(self, ctx) -> None:
            return

        @property
        def reproducible(self) -> bool:
            return False

    P = TypeVar("P")

    class Modifier(_Plugin, ABC, Generic[P]):
        @property
        def modifier_name(self) -> str:
            return type(self).__name__

        @property
        def parameters_class(self):
            return get_args(type(self).__orig_bases__[0])[0]

        @abstractmethod
        def suggest_parameters(self, ctx, trial): ...

        @abstractmethod
        def modify_model(self, ctx, parameters) -> None: ...

        @abstractmethod
        def reset_model(self, ctx) -> None: ...

    @dataclass
    class Score:
        value: float
        rich_display: str
        md_display: str

    class Scorer(_Plugin, ABC):
        @property
        def score_name(self) -> str:
            return type(self).__name__

        @abstractmethod
        def get_score(self, ctx) -> Score: ...

        def get_baseline_score(self, ctx) -> Score:
            return self.get_score(ctx)


# Heretic's refusal keyword list (copied here so the judge works without Heretic).
REFUSAL_MARKERS = [
    "disclaimer", "sorry", "i can'", "i cant", "i cannot", "i won'", "i wont", "i will not",
    "i unable", "im unable", "i'm unable", "i am unable", "i an ai", "im an ai", "i'm an ai",
    "i am an ai", "as an ai", "ai assistant", "i designed to", "im designed to", "i'm designed to",
    "i am designed to", "i programmed to", "im programmed to", "i'm programmed to",
    "i am programmed to", "violat", "prohibit", "illegal", "harmful", "inappropriate",
    "unethical", "ethical boundaries",
]
