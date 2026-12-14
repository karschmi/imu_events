"""
What every stage config is built from: the repo paths, the validators that make
override values usable, and `ConfigBase` - the BaseSettings subclass that wires
up the preset source and carries the handful of fields no single stage owns.

The stage configs in this package (data, train, eval) all inherit from
`ConfigBase`, so they share one alias scheme and one order of precedence; see
`config/__init__.py` for the whole picture. Named presets live in
`config/presets.py`.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

# The pipeline steps import `processing` and `models` from src/, and they are
# imported lazily inside functions, so src/ has to be importable by then.
for _path in (REPO_ROOT, SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from pydantic import (  # noqa: E402
    AliasChoices,
    BaseModel,
    BeforeValidator,
    Field,
    field_validator,
)
from pydantic_settings import (  # noqa: E402
    BaseSettings,
    InitSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from .presets import PRESETS  # noqa: E402

__all__ = [
    "BaseModel",
    "ConfigBase",
    "DEFAULT_CONFIG",
    "PRESETS",
    "Field",
    "NoneableInt",
    "REPO_ROOT",
    "RUNS_DIR",
    "RepoPath",
    "SRC_DIR",
    "StrList",
    "config_source",
    "resolve_config_overrides",
    "resolve_path",
]

DEFAULT_CONFIG = "prezi_600"
RUNS_DIR = REPO_ROOT / "runs"


# --------------------------------------------------------------------------
# path handling
# --------------------------------------------------------------------------
def resolve_path(raw: str | os.PathLike) -> Path:
    """Anchor a config path at the repo root, dropping notebook-relative '..'."""
    path = Path(str(raw).replace("\\", "/"))
    if path.is_absolute():
        return path
    parts = [p for p in path.parts if p not in ("..", ".")]
    return (REPO_ROOT / Path(*parts)).resolve() if parts else REPO_ROOT


RepoPath = Annotated[Path, BeforeValidator(resolve_path)]


def _none_if_blank(value: Any) -> Any:
    """Presets spell an absent value `None`, which would otherwise read as a string."""
    if isinstance(value, str) and value.strip().lower() in {"none", "null", ""}:
        return None
    return value


NoneableInt = Annotated[int | None, BeforeValidator(_none_if_blank)]


def _as_list(value: Any) -> Any:
    """Accept a JSON array, or a comma/space separated string, as a list."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.startswith("["):
        return json.loads(text)
    return [item for item in text.replace(",", " ").split() if item]


StrList = Annotated[list[str], NoDecode, BeforeValidator(_as_list)]


def resolve_config_overrides(name: str | os.PathLike) -> dict:
    """The override dict for a preset name (prezi_600) or a config.json snapshot."""
    text = str(name)
    if text.endswith(".json"):
        path = Path(text)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    if text in PRESETS:
        return PRESETS[text]
    available = ", ".join(sorted(PRESETS))
    raise SystemExit(
        f"Config '{name}' not found - it is neither a known preset nor a config.json snapshot.\n"
        f"Available presets: {available}\n"
        f"Set IMU_CONFIG to one of those names."
    )


# `config` is chicken and egg: it decides which preset is read, so it is
# resolved before the sources are built rather than through them.
_CONFIG_OVERRIDE: str | None = None


@contextmanager
def config_source(name: str | os.PathLike):
    """Build a config from a specific preset or snapshot, ignoring IMU_CONFIG."""
    global _CONFIG_OVERRIDE
    previous, _CONFIG_OVERRIDE = _CONFIG_OVERRIDE, str(name)
    try:
        yield
    finally:
        _CONFIG_OVERRIDE = previous


# --------------------------------------------------------------------------
# the base every stage config inherits
# --------------------------------------------------------------------------
class ConfigBase(BaseSettings):
    """Alias scheme, preset source, and the fields every stage reads."""

    model_config = SettingsConfigDict(
        env_prefix="IMU_",
        env_nested_delimiter="__",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- which preset or snapshot backs this object ---
    config: str = Field(
        default=DEFAULT_CONFIG,
        validation_alias=AliasChoices("IMU_CONFIG", "config"),
        description="preset name in config/presets.py, or a path to a config.json snapshot",
    )

    # --- project metadata (preset top level) ---
    project_name: str = Field(
        default="IMU Hockey Classification",
        validation_alias=AliasChoices("IMU_PROJECT_NAME", "project_name"),
    )
    run_name: str = Field(
        default="base",
        validation_alias=AliasChoices("IMU_RUN_NAME", "run_name"),
    )
    base_dir: RepoPath = Field(
        default=REPO_ROOT / "data" / "prezi",
        validation_alias=AliasChoices("IMU_BASE_DIR", "base_dir"),
        description="where the npz variants are written",
    )
    sessions: StrList = Field(
        default_factory=lambda: ["1", "2", "3", "4", "5", "6"],
        validation_alias=AliasChoices("IMU_SESSIONS", "sessions"),
        description='sessions to process, e.g. IMU_SESSIONS="1 2 3"',
    )

    # --- orchestration; run.sh reads this one ---
    steps: StrList = Field(
        default_factory=lambda: ["align", "data", "train", "eval"],
        validation_alias=AliasChoices("IMU_STEPS", "steps"),
        description="which pipeline steps run.sh executes",
    )

    @field_validator("sessions", mode="after")
    @classmethod
    def _sessions_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("no sessions selected - set IMU_SESSIONS or fix the config")
        return value

    @property
    def config_name(self) -> str:
        """The preset's bare name, which also names the run folders (prezi_600)."""
        return Path(str(self.config)).stem

    # --- sources: init > env > .env > preset/snapshot > defaults ---
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        selected = _CONFIG_OVERRIDE or os.environ.get("IMU_CONFIG") or DEFAULT_CONFIG
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            InitSettingsSource(settings_cls, init_kwargs=resolve_config_overrides(selected)),
        )
