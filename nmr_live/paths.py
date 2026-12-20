"""Centralized workspace and cache directory resolution for NMR Live."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]


def _resolve_cache_root(
    pkg_root: Path = PKG_ROOT,
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> Path:
    """Resolve the cache root, falling back to the OS user cache for wheel installs."""
    environ = os.environ if env is None else env
    env_cache_dir = environ.get("NMR_CACHE_DIR", "").strip()
    if env_cache_dir:
        return Path(env_cache_dir).expanduser()

    if (pkg_root / "pyproject.toml").is_file():
        return pkg_root / ".cache"

    sys_platform = sys.platform if platform is None else platform
    home_dir = Path.home() if home is None else home
    if sys_platform == "darwin":
        return home_dir / "Library" / "Caches" / "nmr-live"

    xdg_cache_home = environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache_home:
        return Path(xdg_cache_home).expanduser() / "nmr-live"
    return home_dir / ".cache" / "nmr-live"


CACHE_ROOT = _resolve_cache_root(PKG_ROOT)
MODELS_DIR = CACHE_ROOT / "models"
TOOLS_DIR = CACHE_ROOT / "tools"
BUILD_DIR = CACHE_ROOT / "build"

TAEV_CACHE_DIR = MODELS_DIR / "taehv"
LIGHTVAE_CACHE_DIR = MODELS_DIR / "lightvae"
LIGHTVAE_PRO_CACHE_DIR = Path(
    os.environ.get("NMR_LIGHTVAE_PRO_CACHE_DIR", str(MODELS_DIR / "lightvae_pro"))
).expanduser()
ENHANCER_CACHE_DIR = MODELS_DIR / "enhancer"
SELF_FORCING_DIR = MODELS_DIR / "self_forcing"
UMT5_MLX_DIR = MODELS_DIR / "umt5_mlx_4bit"
FASTMETAL_MODEL_DIR = MODELS_DIR / "FastMetal-1.3B-QAD"
FASTVIDEO_DIR = TOOLS_DIR / "FastVideo"
PROMPT_CACHE_DIR = MODELS_DIR / "prompt_embeds"

ASSETS_DIR = PKG_ROOT / "assets"
DEFAULT_DEMOS_DIR = ASSETS_DIR / "demos"
