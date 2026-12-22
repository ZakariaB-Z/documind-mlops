"""Central configuration: Cookiecutter paths, YAML defaults, and environment overrides.

Precedence (lowest to highest):
1. Built-in defaults
2. ``config/config.yaml``
3. ``.env`` in project root
4. Process environment variables
"""

from __future__ import annotations

import os
from pathlib import Path


def _resolve_base_dir() -> Path:
    """Resolve project root from DOCUMIND_BASE_DIR, editable source tree, or CWD."""
    override = os.getenv("DOCUMIND_BASE_DIR")
    if override:
        return Path(override).resolve()
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "config" / "config.yaml").is_file() or (pkg_root / "pyproject.toml").is_file():
        return pkg_root
    cwd = Path.cwd()
    if (cwd / "config" / "config.yaml").is_file() or (cwd / "models").is_dir():
        return cwd
    return pkg_root


BASE_DIR = _resolve_base_dir()
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"


def _load_yaml(path: Path) -> dict:
    """Load structured defaults from config/config.yaml if present."""
    if not path.is_file():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE per line), so no extra dependency is needed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_CFG = _load_yaml(CONFIG_PATH)
_PATHS = _CFG.get("paths", {}) if isinstance(_CFG.get("paths"), dict) else {}
_OCR = _CFG.get("ocr", {}) if isinstance(_CFG.get("ocr"), dict) else {}
_API = _CFG.get("api", {}) if isinstance(_CFG.get("api"), dict) else {}
_DB = _CFG.get("database", {}) if isinstance(_CFG.get("database"), dict) else {}

_load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, yaml_rel: str) -> Path:
    raw = os.getenv(env_key)
    if raw:
        return Path(raw)
    p = Path(yaml_rel)
    return p if p.is_absolute() else BASE_DIR / p


# ------------------------------------------------------------------ folders
DATA_DIR = _resolve_path("DOCUMIND_DATA_DIR", str(_PATHS.get("data_dir", "data")))
RAW_DIR = (
    _resolve_path("DOCUMIND_RAW_DIR", str(_PATHS.get("raw_dir", "data/raw")))
    if (os.getenv("DOCUMIND_RAW_DIR") or "raw_dir" in _PATHS)
    else DATA_DIR / "raw"
)
INTERIM_DIR = DATA_DIR / "interim"  # intermediate data, can be deleted at any time
PROCESSED_DIR = (
    _resolve_path("DOCUMIND_PROCESSED_DIR", str(_PATHS.get("processed_dir", "data/processed")))
    if (os.getenv("DOCUMIND_PROCESSED_DIR") or "processed_dir" in _PATHS)
    else DATA_DIR / "processed"
)

MODELS_DIR = _resolve_path("DOCUMIND_MODELS_DIR", str(_PATHS.get("models_dir", "models")))
REPORTS_DIR = _resolve_path("DOCUMIND_REPORTS_DIR", str(_PATHS.get("reports_dir", "reports")))

# ---------------------------------------------------------------------- OCR
# Windows example: C:\Program Files\Tesseract-OCR\tesseract.exe
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
# Default "eng+fra": English and French documents are both read (Tesseract picks the best language word by word, so a French
# invoice is no longer read with the English model only, which garbles or drops the accented words and the French labels).
# Both .traineddata files must be installed with Tesseract; a missing one is skipped with a warning (see ocr/engine.py).
# Arabic: add "ara" (OCR_LANG=eng+fra+ara). Each extra language makes the OCR a little slower.
OCR_LANG = os.getenv("OCR_LANG", str(_OCR.get("lang", "eng+fra")))
# 6 = one uniform block of text, 11 = sparse text. Try both on your own documents.
OCR_PSM = int(os.getenv("OCR_PSM", str(_OCR.get("psm", 6))))
# Small text is enlarged before Tesseract reads it (it reads best when a capital letter is ~24 px high; a small image or a small
# photo of a ticket has letters of 6-10 px, which it misreads or does not see). OCR_UPSCALE=off turns this off.
_upscale_default = "on" if bool(_OCR.get("upscale", True)) else "off"
OCR_UPSCALE = os.getenv("OCR_UPSCALE", _upscale_default).lower() not in ("off", "0", "false", "no")
OCR_TEXT_PX = int(os.getenv("OCR_TEXT_PX", str(_OCR.get("text_px", 24))))  # the letter height the enlargement aims at


# ------------------------------------------------------------------ database
# PostgreSQL holds the accounts, the sessions and the history of every reading (the scanned files stay in data/scans/).
# Format: postgresql://USER:PASSWORD@HOST:PORT/DATABASE   (the docker-compose.yml of the project starts a matching server)
def _resolve_database_url() -> str:
    """Resolve PostgreSQL connection URI from env or config without hardcoded credentials."""
    explicit = os.getenv("DATABASE_URL") or os.getenv("DOCUMIND_DATABASE_URL")
    if explicit:
        return explicit
    yaml_url = _DB.get("url")
    if isinstance(yaml_url, str) and yaml_url.strip():
        return yaml_url.strip()
    host = os.getenv("POSTGRES_HOST", str(_DB.get("host", "localhost")))
    port = os.getenv("POSTGRES_PORT", str(_DB.get("port", 5432)))
    db = os.getenv("POSTGRES_DB", str(_DB.get("name", "documind")))
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    if user and password:
        return f"postgresql://{user}:{password}@{host}:{port}/{db}"
    if user:
        return f"postgresql://{user}@{host}:{port}/{db}"
    return f"postgresql://{host}:{port}/{db}"


DATABASE_URL = _resolve_database_url()

# ---------------------------------------------------------------- model / API
BACKGROUND_LABEL = "O"  # words that belong to no annotated field
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", str(_API.get("max_upload_mb", 20))))
PDF_DPI = int(os.getenv("PDF_DPI", str(_API.get("pdf_dpi", 200))))
