"""
Utilitaires d'exécution partagés pour PhAutoTagger :
  - résolution des chemins en mode script ou exécutable compilé (PyInstaller/Nuitka)
  - détection multi-GPU PyTorch (CUDA, AMD ROCm, Intel XPU, Apple MPS, CPU)
  - localisation de l'outil externe exiftool
  - normalisation et post-traitement commun des tags prédits
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

APP_NAME = "PhAutoTagger"
APP_VERSION = "0.2.0"

SUPPORTED_DEVICES = ("auto", "cuda", "rocm", "xpu", "mps", "cpu")


def is_frozen() -> bool:
    """Retourne True si le programme tourne depuis un binaire packagé (PyInstaller/Nuitka)."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Dossier contenant les ressources embarquées (lecture seule en mode --onefile)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")).resolve()
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_app_dir() -> Path:
    """Dossier racine à côté du binaire (ou du script en mode non compilé)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_user_data_dir() -> Path:
    """Dossier utilisateur persistant pour configurations, modèles et fichiers générés."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / APP_NAME


def _is_dir_writable(path: Path) -> bool:
    try:
        return path.is_dir() and os.access(path, os.W_OK | os.X_OK)
    except OSError:
        return False


def resolve_resource_read_path(filename: str, explicit_path: Path | None = None) -> Path:
    """
    Résout un fichier de configuration en lecture selon la priorité :
      1) chemin explicite fourni par l'utilisateur
      2) fichier à côté de l'exécutable / du script
      3) fichier dans le dossier utilisateur (~/.local/share/PhAutoTagger)
      4) ressource embarquée dans le binaire (--onefile)
    """
    if explicit_path is not None:
        return explicit_path
    for base in (get_app_dir(), get_user_data_dir(), get_bundle_dir()):
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return get_app_dir() / filename


def resolve_writable_file_path(filename: str, explicit_path: Path | None = None) -> Path:
    """
    Résout un fichier modifiable (ex. tags_fr_todo.json) vers le dossier de l'application
    s'il est accessible en écriture, sinon vers le dossier utilisateur.
    """
    if explicit_path is not None:
        return explicit_path
    app_dir = get_app_dir()
    if _is_dir_writable(app_dir):
        return app_dir / filename
    return get_user_data_dir() / filename


def resolve_models_dir() -> Path:
    """
    Retourne le dossier des modèles selon la priorité :
      1) à côté de l'exécutable / du script (models/)
      2) dans le répertoire courant (./models)
      3) dans le dossier parent de l'exécutable (ex. lancement depuis dist/PhAutoTagger)
      4) dans le dossier utilisateur (~/.local/share/PhAutoTagger/models)
    """
    app_dir = get_app_dir()
    candidates = [
        app_dir / "models",
        Path.cwd() / "models",
        app_dir.parent / "models",
        get_user_data_dir() / "models",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    if _is_dir_writable(app_dir):
        return app_dir / "models"
    return get_user_data_dir() / "models"


def find_exiftool() -> str | None:
    """Recherche le binaire exiftool à côté de l'application, dans le bundle ou dans PATH."""
    exe_names = ("exiftool.exe", "exiftool") if os.name == "nt" else ("exiftool",)
    for base in (get_app_dir(), get_bundle_dir()):
        for name in exe_names:
            candidate = base / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return shutil.which("exiftool")


def require_exiftool() -> str:
    """Retourne le chemin vers exiftool ou lève une erreur explicite s'il est absent."""
    found = find_exiftool()
    if found:
        return found
    raise RuntimeError(
        "ExifTool est introuvable dans le PATH (ni à côté de l'exécutable). "
        "Installez-le avant de continuer (ex. 'sudo dnf install perl-Image-ExifTool' "
        "ou 'sudo apt install libimage-exiftool-perl')."
    )


def _cuda_label(torch_mod: Any) -> str:
    hip_ver = getattr(getattr(torch_mod, "version", None), "hip", None)
    try:
        dev_name = torch_mod.cuda.get_device_name(0)
    except Exception:
        dev_name = "GPU"
    return f"ROCm ({dev_name})" if hip_ver else f"CUDA ({dev_name})"


def _xpu_label(torch_mod: Any) -> str:
    try:
        dev_name = torch_mod.xpu.get_device_name(0)
    except Exception:
        dev_name = "Intel GPU"
    return f"Intel XPU ({dev_name})"


def resolve_device(torch_mod: Any, requested: str = "auto") -> tuple[str, str]:
    """
    Résout le périphérique PyTorch cible et son libellé lisible.
    Supporte NVIDIA CUDA, AMD Radeon ROCm (exposé via torch.cuda + torch.version.hip),
    Intel Arc / Data Center (torch.xpu), Apple MPS et CPU.
    """
    req = (requested or "auto").strip().lower()
    if req not in SUPPORTED_DEVICES:
        raise ValueError(
            f"Périphérique non supporté : '{requested}'. "
            f"Choix valides : {', '.join(SUPPORTED_DEVICES)}"
        )

    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_ok = bool(cuda_mod is not None and cuda_mod.is_available())
    hip_ver = getattr(getattr(torch_mod, "version", None), "hip", None)

    xpu_mod = getattr(torch_mod, "xpu", None)
    xpu_ok = bool(xpu_mod is not None and xpu_mod.is_available())

    backends_mod = getattr(torch_mod, "backends", None)
    mps_mod = getattr(backends_mod, "mps", None)
    mps_ok = bool(mps_mod is not None and mps_mod.is_available())

    if req == "auto":
        if cuda_ok:
            return "cuda", _cuda_label(torch_mod)
        if xpu_ok:
            return "xpu", _xpu_label(torch_mod)
        if mps_ok:
            return "mps", "Apple MPS"
        return "cpu", "CPU"

    if req == "cuda":
        if not cuda_ok:
            raise RuntimeError("GPU CUDA indisponible dans cet environnement PyTorch.")
        return "cuda", _cuda_label(torch_mod)

    if req == "rocm":
        if not cuda_ok or not hip_ver:
            raise RuntimeError(
                "GPU AMD ROCm indisponible (PyTorch sans support HIP/ROCm détecté). "
                "Installez un wheel PyTorch ROCm ou utilisez '--device auto'."
            )
        return "cuda", _cuda_label(torch_mod)

    if req == "xpu":
        if not xpu_ok:
            raise RuntimeError(
                "GPU Intel XPU indisponible dans cet environnement PyTorch. "
                "Installez un wheel PyTorch avec support Intel XPU."
            )
        return "xpu", _xpu_label(torch_mod)

    if req == "mps":
        if not mps_ok:
            raise RuntimeError("Accélération Apple MPS indisponible sur cette machine.")
        return "mps", "Apple MPS"

    return "cpu", "CPU"


def normalize_tag_key(val: str) -> str:
    """Normalise un tag anglais pour la recherche dans les dictionnaires."""
    return " ".join(str(val).strip().lower().split())


def finalize_predicted_tags(
    raw_terms: Iterable[str],
    translate_fr: bool = True,
    prefix: str = "auto|",
    tag_map_fr: dict[str, str] | None = None,
    stop_tags: set[str] | None = None,
    todo_store: Any = None,
    translator_fn: Callable[[str], str] | None = None,
) -> list[str]:
    """
    Filtre via la liste noire, traduit EN -> FR, enregistre les tags manquants dans
    todo_store, applique le préfixe et déduplique en préservant l'ordre.
    """
    stop_set = {normalize_tag_key(s) for s in (stop_tags or set()) if normalize_tag_key(s)}
    fr_map = {
        normalize_tag_key(k): str(v).strip()
        for k, v in (tag_map_fr or {}).items()
        if normalize_tag_key(k) and str(v).strip()
    }

    untranslated: list[str] = []
    final_tags: list[str] = []
    seen: set[str] = set()

    for term in raw_terms:
        t_norm = normalize_tag_key(term)
        if not t_norm or t_norm in stop_set:
            continue

        if translate_fr:
            if t_norm in fr_map:
                chosen = fr_map[t_norm]
            else:
                if t_norm not in untranslated:
                    untranslated.append(t_norm)
                auto_tr = ""
                if translator_fn is not None:
                    try:
                        auto_tr = (translator_fn(t_norm) or "").strip()
                    except Exception:
                        auto_tr = ""
                chosen = auto_tr if auto_tr else t_norm
        else:
            chosen = t_norm

        chosen_clean = chosen.strip()
        if not chosen_clean:
            continue

        prefixed = (
            f"{prefix}{chosen_clean}"
            if prefix and not chosen_clean.startswith(prefix)
            else chosen_clean
        )
        if prefixed not in seen:
            seen.add(prefixed)
            final_tags.append(prefixed)

    if todo_store is not None and untranslated:
        todo_store.record_untranslated(untranslated)

    return final_tags
