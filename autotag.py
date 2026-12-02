#!/usr/bin/env python3
"""
Auto-tagging de fichiers RAW / images via RAM++ (Recognize Anything Plus Plus),
gestion des mots-clés dans les sidecars .xmp via exiftool, et synchronisation
différée (sous-commande apply-jpg) vers les JPEG des sous-dossiers à partir
des .xmp existants (sans réanalyse RAM++ ni lecture des RAW).

Les traductions FR sont chargées uniquement depuis tags_fr.json,
la liste d'exclusion depuis black_list.json, et les tags non traduits
sont enregistrés dans tags_fr_todo.json (même en --dry-run).

Interface terminal :
  - Objectif circulaire HAL en pixel art (rouge en cours, vert terminé)
  - Texte pixel art "HAL" placé sous l'œil
  - Logs colorés en dessous avec mise en valeur des auto-tags
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image

import app_env
import florence2_backend

RAW_EXTENSIONS = {
    ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".orf",
    ".raf", ".rw2", ".dng", ".pef", ".srw", ".gpr",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
ALL_EXTENSIONS = RAW_EXTENSIONS | IMAGE_EXTENSIONS


def _normalize_key(val: str) -> str:
    return app_env.normalize_tag_key(val)


def load_tag_map_fr(tags_file: Path | None = None) -> dict[str, str]:
    """Charge le dictionnaire de traduction EN -> FR uniquement depuis tags_fr.json."""
    candidate = app_env.resolve_resource_read_path("tags_fr.json", tags_file)
    if not candidate.is_file():
        return {}
    with candidate.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        return {}
    mapping: dict[str, str] = {}
    for k, v in data.items():
        key = _normalize_key(str(k))
        val = str(v).strip()
        if key and val:
            mapping[key] = val
    return mapping


def load_black_list(black_list_file: Path | None = None) -> set[str]:
    """Charge la liste noire des tags EN à exclure depuis black_list.json."""
    candidate = app_env.resolve_resource_read_path("black_list.json", black_list_file)
    if not candidate.is_file():
        return set()
    with candidate.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return {_normalize_key(str(item)) for item in data if _normalize_key(str(item))}
    if isinstance(data, dict):
        return {_normalize_key(str(k)) for k in data.keys() if _normalize_key(str(k))}
    return set()


class TodoTagStore:
    """
    Gère tags_fr_todo.json de façon thread-safe.
    Enregistre les tags anglais sans traduction française (clé -> "" par défaut).
    Fonctionne même en mode --dry-run.
    """

    def __init__(self, todo_file: Path) -> None:
        self.todo_file = todo_file
        self._lock = threading.Lock()
        self._entries: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self.todo_file.is_file():
            try:
                with self.todo_file.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    self._entries = {
                        _normalize_key(str(k)): str(v)
                        for k, v in data.items()
                        if _normalize_key(str(k))
                    }
            except Exception:
                self._entries = {}

    def record_untranslated(self, raw_en_tags: list[str]) -> list[str]:
        """Ajoute les nouveaux tags EN non traduits et écrit tags_fr_todo.json."""
        added: list[str] = []
        with self._lock:
            changed = False
            for tag in raw_en_tags:
                key = _normalize_key(tag)
                if key and key not in self._entries:
                    self._entries[key] = ""
                    added.append(key)
                    changed = True
            if changed or not self.todo_file.exists():
                self._save_locked()
        return added

    def _save_locked(self) -> None:
        self.todo_file.parent.mkdir(parents=True, exist_ok=True)
        ordered = dict(sorted(self._entries.items(), key=lambda kv: kv[0]))
        tmp_path = self.todo_file.with_name(f".{self.todo_file.name}.{os.getpid()}.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(ordered, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.todo_file)


TAG_MAP_FR: dict[str, str] = load_tag_map_fr()
STOP_TAGS: set[str] = load_black_list()


class AnsiTheme:
    """Palette de couleurs ANSI 24-bit pour les logs et les auto-tags."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    @staticmethod
    def fg(r: int, g: int, b: int) -> str:
        return f"\033[38;2;{r};{g};{b}m"

    @staticmethod
    def bg(r: int, g: int, b: int) -> str:
        return f"\033[48;2;{r};{g};{b}m"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def paint(self, text: str, ansi_codes: str) -> str:
        if not self.enabled or not text:
            return text
        return f"{ansi_codes}{text}{self.RESET}"

    def autotag(self, tag: str) -> str:
        """Coloration distinctive pour chaque tag auto|..."""
        if not self.enabled:
            return tag
        return f"{self.BOLD}{self.fg(110, 235, 255)}{self.bg(18, 42, 56)} {tag} {self.RESET}"

    def format_tag_list(self, tags: list[str], empty_label: str = "(aucun)") -> str:
        if not tags:
            return self.paint(empty_label, self.DIM + self.fg(145, 152, 165))
        sep = self.paint(", ", self.fg(120, 130, 145))
        formatted = []
        for t in tags:
            if t.startswith("auto|"):
                formatted.append(self.autotag(t))
            else:
                formatted.append(self.paint(t, self.fg(220, 224, 232)))
        return sep.join(formatted)


class HalTerminalUI:
    """
    Affiche en pixel art l'objectif circulaire de HAL 9000 (rouge en cours,
    vert terminé) avec le texte 'HAL' en dessous, et les logs colorés en bas.
    """

    LENS_GRID = [
        ".......MMMMMMMM.......",
        ".....MMDDDDDDDDMM.....",
        "...MMDDDDDDDDDDDDMM...",
        "..MDDOOOOOOOOOOOODDM..",
        ".MDDOOIIIIIIIIIIIOODDM",
        ".MDOOIIIHHHHHHIIIIOODM",
        "MDOOIIIHHHHHHHHHHIIIOOM",
        "MDOIIIHHHHCCCCCHHHHIIOM",
        "MDOIIIHHHHCCCCCHHHHIIOM",
        "MDOIIIHHHHCCCCCHHHHIIOM",
        "MDOIIIHHHHCCCCCHHHHIIOM",
        "MDOIIIHHHHCCCCCHHHHIIOM",
        "MDOOIIIHHHHHHHHHHIIIOOM",
        ".MDOOIIIHHHHHHIIIIOODM",
        ".MDDOOIIIIIIIIIIIOODDM",
        "..MDDOOOOOOOOOOOODDM..",
        "...MMDDDDDDDDDDDDMM...",
        ".....MMDDDDDDDDMM.....",
        ".......MMMMMMMM.......",
        "........DDDDDDDD........",
    ]

    HAL_TEXT_GRID = [
        "##....##.....###.....##......",
        "##....##....##.##....##......",
        "########...##...##...##......",
        "########..#########..##......",
        "##....##..##.....##..##......",
        "##....##..##.....##..########",
    ]

    PALETTES = {
        "running": {
            ".": (10, 10, 14),
            "M": (180, 186, 196),
            "D": (70, 76, 86),
            "O": (105, 8, 8),
            "I": (198, 18, 18),
            "H": (255, 72, 42),
            "C": (255, 236, 150),
            "title": (235, 238, 246),
            "status_fg": (255, 96, 86),
            "border": (135, 36, 36),
        },
        "done": {
            ".": (10, 10, 14),
            "M": (180, 186, 196),
            "D": (70, 76, 86),
            "O": (10, 88, 38),
            "I": (24, 178, 78),
            "H": (76, 248, 132),
            "C": (228, 255, 228),
            "title": (235, 238, 246),
            "status_fg": (95, 248, 148),
            "border": (35, 132, 72),
        },
    }

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.stdout.isatty() and os.environ.get("TERM", "") != "dumb"
        self.theme = AnsiTheme(enabled=self.enabled)
        self.state = "running"
        self.status_line = "Initialisation..."
        self.header_height = 16

    def _render_lens_lines(self, palette: dict[str, tuple[int, int, int]]) -> tuple[list[str], int]:
        lines: list[str] = []
        width = len(self.LENS_GRID[0])
        visual_width = width * 2
        for r in range(0, len(self.LENS_GRID), 2):
            top_row = self.LENS_GRID[r]
            bot_row = self.LENS_GRID[r + 1] if r + 1 < len(self.LENS_GRID) else "." * width
            chunks: list[str] = []
            for c in range(width):
                top_rgb = palette[top_row[c]]
                bot_rgb = palette[bot_row[c]]
                cell = f"{AnsiTheme.fg(*top_rgb)}{AnsiTheme.bg(*bot_rgb)}▀"
                chunks.append(cell + cell)
            chunks.append(AnsiTheme.RESET)
            lines.append("".join(chunks))
        return lines, visual_width

    def _render_title_lines(self, palette: dict[str, tuple[int, int, int]]) -> tuple[list[str], int]:
        lines: list[str] = []
        width = len(self.HAL_TEXT_GRID[0])
        visual_width = width * 2
        bg_rgb = palette["."]
        fg_rgb = palette["title"]
        for r in range(0, len(self.HAL_TEXT_GRID), 2):
            top_row = self.HAL_TEXT_GRID[r]
            bot_row = self.HAL_TEXT_GRID[r + 1] if r + 1 < len(self.HAL_TEXT_GRID) else "." * width
            chunks: list[str] = []
            for c in range(width):
                t_on = top_row[c] == "#"
                b_on = bot_row[c] == "#"
                if t_on and b_on:
                    glyph = "█"
                    cell = f"{AnsiTheme.fg(*fg_rgb)}{AnsiTheme.bg(*bg_rgb)}{glyph}{glyph}"
                elif t_on and not b_on:
                    glyph = "▀"
                    cell = f"{AnsiTheme.fg(*fg_rgb)}{AnsiTheme.bg(*bg_rgb)}{glyph}{glyph}"
                elif not t_on and b_on:
                    glyph = "▄"
                    cell = f"{AnsiTheme.fg(*fg_rgb)}{AnsiTheme.bg(*bg_rgb)}{glyph}{glyph}"
                else:
                    cell = f"{AnsiTheme.bg(*bg_rgb)}  "
                chunks.append(cell)
            chunks.append(AnsiTheme.RESET)
            lines.append("".join(chunks))
        return lines, visual_width

    def _draw_header(self) -> None:
        if not self.enabled:
            return

        cols, rows = shutil.get_terminal_size((100, 32))
        if rows < self.header_height + 5:
            self.enabled = False
            self.theme.enabled = False
            return

        palette = self.PALETTES[self.state]
        bg_main = AnsiTheme.bg(*palette["."])
        lens_lines, lens_width = self._render_lens_lines(palette)
        title_lines, title_width = self._render_title_lines(palette)

        def center_block(rendered_line: str, visual_width: int) -> str:
            pad_left = max(0, (cols - visual_width) // 2)
            pad_right = max(0, cols - visual_width - pad_left)
            return f"{bg_main}{' ' * pad_left}{rendered_line}{bg_main}{' ' * pad_right}{AnsiTheme.RESET}"

        header_rows: list[str] = []
        for ll in lens_lines:
            header_rows.append(center_block(ll, lens_width))
        header_rows.append(f"{bg_main}{' ' * cols}{AnsiTheme.RESET}")
        for tl in title_lines:
            header_rows.append(center_block(tl, title_width))
        badge = "● EN COURS" if self.state == "running" else "● TERMINÉ"
        status_text = f" {badge} — {self.status_line} "
        if len(status_text) > cols:
            status_text = status_text[: max(0, cols - 1)]
        pad_l = max(0, (cols - len(status_text)) // 2)
        pad_r = max(0, cols - len(status_text) - pad_l)
        status_row = (
            f"{bg_main}{' ' * pad_l}"
            f"{AnsiTheme.BOLD}{AnsiTheme.fg(*palette['status_fg'])}{status_text}"
            f"{bg_main}{' ' * pad_r}{AnsiTheme.RESET}"
        )
        header_rows.append(status_row)
        sep_row = f"{AnsiTheme.fg(*palette['border'])}{bg_main}{'─' * cols}{AnsiTheme.RESET}"
        header_rows.append(sep_row)

        out = ["\033[H"]
        for i, row_str in enumerate(header_rows, start=1):
            out.append(f"\033[{i};1H{row_str}")
        sys.stdout.write("".join(out))
        sys.stdout.flush()

    def start(self, status: str) -> None:
        self.state = "running"
        self.status_line = status
        if not self.enabled:
            print(self.theme.paint(f"[HAL - EN COURS] {status}", AnsiTheme.BOLD + AnsiTheme.fg(255, 96, 86)))
            return

        _, rows = shutil.get_terminal_size((100, 32))
        if rows < self.header_height + 5:
            self.enabled = False
            self.theme.enabled = False
            print(self.theme.paint(f"[HAL - EN COURS] {status}", AnsiTheme.BOLD + AnsiTheme.fg(255, 96, 86)))
            return

        sys.stdout.write("\033[2J\033[H")
        self._draw_header()
        sys.stdout.write(f"\033[{self.header_height + 1};{rows}r")
        sys.stdout.write(f"\033[{self.header_height + 1};1H")
        sys.stdout.flush()

    def update_status(self, status: str) -> None:
        self.status_line = status
        if not self.enabled:
            return
        sys.stdout.write("\0337")
        self._draw_header()
        sys.stdout.write("\0338")
        sys.stdout.flush()

    def log(self, message: str, err: bool = False) -> None:
        stream = sys.stderr if err else sys.stdout
        if not self.enabled:
            print(message, file=stream)
            return
        sys.stdout.write(message + "\n")
        sys.stdout.flush()

    def finish(self, status: str) -> None:
        self.state = "done"
        self.status_line = status
        if not self.enabled:
            print(self.theme.paint(f"[HAL - TERMINÉ] {status}", AnsiTheme.BOLD + AnsiTheme.fg(95, 248, 148)))
            return

        _, rows = shutil.get_terminal_size((100, 32))
        sys.stdout.write("\0337")
        self._draw_header()
        sys.stdout.write(f"\033[1;{rows}r")
        sys.stdout.write("\0338")
        sys.stdout.write("\n")
        sys.stdout.flush()


def normalize_list(vals) -> list[str]:
    """Garantit une liste de chaînes propres sans doublon (en préservant l'ordre)."""
    if vals is None:
        return []
    raw = [vals] if isinstance(vals, str) else list(vals)
    cleaned: list[str] = []
    seen: set[str] = set()
    for v in raw:
        s = str(v).strip()
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)
    return cleaned


def extract_preview_image(file_path: Path) -> Image.Image:
    """
    Extrait l'aperçu JPEG embarqué d'un fichier RAW via exiftool
    (plus rapide que de dématricer le RAW complet).
    """
    suffix = file_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        with Image.open(file_path) as img:
            return img.convert("RGB")

    exiftool_bin = app_env.require_exiftool()
    for tag in ("-PreviewImage", "-JpgFromRaw", "-ThumbnailImage"):
        proc = subprocess.run(
            [exiftool_bin, "-b", tag, str(file_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            try:
                with Image.open(io.BytesIO(proc.stdout)) as img:
                    if min(img.size) >= 200 or tag == "-ThumbnailImage":
                        return img.convert("RGB")
            except Exception:
                continue

    with Image.open(file_path) as img:
        return img.convert("RGB")


def _ensure_transformers_compat() -> None:
    """Compatibilité de `ram` avec les versions récentes de transformers (4.5x+)."""
    try:
        import transformers.modeling_utils as mu
        import transformers.pytorch_utils as pu

        for attr in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
            if not hasattr(mu, attr) and hasattr(pu, attr):
                setattr(mu, attr, getattr(pu, attr))
    except Exception:
        pass
    try:
        import transformers.modeling_utils as mu
        if not hasattr(mu, "apply_chunking_to_forward"):
            def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
                if chunk_size > 0:
                    tensor_shape = input_tensors[0].shape[chunk_dim]
                    num_chunks = tensor_shape // chunk_size
                    inputs_chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
                    return forward_fn(*inputs_chunks)
                return forward_fn(*input_tensors)
            mu.apply_chunking_to_forward = apply_chunking_to_forward
    except Exception:
        pass


def load_ram_model(checkpoint_path: Path, device: str):
    import torch
    _ensure_transformers_compat()
    from ram import get_transform
    from ram.models import ram_plus

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Fichier de poids introuvable : {checkpoint_path}\n"
            "Vérifiez que le modèle (.pth) est bien dans le dossier models/."
        )
    transform = get_transform(image_size=384)
    model = ram_plus(pretrained=str(checkpoint_path), image_size=384, vit="swin_l")
    model.eval()
    model.to(device)
    return model, transform, torch


def _extract_raw_en_tags(tags_en) -> list[str]:
    """Extrait proprement la liste des tags EN retournés par RAM/RAM++."""
    if isinstance(tags_en, (list, tuple)):
        first = tags_en[0] if tags_en else ""
    else:
        first = tags_en
    if isinstance(first, (list, tuple)):
        parts = [str(x) for x in first]
    else:
        parts = str(first).split("|")
    result: list[str] = []
    seen: set[str] = set()
    for p in parts:
        key = _normalize_key(p)
        if key and key not in seen:
            seen.add(key)
            result.append(key)
    return result


def predict_tags(
    pil_image: Image.Image,
    model,
    transform,
    torch_mod,
    device: str,
    translate_fr: bool = True,
    prefix: str = "auto|",
    tag_map_fr: dict[str, str] | None = None,
    stop_tags: set[str] | None = None,
    todo_store: TodoTagStore | None = None,
) -> list[str]:
    active_map = TAG_MAP_FR if tag_map_fr is None else tag_map_fr
    active_stop = STOP_TAGS if stop_tags is None else stop_tags

    tensor = transform(pil_image).unsqueeze(0).to(device)
    with torch_mod.no_grad():
        tags_en, _ = model.generate_tag(tensor)

    raw_items = _extract_raw_en_tags(tags_en)
    return app_env.finalize_predicted_tags(
        raw_terms=raw_items,
        translate_fr=translate_fr,
        prefix=prefix,
        tag_map_fr=active_map,
        stop_tags=active_stop,
        todo_store=todo_store,
    )


def resolve_backend_model_target(backend: str, model_arg: str | Path | None, script_dir: Path) -> str:
    b = (backend or "ram").strip().lower()
    raw_str = str(model_arg).strip() if model_arg is not None else ""
    if b == "florence2":
        if not raw_str or raw_str.endswith(".pth"):
            return florence2_backend.DEFAULT_FLORENCE_MODEL
        return raw_str
    if not raw_str:
        return str(resolve_default_model(script_dir))
    return raw_str


def load_backend_model(backend: str, model_target: str | Path, device: str):
    b = (backend or "ram").strip().lower()
    if b == "florence2":
        model_id = str(model_target).strip() or florence2_backend.DEFAULT_FLORENCE_MODEL
        loaded = florence2_backend.load_florence2_model(model_id_or_path=model_id, device=device)
        return "florence2", loaded
    ckpt = Path(str(model_target).strip())
    loaded_ram = load_ram_model(ckpt, device=device)
    return "ram", loaded_ram


def predict_image_tags(
    backend_kind: str,
    loaded_model,
    pil_image: Image.Image,
    device: str,
    translate_fr: bool = True,
    prefix: str = "auto|",
    tag_map_fr: dict[str, str] | None = None,
    stop_tags: set[str] | None = None,
    todo_store: TodoTagStore | None = None,
) -> list[str]:
    if backend_kind == "florence2":
        model, processor, torch_mod = loaded_model
        return florence2_backend.predict_florence2_tags(
            image=pil_image,
            model=model,
            processor=processor,
            torch_mod=torch_mod,
            device=device,
            translate_fr=translate_fr,
            prefix=prefix,
            tag_map_fr=tag_map_fr,
            stop_tags=stop_tags,
            todo_store=todo_store,
        )
    model, transform, torch_mod = loaded_model
    return predict_tags(
        pil_image=pil_image,
        model=model,
        transform=transform,
        torch_mod=torch_mod,
        device=device,
        translate_fr=translate_fr,
        prefix=prefix,
        tag_map_fr=tag_map_fr,
        stop_tags=stop_tags,
        todo_store=todo_store,
    )


def get_xmp_path(raw_path: Path, double_ext: bool = False) -> Path:
    """Retourne photo.xmp par défaut, ou photo.ARW.xmp si double_ext=True."""
    if double_ext:
        return Path(f"{raw_path}.xmp")
    return raw_path.with_suffix(".xmp")


def read_xmp_subjects(file_path: Path) -> list[str]:
    """Lit XMP:Subject depuis un sidecar .xmp ou un fichier image/JPEG (sans doublon)."""
    if not file_path.is_file():
        return []
    exiftool_bin = app_env.require_exiftool()
    proc = subprocess.run(
        [exiftool_bin, "-j", "-sep", "|||", "-XMP:Subject", str(file_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
        if data and isinstance(data, list):
            raw_subj = data[0].get("Subject")
            if isinstance(raw_subj, str):
                return normalize_list(raw_subj.split("|||"))
            return normalize_list(raw_subj)
    except json.JSONDecodeError:
        pass
    return []


def extract_auto_tags(subjects: list[str], prefix: str = "auto|") -> list[str]:
    """Extrait uniquement les tags portant le préfixe auto| (sans doublon)."""
    if not prefix:
        return normalize_list(subjects)
    return normalize_list([t for t in subjects if t.startswith(prefix)])


def write_xmp_subjects(target_path: Path, subjects: list[str]) -> None:
    """
    Écrit proprement la liste complète des XMP:Subject dans un sidecar .xmp
    ou un JPEG en deux étapes distinctes (effacement complet puis ajout)
    pour éviter toute fusion ou duplication par exiftool sur les sidecars darktable.
    """
    deduped = normalize_list(subjects)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    exiftool_bin = app_env.require_exiftool()

    clear_cmd = [
        exiftool_bin,
        "-overwrite_original",
        "-XMP-dc:Subject=",
        "-XMP:Subject=",
        str(target_path),
    ]
    clear_proc = subprocess.run(
        clear_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if clear_proc.returncode != 0:
        raise RuntimeError(clear_proc.stderr.strip() or f"exiftool (effacement) a échoué sur {target_path}")

    if not deduped:
        return

    add_cmd = [
        exiftool_bin,
        "-overwrite_original",
        "-charset", "utf8",
    ]
    for tag in deduped:
        add_cmd.append(f"-XMP-dc:Subject+={tag}")
    add_cmd.append(str(target_path))

    add_proc = subprocess.run(
        add_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if add_proc.returncode != 0:
        raise RuntimeError(add_proc.stderr.strip() or f"exiftool (écriture) a échoué sur {target_path}")


def apply_mode_to_subjects(
    existing: list[str],
    mode: str,
    tags_to_apply: list[str] | None = None,
    prefix: str = "auto|",
) -> list[str]:
    """
    Calcule la liste finale des tags en dédupliquant systématiquement les tags
    d'origine et les tags ajoutés :
      - sync    : conserve les tags non-auto existants (sans doublon), puis applique tags_to_apply
      - replace : conserve les tags non-auto existants (sans doublon), puis applique tags_to_apply
      - add     : conserve tous les tags existants (sans doublon) puis ajoute les nouveaux tags_to_apply
      - remove  : retire uniquement les tags auto| et conserve les tags d'origine dédupliqués
    """
    clean_existing = normalize_list(existing)
    target_auto = normalize_list(tags_to_apply or [])

    if not prefix:
        merged = list(clean_existing)
        existing_set = set(merged)
        for tag in target_auto:
            if tag not in existing_set:
                existing_set.add(tag)
                merged.append(tag)
        return merged

    if mode == "remove":
        return [t for t in clean_existing if not t.startswith(prefix)]

    if mode == "sync" or mode == "replace":
        kept_manual = [t for t in clean_existing if not t.startswith(prefix)]
        seen = set(kept_manual)
        result = list(kept_manual)
        for tag in target_auto:
            if tag not in seen:
                seen.add(tag)
                result.append(tag)
        return result

    if mode == "add":
        seen = set(clean_existing)
        result = list(clean_existing)
        for tag in target_auto:
            if tag not in seen:
                seen.add(tag)
                result.append(tag)
        return result

    raise ValueError(f"Mode non supporté : {mode}")


def index_subfolder_jpegs(raw_parent_dir: Path) -> list[Path]:
    """
    Liste tous les JPEG situés strictement dans les sous-dossiers
    du dossier contenant le RAW.
    """
    if not raw_parent_dir.is_dir():
        return []
    jpegs: list[Path] = []
    for subdir in sorted(p for p in raw_parent_dir.iterdir() if p.is_dir()):
        for f in sorted(subdir.rglob("*")):
            if f.is_file() and f.suffix.lower() in JPEG_EXTENSIONS:
                jpegs.append(f)
    return jpegs


def matches_raw_stem(jpg_stem: str, raw_stem: str) -> bool:
    """
    Vérifie si le nom d'un JPEG contient raw_stem (insensible à la casse),
    tout en évitant qu'un numéro soit coupé au milieu d'un autre nombre.
    """
    s_low = jpg_stem.lower()
    r_low = raw_stem.lower()
    if not r_low:
        return False

    start = 0
    while True:
        idx = s_low.find(r_low, start)
        if idx == -1:
            return False
        end = idx + len(r_low)
        left_ok = idx == 0 or not (s_low[idx - 1].isdigit() and r_low[0].isdigit())
        right_ok = end == len(s_low) or not (s_low[end].isdigit() and r_low[-1].isdigit())
        if left_ok and right_ok:
            return True
        start = idx + 1


def find_matching_jpegs(
    raw_path: Path,
    cache: dict[Path, list[Path]],
) -> list[Path]:
    """Retourne les JPEG des sous-dossiers correspondant au RAW."""
    parent = raw_path.parent
    if parent not in cache:
        cache[parent] = index_subfolder_jpegs(parent)
    raw_stem = raw_path.stem
    return [jpg for jpg in cache[parent] if matches_raw_stem(jpg.stem, raw_stem)]


def propagate_from_xmp_to_jpegs(
    raw_path: Path,
    xmp_path: Path,
    mode: str,
    prefix: str,
    dry_run: bool,
    jpg_cache: dict[Path, list[Path]],
) -> tuple[list[str], list[str]]:
    """
    Lit uniquement le sidecar .xmp du RAW pour extraire les auto-tags,
    puis applique sync / add / replace / remove aux JPEG correspondants
    dans les sous-dossiers.
    Retourne (auto_tags_xmp, noms_jpg_modifies).
    """
    xmp_subjects = read_xmp_subjects(xmp_path)
    xmp_auto_tags = extract_auto_tags(xmp_subjects, prefix=prefix)
    tags_for_mode = [] if mode == "remove" else xmp_auto_tags
    matched = find_matching_jpegs(raw_path, jpg_cache)
    updated_names: list[str] = []

    for jpg in matched:
        existing_jpg = read_xmp_subjects(jpg)
        updated_jpg = apply_mode_to_subjects(
            existing=existing_jpg,
            mode=mode,
            tags_to_apply=tags_for_mode,
            prefix=prefix,
        )
        if updated_jpg != existing_jpg:
            if not dry_run:
                write_xmp_subjects(jpg, updated_jpg)
            updated_names.append(str(jpg.relative_to(raw_path.parent)))

    return xmp_auto_tags, updated_names


def collect_raw_files(target: Path, recursive: bool = False) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix.lower() in RAW_EXTENSIONS else []
    iterator = target.rglob("*") if recursive else target.iterdir()
    return sorted(
        p for p in iterator
        if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS
    )


def resolve_default_model(script_dir: Path | None = None) -> Path:
    if script_dir is not None and (script_dir / "models").is_dir():
        models_dir = script_dir / "models"
    else:
        models_dir = app_env.resolve_models_dir()
    for candidate in ("ram_plus_swin_large_14m.pth", "ram_swim_large_14m.pth", "ram_swin_large_14m.pth"):
        path = models_dir / candidate
        if path.is_file():
            return path
    return models_dir / "ram_plus_swin_large_14m.pth"


def build_parser(
    default_model: Path,
    default_tags_file: Path,
    default_todo_file: Path,
    default_black_list_file: Path,
) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "input_path",
        type=Path,
        help="Dossier contenant les photos RAW (ou chemin vers un fichier RAW)",
    )
    common.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limiter le traitement aux N premiers fichiers RAW",
    )
    common.add_argument(
        "--recursive",
        action="store_true",
        help="Parcourir les sous-dossiers récursivement pour les RAW",
    )
    common.add_argument(
        "--double-ext",
        action="store_true",
        help="Nommer le sidecar photo.ARW.xmp (style darktable) au lieu de photo.xmp",
    )
    common.add_argument(
        "--prefix",
        type=str,
        default="auto|",
        help="Préfixe identifiant les auto-tags (défaut : 'auto|')",
    )
    common.add_argument(
        "--dry-run",
        action="store_true",
        help="Affiche les modifications prévues sans écrire dans les fichiers",
    )
    common.add_argument(
        "--no-ui",
        action="store_true",
        help="Désactive l'en-tête pixel art HAL (sortie terminal simple)",
    )

    tagging_opts = argparse.ArgumentParser(add_help=False)
    tagging_opts.add_argument(
        "--backend",
        choices=("ram", "florence2"),
        default="ram",
        help="Moteur d'inférence : 'ram' (RAM++, défaut) ou 'florence2' (Florence-2-large)",
    )
    tagging_opts.add_argument(
        "--device",
        choices=app_env.SUPPORTED_DEVICES,
        default="auto",
        help="Matériel PyTorch : 'auto' (CUDA/ROCm/XPU/MPS sinon CPU) ou cible explicite",
    )
    tagging_opts.add_argument(
        "--model",
        type=str,
        default=str(default_model),
        help=f"Chemin vers le checkpoint RAM/RAM++ ou identifiant/dossier Florence-2 (défaut : {default_model})",
    )
    tagging_opts.add_argument(
        "--tags-file",
        type=Path,
        default=default_tags_file,
        help=f"Chemin vers le fichier JSON de traduction des tags (défaut : {default_tags_file})",
    )
    tagging_opts.add_argument(
        "--todo-file",
        type=Path,
        default=default_todo_file,
        help=f"Chemin vers le fichier JSON des tags EN à traduire (défaut : {default_todo_file})",
    )
    tagging_opts.add_argument(
        "--black-list",
        type=Path,
        default=default_black_list_file,
        help=f"Chemin vers le fichier JSON de liste noire des tags (défaut : {default_black_list_file})",
    )
    tagging_opts.add_argument(
        "--no-fr",
        action="store_true",
        help="Conserver les tags RAM++ en anglais sans mapping français",
    )

    apply_jpg_opts = argparse.ArgumentParser(add_help=False)
    apply_jpg_opts.add_argument(
        "--mode",
        choices=("sync", "add", "replace", "remove"),
        default="sync",
        help=(
            "Mode appliqué aux JPEG depuis le .xmp du RAW : "
            "sync (défaut, rend les auto-tags strictement identiques au .xmp), "
            "add, replace ou remove"
        ),
    )

    parser = argparse.ArgumentParser(
        description="Gestion des auto-tags RAM/RAM++ & Florence-2 dans les sidecars .xmp et synchronisation différée aux JPEG"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{app_env.APP_NAME} {app_env.APP_VERSION}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "add",
        parents=[common, tagging_opts],
        help="Ajoute les auto-tags sur les .xmp sans écraser les anciens (sans doublon)",
    )
    subparsers.add_parser(
        "replace",
        parents=[common, tagging_opts],
        help="Supprime les auto-tags existants des .xmp puis écrit les nouveaux",
    )
    subparsers.add_parser(
        "remove",
        parents=[common],
        help="Supprime tous les auto-tags existants des sidecars .xmp (sans charger RAM++)",
    )
    subparsers.add_parser(
        "apply-jpg",
        parents=[common, apply_jpg_opts],
        help="Synchronise strictement les auto-tags des .xmp vers les JPEG des sous-dossiers (sans RAM++)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    global TAG_MAP_FR, STOP_TAGS
    app_dir = app_env.get_app_dir()
    default_model = resolve_default_model(app_dir)
    default_tags_file = app_env.resolve_resource_read_path("tags_fr.json")
    default_todo_file = app_env.resolve_writable_file_path("tags_fr_todo.json")
    default_black_list_file = app_env.resolve_resource_read_path("black_list.json")

    parser = build_parser(default_model, default_tags_file, default_todo_file, default_black_list_file)
    args = parser.parse_args(argv)

    if not args.input_path.exists():
        print(f"Erreur : chemin introuvable -> {args.input_path}", file=sys.stderr)
        return 1

    raw_files = collect_raw_files(args.input_path, recursive=args.recursive)
    if args.limit > 0:
        raw_files = raw_files[: args.limit]

    if not raw_files:
        print("Aucun fichier RAW trouvé.")
        return 0

    try:
        app_env.require_exiftool()
    except RuntimeError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    ui = HalTerminalUI(enabled=not args.no_ui)
    th = ui.theme
    t_global_start = time.perf_counter()
    errors_count = 0

    c_counter = AnsiTheme.BOLD + AnsiTheme.fg(130, 175, 255)
    c_file = AnsiTheme.BOLD + AnsiTheme.fg(255, 215, 110)
    c_time = AnsiTheme.fg(155, 165, 180)
    c_dry = AnsiTheme.BOLD + AnsiTheme.fg(255, 185, 70)
    c_ok = AnsiTheme.fg(120, 235, 155)
    c_info = AnsiTheme.fg(170, 200, 255)
    c_err = AnsiTheme.BOLD + AnsiTheme.fg(255, 95, 95)

    try:
        ui.start(f"Commande '{args.command}' — {len(raw_files)} RAW à traiter")
        jpg_cache: dict[Path, list[Path]] = {}

        if args.command == "apply-jpg":
            ui.log(
                th.paint(
                    f"Synchronisation vers les JPEG (mode='{args.mode}') depuis les .xmp "
                    f"sur {len(raw_files)} RAW (sans modèle)...",
                    c_info,
                )
            )
            for idx, raw_path in enumerate(raw_files, start=1):
                ui.update_status(f"[{idx}/{len(raw_files)}] Sync JPEG : {raw_path.name}")
                try:
                    xmp_path = get_xmp_path(raw_path, double_ext=args.double_ext)
                    xmp_auto_tags, jpg_updated = propagate_from_xmp_to_jpegs(
                        raw_path=raw_path,
                        xmp_path=xmp_path,
                        mode=args.mode,
                        prefix=args.prefix,
                        dry_run=args.dry_run,
                        jpg_cache=jpg_cache,
                    )
                    tag_dry = th.paint(f" [DRY-RUN {args.mode}]", c_dry) if args.dry_run else ""
                    ui.log(
                        f"{th.paint(f'[{idx}/{len(raw_files)}]', c_counter)} "
                        f"{th.paint(raw_path.name, c_file)} "
                        f"{th.paint(f'({xmp_path.name})', c_time)}{tag_dry}"
                    )
                    ui.log(f"   -> Auto-tags XMP : {th.format_tag_list(xmp_auto_tags)}")
                    jpg_txt = (
                        th.paint(", ".join(jpg_updated), c_ok)
                        if jpg_updated
                        else th.paint("aucun", AnsiTheme.DIM + AnsiTheme.fg(145, 152, 165))
                    )
                    ui.log(f"   -> JPG mis à jour : {jpg_txt}")
                except Exception as exc:
                    errors_count += 1
                    ui.log(
                        th.paint(f"[{idx}/{len(raw_files)}] ERREUR sur {raw_path.name} : {exc}", c_err),
                        err=True,
                    )

            total_s = time.perf_counter() - t_global_start
            ui.finish(f"{len(raw_files)} RAW synchronisés en {total_s:.2f} s ({errors_count} erreur(s))")
            return 0 if errors_count == 0 else 1

        backend_kind = "ram"
        loaded_bundle = None
        device = "cpu"
        todo_store: TodoTagStore | None = None

        if args.command in ("add", "replace"):
            tags_file_arg = getattr(args, "tags_file", None)
            black_list_arg = getattr(args, "black_list", None)
            todo_file_arg = getattr(args, "todo_file", None)

            TAG_MAP_FR = load_tag_map_fr(tags_file_arg)
            STOP_TAGS = load_black_list(black_list_arg)
            resolved_todo = todo_file_arg if todo_file_arg is not None else default_todo_file
            todo_store = TodoTagStore(resolved_todo)
            todo_store.record_untranslated([])
            ui.log(th.paint(f"Fichier tags à traduire : {resolved_todo.resolve()}", c_info))

            import torch
            torch_mod = torch
            device, device_label = app_env.resolve_device(torch_mod, getattr(args, "device", "auto"))
            backend_choice = getattr(args, "backend", "ram")
            model_target = resolve_backend_model_target(backend_choice, getattr(args, "model", None), app_dir)
            model_label = Path(model_target).name if "/" not in model_target or model_target.startswith("/") else model_target
            ui.update_status(f"Chargement [{backend_choice}] sur {device_label} ({model_label})...")
            ui.log(th.paint(f"Chargement [{backend_choice}] sur {device_label} ({model_label})...", c_info))
            t0 = time.perf_counter()
            backend_kind, loaded_bundle = load_backend_model(backend_choice, model_target, device=device)
            ui.log(
                th.paint(f"Modèle prêt en {time.perf_counter() - t0:.2f} s", c_ok)
                + th.paint(f" ({len(raw_files)} RAW).", c_time)
            )
        else:
            ui.log(th.paint(f"Mode '{args.command}' sur {len(raw_files)} RAW (sans chargement modèle).", c_info))

        for idx, raw_path in enumerate(raw_files, start=1):
            t_start = time.perf_counter()
            ui.update_status(f"[{idx}/{len(raw_files)}] {args.command.upper()} : {raw_path.name}")
            try:
                xmp_path = get_xmp_path(raw_path, double_ext=args.double_ext)
                existing_xmp = read_xmp_subjects(xmp_path)

                if args.command == "remove":
                    updated_xmp = apply_mode_to_subjects(
                        existing=existing_xmp,
                        mode="remove",
                        prefix=args.prefix,
                    )
                    removed_count = len(existing_xmp) - len(updated_xmp)
                    if updated_xmp != existing_xmp and not args.dry_run:
                        write_xmp_subjects(xmp_path, updated_xmp)
                    tag_dry = th.paint(" [DRY-RUN]", c_dry) if args.dry_run else ""
                    ui.log(
                        f"{th.paint(f'[{idx}/{len(raw_files)}]', c_counter)} "
                        f"{th.paint(raw_path.name, c_file)}{tag_dry} : "
                        f"{th.paint(f'-{removed_count} auto-tag(s)', c_ok)} sur "
                        f"{th.paint(xmp_path.name, c_time)}"
                    )
                    continue

                before_todo = set(todo_store._entries.keys()) if todo_store is not None else set()
                img = extract_preview_image(raw_path)
                predicted = predict_image_tags(
                    backend_kind=backend_kind,
                    loaded_model=loaded_bundle,
                    pil_image=img,
                    device=device,
                    translate_fr=not args.no_fr,
                    prefix=args.prefix,
                    tag_map_fr=TAG_MAP_FR,
                    stop_tags=STOP_TAGS,
                    todo_store=todo_store,
                )
                newly_todo = (
                    sorted(set(todo_store._entries.keys()) - before_todo)
                    if todo_store is not None
                    else []
                )
                updated_xmp = apply_mode_to_subjects(
                    existing=existing_xmp,
                    mode=args.command,
                    tags_to_apply=predicted,
                    prefix=args.prefix,
                )
                if updated_xmp != existing_xmp and not args.dry_run:
                    write_xmp_subjects(xmp_path, updated_xmp)

                elapsed = time.perf_counter() - t_start
                tag_dry = th.paint(f" [DRY-RUN {args.command}]", c_dry) if args.dry_run else ""
                ui.log(
                    f"{th.paint(f'[{idx}/{len(raw_files)}]', c_counter)} "
                    f"{th.paint(raw_path.name, c_file)} "
                    f"{th.paint(f'({elapsed:.2f} s)', c_time)}{tag_dry}"
                )
                ui.log(f"   -> XMP ({th.paint(xmp_path.name, c_time)}) : {th.format_tag_list(updated_xmp)}")
                if newly_todo:
                    ui.log(
                        f"   -> {th.paint('À traduire ajoutés :', c_dry)} "
                        f"{th.paint(', '.join(newly_todo), c_time)}"
                    )

            except Exception as exc:
                errors_count += 1
                ui.log(
                    th.paint(f"[{idx}/{len(raw_files)}] ERREUR sur {raw_path.name} : {exc}", c_err),
                    err=True,
                )

        total_s = time.perf_counter() - t_global_start
        ui.finish(f"{len(raw_files)} RAW traités en {total_s:.2f} s ({errors_count} erreur(s))")
        return 0 if errors_count == 0 else 1

    except Exception as fatal_exc:
        ui.finish(f"Arrêt sur erreur : {fatal_exc}")
        print(f"Erreur fatale : {fatal_exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
