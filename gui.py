#!/usr/bin/env python3
"""
Interface graphique (Tkinter + Pillow) pour PhAutoTagger (RAM / RAM++ & XMP).
Style terminal monochrome industriel inspired by Alien (MU/TH/UR 6000) :
  - Plein écran (F11 pour basculer, Echap pour quitter le plein écran)
  - Haut 1/3 gauche : objectif HAL circulaire (rouge en cours, vert terminé) + 'HAL' dessous
  - Haut 1/3 centre : aperçu grand format de la photo en cours d'analyse
  - Haut 1/3 droite : commandes et options de lancement
  - Dessous : résultats (liste des miniatures + auto-tags, et terminal optionnel)
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

import app_env
import autotag

CRT_BG = "#050806"
CRT_PANEL = "#09100c"
CRT_ITEM = "#070d09"
CRT_BORDER = "#1c5e33"
CRT_BORDER_BRIGHT = "#39e673"
CRT_FG = "#58ff8e"
CRT_FG_DIM = "#2b8a4b"
CRT_FG_BRIGHT = "#a8ffc4"
CRT_WARN = "#ffb84d"
CRT_ERR = "#ff5c5c"


def render_hal_eye_image(state: str = "running", width: int = 520, height: int = 340) -> Image.Image:
    """
    Dessine un objectif HAL 9000 géométriquement rond centré dans (width x height)
    avec le texte 'HAL' en dessous, sans reflet gris parasite.
    state : 'running' (rouge) ou 'done' (vert).
    """
    bg_color = (5, 8, 6)
    w = max(180, int(width))
    h = max(180, int(height))

    title_h = max(28, min(52, int(h * 0.13)))
    eye_area_h = max(110, h - title_h - 18)
    diameter = max(90, min(int(w * 0.78), int(eye_area_h * 0.95)))

    img = Image.new("RGBA", (w, h), (*bg_color, 255))
    draw = ImageDraw.Draw(img)

    cx = w / 2.0
    cy = 8.0 + eye_area_h / 2.0
    outer_r = diameter / 2.0

    if state == "done":
        halo_rgb = (10, 88, 38)
        iris_rgb = (32, 210, 92)
        core_rgb = (138, 255, 178)
        center_rgb = (232, 255, 240)
        accent_hex = "#58ff8e"
    else:
        halo_rgb = (115, 10, 10)
        iris_rgb = (214, 24, 24)
        core_rgb = (255, 92, 52)
        center_rgb = (255, 238, 168)
        accent_hex = "#ff5c4d"

    ring_w = max(2, int(outer_r * 0.04))
    draw.ellipse(
        [cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r],
        fill=(18, 34, 24, 255),
        outline=(88, 168, 114, 255),
        width=ring_w,
    )

    inner_bezel_r = outer_r * 0.84
    draw.ellipse(
        [cx - inner_bezel_r, cy - inner_bezel_r, cx + inner_bezel_r, cy + inner_bezel_r],
        fill=(8, 14, 10, 255),
        outline=(36, 86, 52, 255),
        width=max(1, ring_w - 1),
    )

    lens_r = outer_r * 0.75
    steps = 32
    for i in range(steps, 0, -1):
        frac = i / steps
        r_step = lens_r * frac
        if frac > 0.65:
            t = (frac - 0.65) / 0.35
            col = tuple(int(halo_rgb[k] * t + iris_rgb[k] * (1.0 - t)) for k in range(3))
        elif frac > 0.22:
            t = (frac - 0.22) / 0.43
            col = tuple(int(iris_rgb[k] * t + core_rgb[k] * (1.0 - t)) for k in range(3))
        else:
            t = frac / 0.22
            col = tuple(int(core_rgb[k] * t + center_rgb[k] * (1.0 - t)) for k in range(3))
        draw.ellipse([cx - r_step, cy - r_step, cx + r_step, cy + r_step], fill=(*col, 255))

    font_size = max(18, min(40, title_h - 4))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    label = "H A L"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    tx = (w - tw) / 2.0
    ty = min(h - (bbox[3] - bbox[1]) - 4, cy + outer_r + 6)
    draw.text((tx, ty), label, fill=(168, 255, 196, 255), font=font)

    img.info["accent_hex"] = accent_hex
    return img


def fit_image_in_box(pil_image: Image.Image, box_w: int, box_h: int) -> Image.Image:
    """Redimensionne une image RGB dans (box_w x box_h) en conservant les proportions."""
    w = max(40, int(box_w))
    h = max(40, int(box_h))
    bg = Image.new("RGB", (w, h), (5, 8, 6))
    thumb = pil_image.copy().convert("RGB")
    thumb.thumbnail((w - 10, h - 10), Image.Resampling.LANCZOS)
    px = (w - thumb.width) // 2
    py = (h - thumb.height) // 2
    bg.paste(thumb, (px, py))
    return bg


class AutoTaggerGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"MU/TH/UR // {app_env.APP_NAME} v{app_env.APP_VERSION} — HAL 9000 TERMINAL")
        self.configure(bg=CRT_BG)

        self.is_fullscreen = True
        self.attributes("-fullscreen", True)
        self.bind("<F11>", self._toggle_fullscreen)
        self.bind("<Escape>", self._exit_fullscreen)

        self.script_dir = app_env.get_app_dir()
        default_model = autotag.resolve_default_model(self.script_dir)
        default_tests_dir = self.script_dir / "tests"
        initial_folder = default_tests_dir if default_tests_dir.is_dir() else Path.home()

        self.msg_queue: queue.Queue[tuple] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.stop_event = threading.Event()

        self.hal_state = "running"
        self.hal_status_text = "STANDBY // READY"
        self._hal_photo: ImageTk.PhotoImage | None = None

        self._raw_preview_source: Image.Image | None = None
        self._preview_caption_default = "NO ACTIVE SPECIMEN"
        self._preview_photo: ImageTk.PhotoImage | None = None

        self._list_thumbnails: list[ImageTk.PhotoImage] = []

        self.folder_var = tk.StringVar(value=str(initial_folder))
        self.command_var = tk.StringVar(value="add")
        self.jpg_mode_var = tk.StringVar(value="sync")
        self.backend_var = tk.StringVar(value="ram")
        self.device_var = tk.StringVar(value="auto")
        self.model_var = tk.StringVar(value=str(default_model))
        self.prefix_var = tk.StringVar(value="auto|")
        self.limit_var = tk.StringVar(value="0")

        self.double_ext_var = tk.BooleanVar(value=True)
        self.recursive_var = tk.BooleanVar(value=False)
        self.no_fr_var = tk.BooleanVar(value=False)
        self.dry_run_var = tk.BooleanVar(value=True)
        self.show_terminal_var = tk.BooleanVar(value=False)

        self.status_var = tk.StringVar(value=self.hal_status_text)
        self.preview_caption_var = tk.StringVar(value=self._preview_caption_default)

        self._setup_styles()
        self._build_ui()
        self._redraw_hal()
        self._redraw_preview()
        self.after(80, self._poll_queue)

    def _toggle_fullscreen(self, _event=None) -> None:
        self.is_fullscreen = not self.is_fullscreen
        self.attributes("-fullscreen", self.is_fullscreen)
        self.after(60, self._layout_three_thirds)

    def _exit_fullscreen(self, _event=None) -> None:
        if self.is_fullscreen:
            self.is_fullscreen = False
            self.attributes("-fullscreen", False)
            self.after(60, self._layout_three_thirds)

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        mono = "Monospace"

        style.configure("CRT.TFrame", background=CRT_BG)
        style.configure("Panel.TFrame", background=CRT_PANEL, bordercolor=CRT_BORDER, relief="solid", borderwidth=1)
        style.configure("CRT.TLabel", background=CRT_BG, foreground=CRT_FG, font=(mono, 10))
        style.configure("Panel.TLabel", background=CRT_PANEL, foreground=CRT_FG, font=(mono, 10))
        style.configure("Header.TLabel", background=CRT_PANEL, foreground=CRT_FG_BRIGHT, font=(mono, 10, "bold"))

        style.configure(
            "CRT.TEntry",
            fieldbackground=CRT_BG,
            foreground=CRT_FG_BRIGHT,
            insertcolor=CRT_FG_BRIGHT,
            bordercolor=CRT_BORDER,
            lightcolor=CRT_BORDER,
            darkcolor=CRT_BORDER,
            font=(mono, 10),
        )
        style.configure(
            "CRT.TCombobox",
            fieldbackground=CRT_BG,
            background=CRT_PANEL,
            foreground=CRT_FG_BRIGHT,
            arrowcolor=CRT_FG,
            bordercolor=CRT_BORDER,
            font=(mono, 10),
        )
        style.map(
            "CRT.TCombobox",
            fieldbackground=[("readonly", CRT_BG)],
            foreground=[("readonly", CRT_FG_BRIGHT)],
            selectbackground=[("readonly", "#12381f")],
            selectforeground=[("readonly", CRT_FG_BRIGHT)],
        )

        style.configure(
            "CRT.TRadiobutton",
            background=CRT_PANEL,
            foreground=CRT_FG,
            indicatorcolor=CRT_BG,
            indicatorrelief="flat",
            font=(mono, 10),
        )
        style.map(
            "CRT.TRadiobutton",
            background=[("active", CRT_PANEL)],
            foreground=[("selected", CRT_FG_BRIGHT)],
            indicatorcolor=[("selected", CRT_FG_BRIGHT)],
        )

        style.configure(
            "CRT.TCheckbutton",
            background=CRT_PANEL,
            foreground=CRT_FG,
            indicatorcolor=CRT_BG,
            indicatorrelief="flat",
            font=(mono, 10),
        )
        style.map(
            "CRT.TCheckbutton",
            background=[("active", CRT_PANEL)],
            foreground=[("selected", CRT_FG_BRIGHT)],
            indicatorcolor=[("selected", CRT_FG_BRIGHT)],
        )

        style.configure(
            "CRT.TButton",
            background="#0d2114",
            foreground=CRT_FG_BRIGHT,
            bordercolor=CRT_BORDER,
            lightcolor=CRT_BORDER,
            darkcolor=CRT_BORDER,
            font=(mono, 10),
            padding=5,
        )
        style.map(
            "CRT.TButton",
            background=[("active", "#153621"), ("disabled", CRT_PANEL)],
            foreground=[("disabled", CRT_FG_DIM)],
        )

        style.configure(
            "Run.TButton",
            background="#12381f",
            foreground="#b8ffd0",
            bordercolor=CRT_BORDER_BRIGHT,
            lightcolor=CRT_BORDER_BRIGHT,
            darkcolor=CRT_BORDER,
            font=(mono, 10, "bold"),
            padding=6,
        )
        style.map(
            "Run.TButton",
            background=[("active", "#1b542f"), ("disabled", CRT_PANEL)],
            foreground=[("disabled", CRT_FG_DIM)],
        )

        style.configure(
            "CRT.Vertical.TScrollbar",
            background="#0e2617",
            troughcolor=CRT_BG,
            bordercolor=CRT_BORDER,
            arrowcolor=CRT_FG,
        )

    def _build_ui(self) -> None:
        mono = "Monospace"
        root = ttk.Frame(self, style="CRT.TFrame", padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        # 1) HAUT : 3 TIERS ÉGAUX (1/3 Œil HAL, 1/3 Aperçu, 1/3 Commandes/Options)
        self.top_row = tk.Frame(root, bg=CRT_BG)
        self.top_row.pack(fill=tk.X, pady=(0, 10))
        self.top_row.columnconfigure(0, weight=1, uniform="top3")
        self.top_row.columnconfigure(1, weight=1, uniform="top3")
        self.top_row.columnconfigure(2, weight=1, uniform="top3")

        # Tiers 1 : Œil HAL
        tier1_card = ttk.Frame(self.top_row, style="Panel.TFrame", padding=8)
        tier1_card.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 5))

        self.eye_canvas = tk.Canvas(
            tier1_card,
            height=340,
            bg=CRT_BG,
            highlightthickness=1,
            highlightbackground=CRT_BORDER,
        )
        self.eye_canvas.pack(fill=tk.BOTH, expand=True)
        self.eye_canvas.bind("<Configure>", lambda _e: self._redraw_hal())

        self.status_badge = tk.Label(
            tier1_card,
            textvariable=self.status_var,
            bg=CRT_PANEL,
            fg="#ff5c4d",
            font=(mono, 10, "bold"),
            anchor=tk.CENTER,
        )
        self.status_badge.pack(fill=tk.X, pady=(6, 0))

        # Tiers 2 : Aperçu photo en cours
        tier2_card = ttk.Frame(self.top_row, style="Panel.TFrame", padding=8)
        tier2_card.grid(row=0, column=1, sticky=tk.NSEW, padx=5)

        self.preview_canvas = tk.Canvas(
            tier2_card,
            height=340,
            bg=CRT_BG,
            highlightthickness=1,
            highlightbackground=CRT_BORDER,
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", lambda _e: self._redraw_preview())

        self.preview_caption = tk.Label(
            tier2_card,
            textvariable=self.preview_caption_var,
            bg=CRT_PANEL,
            fg=CRT_FG,
            font=(mono, 10),
            anchor=tk.CENTER,
        )
        self.preview_caption.pack(fill=tk.X, pady=(6, 0))

        # Tiers 3 : Commandes et options
        tier3_card = ttk.Frame(self.top_row, style="Panel.TFrame", padding=10)
        tier3_card.grid(row=0, column=2, sticky=tk.NSEW, padx=(5, 0))
        tier3_card.columnconfigure(1, weight=1)

        ttk.Label(tier3_card, text="> RAW_DIR :", style="Header.TLabel").grid(row=0, column=0, sticky=tk.W, padx=(0, 6), pady=(0, 6))
        ttk.Entry(tier3_card, textvariable=self.folder_var, style="CRT.TEntry").grid(row=0, column=1, sticky=tk.EW, padx=(0, 6), pady=(0, 6))
        ttk.Button(tier3_card, text="[...]", style="CRT.TButton", command=self._browse_folder).grid(row=0, column=2, pady=(0, 6))

        ttk.Label(tier3_card, text="> CMD :", style="Header.TLabel").grid(row=1, column=0, sticky=tk.W, padx=(0, 6), pady=(0, 6))
        cmd_frame = ttk.Frame(tier3_card, style="Panel.TFrame")
        cmd_frame.grid(row=1, column=1, columnspan=2, sticky=tk.W, pady=(0, 6))
        for val, text in (
            ("add", "ADD"),
            ("replace", "REPLACE"),
            ("remove", "REMOVE"),
            ("apply-jpg", "APPLY-JPG"),
        ):
            ttk.Radiobutton(
                cmd_frame,
                text=text,
                value=val,
                variable=self.command_var,
                style="CRT.TRadiobutton",
                command=self._on_command_change,
            ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(tier3_card, text="> FLAGS :", style="Header.TLabel").grid(row=2, column=0, sticky=tk.W, padx=(0, 6), pady=(0, 4))
        flags_a = ttk.Frame(tier3_card, style="Panel.TFrame")
        flags_a.grid(row=2, column=1, columnspan=2, sticky=tk.W, pady=(0, 4))
        ttk.Checkbutton(flags_a, text="--double-ext", variable=self.double_ext_var, style="CRT.TCheckbutton").pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(flags_a, text="--recursive", variable=self.recursive_var, style="CRT.TCheckbutton").pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(flags_a, text="--no-fr", variable=self.no_fr_var, style="CRT.TCheckbutton").pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(flags_a, text="--dry-run", variable=self.dry_run_var, style="CRT.TCheckbutton").pack(side=tk.LEFT)

        ttk.Label(tier3_card, text="> PARAMS :", style="Header.TLabel").grid(row=3, column=0, sticky=tk.W, padx=(0, 6), pady=(0, 6))
        flags_b = ttk.Frame(tier3_card, style="Panel.TFrame")
        flags_b.grid(row=3, column=1, columnspan=2, sticky=tk.W, pady=(0, 6))

        ttk.Label(flags_b, text="--prefix:", style="Panel.TLabel").pack(side=tk.LEFT)
        ttk.Entry(flags_b, textvariable=self.prefix_var, width=8, style="CRT.TEntry").pack(side=tk.LEFT, padx=(3, 8))

        ttk.Label(flags_b, text="--limit:", style="Panel.TLabel").pack(side=tk.LEFT)
        ttk.Entry(flags_b, textvariable=self.limit_var, width=5, style="CRT.TEntry").pack(side=tk.LEFT, padx=(3, 8))

        ttk.Label(flags_b, text="--mode:", style="Panel.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            flags_b,
            textvariable=self.jpg_mode_var,
            values=("sync", "add", "replace", "remove"),
            state="readonly",
            width=8,
            style="CRT.TCombobox",
        ).pack(side=tk.LEFT, padx=(3, 0))

        ttk.Label(tier3_card, text="> MODEL :", style="Header.TLabel").grid(row=4, column=0, sticky=tk.W, padx=(0, 6), pady=(0, 8))
        model_ctl_frame = ttk.Frame(tier3_card, style="Panel.TFrame")
        model_ctl_frame.grid(row=4, column=1, sticky=tk.EW, padx=(0, 6), pady=(0, 8))
        model_ctl_frame.columnconfigure(2, weight=1)
        backend_combo = ttk.Combobox(
            model_ctl_frame,
            textvariable=self.backend_var,
            values=("ram", "florence2"),
            state="readonly",
            width=10,
            style="CRT.TCombobox",
        )
        backend_combo.grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        backend_combo.bind("<<ComboboxSelected>>", self._on_backend_changed)
        ttk.Combobox(
            model_ctl_frame,
            textvariable=self.device_var,
            values=app_env.SUPPORTED_DEVICES,
            state="readonly",
            width=6,
            style="CRT.TCombobox",
        ).grid(row=0, column=1, sticky=tk.W, padx=(0, 6))
        ttk.Entry(model_ctl_frame, textvariable=self.model_var, style="CRT.TEntry").grid(row=0, column=2, sticky=tk.EW)
        ttk.Button(tier3_card, text="[...]", style="CRT.TButton", command=self._browse_model).grid(row=4, column=2, pady=(0, 8))

        btns_row1 = ttk.Frame(tier3_card, style="Panel.TFrame")
        btns_row1.grid(row=5, column=0, columnspan=3, sticky=tk.EW, pady=(0, 6))

        self.run_btn = ttk.Button(btns_row1, text="▶ EXECUTE", style="Run.TButton", command=self._start_run)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.stop_btn = ttk.Button(btns_row1, text="■ ABORT", style="CRT.TButton", command=self._stop_run, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(btns_row1, text="[CLEAR]", style="CRT.TButton", command=self._clear_all).pack(side=tk.LEFT)

        btns_row2 = ttk.Frame(tier3_card, style="Panel.TFrame")
        btns_row2.grid(row=6, column=0, columnspan=3, sticky=tk.EW)

        ttk.Checkbutton(
            btns_row2,
            text="TERMINAL",
            variable=self.show_terminal_var,
            style="CRT.TCheckbutton",
            command=self._toggle_terminal,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Button(
            btns_row2,
            text="[F11 FULLSCREEN]",
            style="CRT.TButton",
            command=self._toggle_fullscreen,
        ).pack(side=tk.LEFT)

        # 2) EN DESSOUS : RÉSULTATS (Miniatures + Auto-tags au fur et à mesure)
        gallery_card = ttk.Frame(root, style="Panel.TFrame", padding=8)
        gallery_card.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        ttk.Label(
            gallery_card,
            text="> RESULTS // SPECIMENS & AUTO-TAGS :",
            style="Header.TLabel",
        ).pack(anchor=tk.W, pady=(0, 6))

        gallery_container = ttk.Frame(gallery_card, style="Panel.TFrame")
        gallery_container.pack(fill=tk.BOTH, expand=True)

        self.gallery_canvas = tk.Canvas(
            gallery_container,
            bg=CRT_BG,
            highlightthickness=1,
            highlightbackground=CRT_BORDER,
        )
        gallery_scroll = ttk.Scrollbar(gallery_container, orient=tk.VERTICAL, style="CRT.Vertical.TScrollbar", command=self.gallery_canvas.yview)
        self.gallery_canvas.configure(yscrollcommand=gallery_scroll.set)

        self.gallery_inner = tk.Frame(self.gallery_canvas, bg=CRT_BG)
        self.gallery_window_id = self.gallery_canvas.create_window((0, 0), window=self.gallery_inner, anchor=tk.NW)

        self.gallery_inner.bind("<Configure>", self._on_gallery_inner_configure)
        self.gallery_canvas.bind("<Configure>", self._on_gallery_canvas_configure)
        self.gallery_canvas.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.gallery_canvas.bind_all("<Button-4>", self._on_mousewheel, add="+")
        self.gallery_canvas.bind_all("<Button-5>", self._on_mousewheel, add="+")

        self.gallery_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        gallery_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # 3) TOUT EN BAS (OPTIONNEL) : Terminal de logs
        self.terminal_card = ttk.Frame(root, style="Panel.TFrame", padding=8)
        ttk.Label(self.terminal_card, text="> RAW_TTY_STREAM :", style="Header.TLabel").pack(anchor=tk.W, pady=(0, 4))

        term_container = ttk.Frame(self.terminal_card, style="Panel.TFrame")
        term_container.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(
            term_container,
            height=9,
            bg=CRT_BG,
            fg=CRT_FG,
            insertbackground=CRT_FG_BRIGHT,
            font=(mono, 10),
            wrap=tk.WORD,
            state=tk.DISABLED,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=CRT_BORDER,
            padx=8,
            pady=6,
        )
        term_scroll = ttk.Scrollbar(term_container, orient=tk.VERTICAL, style="CRT.Vertical.TScrollbar", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=term_scroll.set)

        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        term_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._configure_log_tags()
        self._toggle_terminal()
        self.after(80, self._layout_three_thirds)

    def _layout_three_thirds(self) -> None:
        self.update_idletasks()
        total_w = max(900, self.top_row.winfo_width() - 20)
        third_w = total_w // 3
        self.eye_canvas.configure(width=third_w)
        self.preview_canvas.configure(width=third_w)
        self._redraw_hal()
        self._redraw_preview()

    def _toggle_terminal(self) -> None:
        if self.show_terminal_var.get():
            self.terminal_card.pack(fill=tk.BOTH, expand=False)
        else:
            self.terminal_card.pack_forget()

    def _on_gallery_inner_configure(self, _event=None) -> None:
        self.gallery_canvas.configure(scrollregion=self.gallery_canvas.bbox("all"))

    def _on_gallery_canvas_configure(self, event) -> None:
        self.gallery_canvas.itemconfigure(self.gallery_window_id, width=event.width)

    def _on_mousewheel(self, event) -> None:
        widget_under_cursor = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
        if widget_under_cursor is None or widget_under_cursor == self.log_text:
            return
        if event.num == 4 or (getattr(event, "delta", 0) > 0):
            self.gallery_canvas.yview_scroll(-3, "units")
        elif event.num == 5 or (getattr(event, "delta", 0) < 0):
            self.gallery_canvas.yview_scroll(3, "units")

    def _configure_log_tags(self) -> None:
        mono = "Monospace"
        self.log_text.tag_configure("info", foreground=CRT_FG_BRIGHT)
        self.log_text.tag_configure("counter", foreground=CRT_FG, font=(mono, 10, "bold"))
        self.log_text.tag_configure("file", foreground=CRT_FG_BRIGHT, font=(mono, 10, "bold"))
        self.log_text.tag_configure("meta", foreground=CRT_FG_DIM)
        self.log_text.tag_configure("dry", foreground=CRT_WARN, font=(mono, 10, "bold"))
        self.log_text.tag_configure("ok", foreground=CRT_FG)
        self.log_text.tag_configure("autotag", foreground=CRT_BG, background=CRT_FG, font=(mono, 10, "bold"))
        self.log_text.tag_configure("err", foreground=CRT_ERR, font=(mono, 10, "bold"))

    def _redraw_hal(self) -> None:
        w = max(200, self.eye_canvas.winfo_width())
        h = max(220, self.eye_canvas.winfo_height())
        pil_img = render_hal_eye_image(state=self.hal_state, width=w, height=h)
        self._hal_photo = ImageTk.PhotoImage(pil_img)
        self.eye_canvas.delete("all")
        self.eye_canvas.create_image(w // 2, h // 2, image=self._hal_photo, anchor=tk.CENTER)
        self.status_badge.configure(fg=pil_img.info.get("accent_hex", "#ff5c4d"))

    def _set_hal_state(self, state: str, status_text: str) -> None:
        self.hal_state = state
        self.hal_status_text = status_text
        self.status_var.set(status_text)
        self._redraw_hal()

    def _redraw_preview(self) -> None:
        w = max(200, self.preview_canvas.winfo_width())
        h = max(220, self.preview_canvas.winfo_height())
        self.preview_canvas.delete("all")
        if self._raw_preview_source is not None:
            fitted = fit_image_in_box(self._raw_preview_source, w, h)
            self._preview_photo = ImageTk.PhotoImage(fitted)
            self.preview_canvas.create_image(w // 2, h // 2, image=self._preview_photo, anchor=tk.CENTER)
        else:
            self._preview_photo = None
            self.preview_canvas.create_text(
                w // 2,
                h // 2,
                text=self._preview_caption_default,
                fill=CRT_FG_DIM,
                font=("Monospace", 12, "bold"),
            )

    def _clear_preview(self, caption: str = "NO ACTIVE SPECIMEN") -> None:
        self._raw_preview_source = None
        self._preview_caption_default = caption
        self.preview_caption_var.set(caption)
        self._redraw_preview()

    def _set_preview_image(self, pil_image: Image.Image, label: str) -> None:
        self._raw_preview_source = pil_image.copy().convert("RGB")
        self.preview_caption_var.set(f"FILE // {label}")
        self._redraw_preview()

    def _add_gallery_item(
        self,
        pil_image: Image.Image | None,
        title_text: str,
        meta_text: str,
        tags: list[str],
        prefix: str = "auto|",
    ) -> None:
        mono = "Monospace"
        row = tk.Frame(self.gallery_inner, bg=CRT_ITEM, highlightbackground=CRT_BORDER, highlightthickness=1)
        row.pack(fill=tk.X, padx=4, pady=4)

        thumb_canvas = tk.Canvas(row, width=136, height=92, bg=CRT_BG, highlightthickness=1, highlightbackground=CRT_BORDER)
        thumb_canvas.pack(side=tk.LEFT, padx=(8, 12), pady=6)

        if pil_image is not None:
            thumb = fit_image_in_box(pil_image, 136, 92)
            tk_thumb = ImageTk.PhotoImage(thumb)
            self._list_thumbnails.append(tk_thumb)
            thumb_canvas.create_image(68, 46, image=tk_thumb, anchor=tk.CENTER)
        else:
            thumb_canvas.create_text(68, 46, text="[XMP]", fill=CRT_FG_DIM, font=(mono, 10, "bold"))

        info_col = tk.Frame(row, bg=CRT_ITEM)
        info_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10), pady=6)

        header_line = tk.Frame(info_col, bg=CRT_ITEM)
        header_line.pack(fill=tk.X)

        tk.Label(
            header_line,
            text=title_text,
            bg=CRT_ITEM,
            fg=CRT_FG_BRIGHT,
            font=(mono, 10, "bold"),
            anchor=tk.W,
        ).pack(side=tk.LEFT)

        tk.Label(
            header_line,
            text=f"  // {meta_text}",
            bg=CRT_ITEM,
            fg=CRT_FG_DIM,
            font=(mono, 9),
            anchor=tk.W,
        ).pack(side=tk.LEFT)

        tags_wrap = tk.Frame(info_col, bg=CRT_ITEM)
        tags_wrap.pack(fill=tk.X, pady=(6, 0))

        auto_tags = [t for t in tags if (not prefix or t.startswith(prefix))]
        other_tags = [t for t in tags if prefix and not t.startswith(prefix)]

        if not auto_tags and not other_tags:
            tk.Label(
                tags_wrap,
                text="[NO TAGS]",
                bg=CRT_ITEM,
                fg=CRT_FG_DIM,
                font=(mono, 9),
            ).pack(side=tk.LEFT)
        else:
            for t in auto_tags:
                tk.Label(
                    tags_wrap,
                    text=f" {t} ",
                    bg=CRT_FG,
                    fg=CRT_BG,
                    font=(mono, 9, "bold"),
                    padx=4,
                    pady=1,
                ).pack(side=tk.LEFT, padx=(0, 5), pady=2)

            for t in other_tags:
                tk.Label(
                    tags_wrap,
                    text=f" {t} ",
                    bg="#0e2215",
                    fg=CRT_FG,
                    highlightbackground=CRT_BORDER,
                    highlightthickness=1,
                    font=(mono, 9),
                    padx=4,
                    pady=1,
                ).pack(side=tk.LEFT, padx=(0, 5), pady=2)

        self.gallery_canvas.update_idletasks()
        self.gallery_canvas.configure(scrollregion=self.gallery_canvas.bbox("all"))
        self.gallery_canvas.yview_moveto(1.0)

    def _on_command_change(self) -> None:
        cmd = self.command_var.get()
        if cmd == "apply-jpg":
            self.status_var.set("CMD: APPLY-JPG // XMP -> JPEG")
        elif cmd == "remove":
            self.status_var.set("CMD: REMOVE // PURGE AUTO-TAGS")
        else:
            backend = self.backend_var.get().strip().upper() or "RAM"
            self.status_var.set(f"CMD: {cmd.upper()} // {backend} -> XMP")

    def _browse_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.folder_var.get() or str(self.script_dir))
        if chosen:
            self.folder_var.set(chosen)

    def _on_backend_changed(self, _event=None) -> None:
        backend = self.backend_var.get().strip().lower()
        current = self.model_var.get().strip()
        if backend == "florence2":
            if not current or current.endswith(".pth"):
                self.model_var.set("microsoft/Florence-2-large")
        else:
            if not current or ("/" in current and not current.startswith("/")):
                self.model_var.set(str(autotag.resolve_default_model(self.script_dir)))

    def _browse_model(self) -> None:
        models_dir = app_env.resolve_models_dir()
        initial_models = models_dir if models_dir.is_dir() else self.script_dir
        if self.backend_var.get().strip().lower() == "florence2":
            chosen = filedialog.askdirectory(initialdir=str(initial_models))
        else:
            chosen = filedialog.askopenfilename(
                initialdir=str(initial_models),
                filetypes=[("PyTorch checkpoint", "*.pth"), ("Tous les fichiers", "*.*")],
            )
        if chosen:
            self.model_var.set(chosen)

    def _clear_all(self) -> None:
        for child in self.gallery_inner.winfo_children():
            child.destroy()
        self._list_thumbnails.clear()
        self.gallery_canvas.configure(scrollregion=(0, 0, 0, 0))

        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _append_segments(self, segments: list[tuple[str, str | None]]) -> None:
        self.log_text.configure(state=tk.NORMAL)
        for text, tag in segments:
            if tag:
                self.log_text.insert(tk.END, text, tag)
            else:
                self.log_text.insert(tk.END, text)
        self.log_text.insert(tk.END, "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _append_tag_line(self, prefix_label: str, tags: list[str]) -> None:
        segs: list[tuple[str, str | None]] = [(prefix_label, None)]
        if not tags:
            segs.append(("(none)", "meta"))
        else:
            for i, t in enumerate(tags):
                if i > 0:
                    segs.append((", ", "meta"))
                segs.append((f" {t} ", "autotag" if t.startswith("auto|") else None))
        self._append_segments(segs)

    def _start_run(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return

        input_path = Path(self.folder_var.get().strip())
        if not input_path.exists():
            self._append_segments([(f"ERR : path not found -> {input_path}", "err")])
            return

        try:
            limit = int(self.limit_var.get().strip() or "0")
            if limit < 0:
                raise ValueError
        except ValueError:
            self._append_segments([("ERR : --limit must be an integer >= 0.", "err")])
            return

        self.stop_event.clear()
        self.run_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        for child in self.gallery_inner.winfo_children():
            child.destroy()
        self._list_thumbnails.clear()

        cmd = self.command_var.get()
        self._set_hal_state("running", f"ACTIVE // {cmd.upper()} RUNNING...")
        self._clear_preview("ACQUIRING SPECIMEN..." if cmd in ("add", "replace") else "PREVIEW BYPASSED")
        self._append_segments([(f"=== INIT {cmd.upper()} : {input_path} ===", "info")])

        todo_file = app_env.resolve_writable_file_path("tags_fr_todo.json")
        tags_file = app_env.resolve_resource_read_path("tags_fr.json")
        black_list_file = app_env.resolve_resource_read_path("black_list.json")

        params = {
            "input_path": input_path,
            "command": cmd,
            "jpg_mode": self.jpg_mode_var.get(),
            "backend": self.backend_var.get().strip().lower(),
            "device": self.device_var.get().strip().lower(),
            "model_target": self.model_var.get().strip(),
            "model_path": Path(self.model_var.get().strip()),
            "tags_file": tags_file,
            "todo_file": todo_file,
            "black_list_file": black_list_file,
            "prefix": self.prefix_var.get(),
            "limit": limit,
            "double_ext": self.double_ext_var.get(),
            "recursive": self.recursive_var.get(),
            "no_fr": self.no_fr_var.get(),
            "dry_run": self.dry_run_var.get(),
        }

        self.worker_thread = threading.Thread(target=self._run_worker, args=(params,), daemon=True)
        self.worker_thread.start()

    def _stop_run(self) -> None:
        self.stop_event.set()
        self.status_var.set("ABORT SIGNAL SENT...")

    def _run_worker(self, p: dict) -> None:
        t0 = time.perf_counter()
        errors = 0
        try:
            app_env.require_exiftool()
            raw_files = autotag.collect_raw_files(p["input_path"], recursive=p["recursive"])
            if p["limit"] > 0:
                raw_files = raw_files[: p["limit"]]

            if not raw_files:
                self.msg_queue.put(("log_segs", [("No RAW files detected.", "meta")]))
                self.msg_queue.put(("done", "COMPLETE (0 RAW)"))
                return

            if p["command"] == "apply-jpg":
                self.msg_queue.put((
                    "log_segs",
                    [(
                        f"SYNC JPEG (mode='{p['jpg_mode']}') FROM .XMP "
                        f"ON {len(raw_files)} RAW...",
                        "info",
                    )],
                ))
                jpg_cache: dict[Path, list[Path]] = {}
                for idx, raw_path in enumerate(raw_files, start=1):
                    if self.stop_event.is_set():
                        self.msg_queue.put(("log_segs", [("PROCESS ABORTED BY OPERATOR.", "dry")]))
                        break
                    self.msg_queue.put(("status", f"[{idx}/{len(raw_files)}] SYNC : {raw_path.name}"))
                    try:
                        xmp_path = autotag.get_xmp_path(raw_path, double_ext=p["double_ext"])
                        xmp_auto_tags, jpg_updated = autotag.propagate_from_xmp_to_jpegs(
                            raw_path=raw_path,
                            xmp_path=xmp_path,
                            mode=p["jpg_mode"],
                            prefix=p["prefix"],
                            dry_run=p["dry_run"],
                            jpg_cache=jpg_cache,
                        )
                        dry_str = f" [DRY-RUN {p['jpg_mode']}]" if p["dry_run"] else ""
                        self.msg_queue.put((
                            "log_segs",
                            [
                                (f"[{idx}/{len(raw_files)}] ", "counter"),
                                (raw_path.name, "file"),
                                (f" ({xmp_path.name})", "meta"),
                                (dry_str, "dry") if dry_str else ("", None),
                            ],
                        ))
                        self.msg_queue.put(("tag_line", "   -> XMP AUTO-TAGS : ", xmp_auto_tags))
                        jpg_info = f"JPG UPDATED : {', '.join(jpg_updated)}" if jpg_updated else "JPG UPDATED : none"
                        self.msg_queue.put((
                            "gallery_item",
                            None,
                            f"[{idx}/{len(raw_files)}] {raw_path.name}{dry_str}",
                            f"{xmp_path.name} • {jpg_info}",
                            xmp_auto_tags,
                            p["prefix"],
                        ))
                    except Exception as exc:
                        errors += 1
                        self.msg_queue.put(("log_segs", [(f"[{idx}/{len(raw_files)}] ERR {raw_path.name} : {exc}", "err")]))

                elapsed = time.perf_counter() - t0
                self.msg_queue.put(("done", f"COMPLETE IN {elapsed:.2f}s ({errors} ERR)"))
                return

            backend_kind = "ram"
            loaded_bundle = None
            device = "cpu"
            todo_store = None
            tag_map_fr = None
            stop_tags = None

            if p["command"] in ("add", "replace"):
                tag_map_fr = autotag.load_tag_map_fr(p["tags_file"])
                stop_tags = autotag.load_black_list(p["black_list_file"])
                todo_store = autotag.TodoTagStore(p["todo_file"])
                todo_store.record_untranslated([])
                self.msg_queue.put((
                    "log_segs",
                    [(f"TODO_FILE : {p['todo_file'].resolve()}", "info")],
                ))

                import torch
                torch_mod = torch
                device, device_label = app_env.resolve_device(torch_mod, p.get("device", "auto"))
                backend_choice = p.get("backend", "ram")
                model_target = autotag.resolve_backend_model_target(
                    backend_choice,
                    p.get("model_target", p.get("model_path")),
                    self.script_dir,
                )
                model_label = Path(model_target).name if "/" not in model_target or model_target.startswith("/") else model_target
                self.msg_queue.put(("status", f"LOADING [{backend_choice.upper()}] ({device_label})..."))
                self.msg_queue.put(("log_segs", [(f"Loading [{backend_choice}] on {device_label} ({model_label})...", "info")]))
                tm0 = time.perf_counter()
                backend_kind, loaded_bundle = autotag.load_backend_model(backend_choice, model_target, device=device)
                self.msg_queue.put((
                    "log_segs",
                    [(f"Model ready in {time.perf_counter() - tm0:.2f}s", "ok"), (f" ({len(raw_files)} RAW).", "meta")],
                ))

            for idx, raw_path in enumerate(raw_files, start=1):
                if self.stop_event.is_set():
                    self.msg_queue.put(("log_segs", [("PROCESS ABORTED BY OPERATOR.", "dry")]))
                    break

                t_item = time.perf_counter()
                self.msg_queue.put(("status", f"[{idx}/{len(raw_files)}] {p['command'].upper()} : {raw_path.name}"))
                try:
                    xmp_path = autotag.get_xmp_path(raw_path, double_ext=p["double_ext"])
                    existing_xmp = autotag.read_xmp_subjects(xmp_path)

                    if p["command"] == "remove":
                        updated_xmp = autotag.apply_mode_to_subjects(
                            existing=existing_xmp,
                            mode="remove",
                            prefix=p["prefix"],
                        )
                        removed_count = len(existing_xmp) - len(updated_xmp)
                        if updated_xmp != existing_xmp and not p["dry_run"]:
                            autotag.write_xmp_subjects(xmp_path, updated_xmp)
                        dry_str = " [DRY-RUN]" if p["dry_run"] else ""
                        self.msg_queue.put((
                            "log_segs",
                            [
                                (f"[{idx}/{len(raw_files)}] ", "counter"),
                                (raw_path.name, "file"),
                                (dry_str, "dry") if dry_str else ("", None),
                                (" : ", None),
                                (f"-{removed_count} auto-tag(s)", "ok"),
                                (" -> ", None),
                                (xmp_path.name, "meta"),
                            ],
                        ))
                        self.msg_queue.put((
                            "gallery_item",
                            None,
                            f"[{idx}/{len(raw_files)}] {raw_path.name}{dry_str}",
                            f"{xmp_path.name} • -{removed_count} auto-tag(s)",
                            updated_xmp,
                            p["prefix"],
                        ))
                        continue

                    img = autotag.extract_preview_image(raw_path)
                    img_copy = img.copy()
                    self.msg_queue.put(("preview", (img_copy, raw_path.name)))

                    before_todo = set(todo_store._entries.keys()) if todo_store is not None else set()
                    predicted = autotag.predict_image_tags(
                        backend_kind=backend_kind,
                        loaded_model=loaded_bundle,
                        pil_image=img,
                        device=device,
                        translate_fr=not p["no_fr"],
                        prefix=p["prefix"],
                        tag_map_fr=tag_map_fr,
                        stop_tags=stop_tags,
                        todo_store=todo_store,
                    )
                    newly_todo = (
                        sorted(set(todo_store._entries.keys()) - before_todo)
                        if todo_store is not None
                        else []
                    )
                    updated_xmp = autotag.apply_mode_to_subjects(
                        existing=existing_xmp,
                        mode=p["command"],
                        tags_to_apply=predicted,
                        prefix=p["prefix"],
                    )
                    if not p["dry_run"]:
                        autotag.write_xmp_subjects(xmp_path, updated_xmp)

                    dt = time.perf_counter() - t_item
                    dry_str = f" [DRY-RUN {p['command']}]" if p["dry_run"] else ""
                    self.msg_queue.put((
                        "log_segs",
                        [
                            (f"[{idx}/{len(raw_files)}] ", "counter"),
                            (raw_path.name, "file"),
                            (f" ({dt:.2f}s)", "meta"),
                            (dry_str, "dry") if dry_str else ("", None),
                        ],
                    ))
                    self.msg_queue.put(("tag_line", f"   -> XMP ({xmp_path.name}) : ", updated_xmp))
                    if newly_todo:
                        self.msg_queue.put((
                            "log_segs",
                            [
                                ("   -> TODO ADDED : ", "dry"),
                                (", ".join(newly_todo), "meta"),
                            ],
                        ))
                    self.msg_queue.put((
                        "gallery_item",
                        img_copy,
                        f"[{idx}/{len(raw_files)}] {raw_path.name}{dry_str}",
                        f"{dt:.2f}s • {xmp_path.name}",
                        updated_xmp,
                        p["prefix"],
                    ))

                except Exception as exc:
                    errors += 1
                    self.msg_queue.put(("log_segs", [(f"[{idx}/{len(raw_files)}] ERR {raw_path.name} : {exc}", "err")]))

            elapsed = time.perf_counter() - t0
            self.msg_queue.put(("done", f"COMPLETE IN {elapsed:.2f}s ({errors} ERR)"))

        except Exception as fatal:
            self.msg_queue.put(("log_segs", [(f"FATAL ERR : {fatal}", "err")]))
            self.msg_queue.put(("done", f"FAULT : {fatal}"))

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]
                if kind == "status":
                    self.status_var.set(str(item[1]))
                elif kind == "preview":
                    pil_img, fname = item[1]
                    self._set_preview_image(pil_img, fname)
                elif kind == "gallery_item":
                    _, thumb_pil, title_txt, meta_txt, tags_list, pref = item
                    self._add_gallery_item(thumb_pil, title_txt, meta_txt, tags_list, prefix=pref)
                elif kind == "log_segs":
                    self._append_segments(item[1])
                elif kind == "tag_line":
                    label, tags = item[1], item[2]
                    self._append_tag_line(label, tags)
                elif kind == "done":
                    self._set_hal_state("done", str(item[1]))
                    self._append_segments([(f"=== {item[1]} ===\n", "ok")])
                    self.run_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)


def main() -> int:
    app = AutoTaggerGUI()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
