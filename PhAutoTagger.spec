# -*- mode: python ; coding: utf-8 -*-
"""
Spec PyInstaller (--onefile) pour PhAutoTagger (GUI + CLI, backends RAM++ & Florence-2).
Usage :
    pyinstaller --clean --noconfirm PhAutoTagger.spec
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT_DIR = Path(SPECPATH).resolve()

datas = []
binaries = []
for json_name in ("tags_fr.json", "black_list.json"):
    candidate = ROOT_DIR / json_name
    if candidate.is_file():
        datas.append((str(candidate), "."))

# torchvision >= 0.29 charge _C_stable.so / image_stable.so dynamiquement via torch.ops.load_library
try:
    import torchvision as _tv

    _tv_dir = Path(_tv.__file__).resolve().parent
    for _ext_pattern in ("*.so*", "*.pyd", "*.dll"):
        for _lib_file in _tv_dir.glob(_ext_pattern):
            if _lib_file.is_file():
                binaries.append((str(_lib_file), "torchvision"))
except Exception:
    pass

hiddenimports = [
    "app_env",
    "autotag",
    "florence2_backend",
    "gui",
    "PIL._tkinter_finder",
    "einops",
    "fairscale",
    "huggingface_hub",
    "safetensors",
    "scipy",
    "timm",
    "tokenizers",
    "torchvision._C_stable",
    "torchvision.image_stable",
    "transformers",
    "transformers.pytorch_utils",
]

for pkg in ("ram", "timm"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

for meta_pkg in ("transformers", "tokenizers", "huggingface-hub", "safetensors", "timm", "torch"):
    try:
        datas += copy_metadata(meta_pkg)
    except Exception:
        pass

excludes = [
    "IPython",
    "matplotlib",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
]

a = Analysis(
    [str(ROOT_DIR / "main.py")],
    pathex=[str(ROOT_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="PhAutoTagger",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
