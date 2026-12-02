# PhAutoTagger (RAM++ / Florence-2 & XMP)

Outil d'auto-tagging d'images et de fichiers RAW via **RAM++** (*Recognize Anything Plus Plus*) ou **Florence-2**, avec gestion des mots-clés dans les sidecars `.xmp` et synchronisation différée vers les JPEG.

---

## 1. Installation

### Prérequis système
* **Python 3.11 / 3.12+** recommandé (avec `tkinter` installé pour l'interface graphique, ex. `python3-tk` sous Debian/Ubuntu ou `python3-tkinter` sous Fedora)
* **ExifTool** installé et accessible dans le `PATH` (`exiftool`)

### Dépendances Python (multi-GPU : AMD Radeon, Intel Arc, NVIDIA, CPU)
Créez un environnement virtuel isolé (sans `--system-site-packages`) puis installez **PyTorch + torchvision** selon votre matériel :

```bash
python3 -m venv .venv-build
source .venv-build/bin/activate

# AMD Radeon (ROCm) :
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
# OU Intel Arc (XPU) :
# pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
# OU NVIDIA (CUDA) :
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# OU CPU uniquement :
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
pip install --no-deps git+https://github.com/xinyu1205/recognize-anything.git
```

### Modèles IA & fichiers de configuration
Placez le checkpoint RAM++ dans le sous-dossier `models/` à côté du programme (ou dans `~/.local/share/PhAutoTagger/models/`) :
```text
PhAutoTagger/
├── main.py                 # Point d'entrée unifié (GUI + CLI)
├── autotag.py              # Moteur CLI et gestion XMP
├── florence2_backend.py    # Backend Florence-2
├── gui.py                  # Interface graphique HAL 9000
├── app_env.py              # Chemins packagés, multi-GPU, vérif ExifTool
├── tags_fr.json            # Dictionnaire de traduction EN -> FR (optionnel)
├── tags_fr_todo.json       # Généré automatiquement pour les tags non traduits
├── black_list.json         # Liste des tags anglais à ignorer (optionnel)
└── models/
    └── ram_plus_swin_large_14m.pth
```
*(RAM++ téléchargeable depuis Hugging Face : `xinyu1205/recognize-anything-plus-model` -> `ram_plus_swin_large_14m.pth` ; Florence-2 par défaut : `microsoft/Florence-2-large`, ou chemin vers un dossier local pré-téléchargé.)*

---

## 2. Utilisation unifiée (`main.py`)

* **Lancer l'interface graphique** :
  ```bash
  python3 main.py
  ```
  *(ou `python3 gui.py`)*
* **Lancer en CLI** :
  ```bash
  python3 main.py add /chemin/vers/raw --double-ext
  ```
  *(ou `python3 autotag.py add ...`)*

### Commandes principales
* **Ajouter** des auto-tags sans écraser les tags existants :
  ```bash
  python3 main.py add /chemin/vers/raw --double-ext
  ```
* **Utiliser Florence-2** et choisir le matériel (`auto`, `cuda`, `rocm`, `xpu`, `mps`, `cpu`) :
  ```bash
  python3 main.py add /chemin/vers/raw --double-ext --backend florence2 --device auto
  ```
* **Remplacer** uniquement les anciens auto-tags (`auto|...`) par les nouveaux :
  ```bash
  python3 main.py replace /chemin/vers/raw --double-ext
  ```
* **Supprimer** tous les auto-tags des `.xmp` (sans charger le modèle IA) :
  ```bash
  python3 main.py remove /chemin/vers/raw --double-ext
  ```
* **Synchroniser** les auto-tags des `.xmp` vers les JPEG des sous-dossiers :
  ```bash
  python3 main.py apply-jpg /chemin/vers/raw --double-ext --mode sync
  ```

### Options utiles
* `--backend {ram,florence2}` : moteur d'inférence (`ram` par défaut)
* `--device {auto,cuda,rocm,xpu,mps,cpu}` : cible PyTorch (`auto` détecte CUDA/ROCm, Intel XPU, MPS, sinon CPU)
* `--double-ext` : lit/écrit `photo.ARW.xmp` (format darktable) au lieu de `photo.xmp`
* `--recursive` : parcourt les sous-dossiers récursivement
* `--limit N` : limite le traitement aux `N` premiers fichiers RAW
* `--no-fr` : conserve les tags en anglais
* `--dry-run` : simule l'exécution sans modifier les fichiers
* `--no-ui` : désactive l'en-tête graphique terminal

---

## 3. Compiler en un seul exécutable (`--onefile`)

Depuis votre environnement virtuel configuré avec PyTorch (ROCm, XPU, CUDA ou CPU) et `requirements.txt` :

```bash
chmod +x scripts/build_onefile.sh
./scripts/build_onefile.sh
```

Le binaire unique est généré dans `dist/PhAutoTagger` :
* `./dist/PhAutoTagger` → ouvre l'interface graphique
* `./dist/PhAutoTagger add /chemin/vers/raw --double-ext` → exécute en CLI

> **Note sur les modèles et JSON :**
> * Le script copie `tags_fr.json` et `black_list.json` dans `dist/` (sans écraser s'ils y sont déjà) pour que tu puisses les modifier sans recompiler ; les fichiers à la racine servent de templates.
> * Les poids (`models/`) ne sont pas intégrés dans l'exécutable : tu peux les laisser dans `models/` à la racine du dépôt (l'exécutable dans `dist/` les détecte automatiquement), les placer à côté du binaire, ou dans `~/.local/share/PhAutoTagger/models/`.
