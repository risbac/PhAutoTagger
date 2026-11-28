# PhAutoTagger (RAM++ & XMP)

Outil d'auto-tagging d'images et de fichiers RAW via **RAM++** (*Recognize Anything Plus Plus*), avec gestion des mots-clés dans les sidecars `.xmp` et synchronisation différée vers les JPEG.

---

## 1. Installation

### Prérequis système
* **Python 3.10+** (avec `tkinter` installé pour l'interface graphique, ex. `python3-tk` sous Debian/Ubuntu)
* **ExifTool** installé et accessible dans le `PATH` (`exiftool`)

### Dépendances Python
Installez PyTorch, Pillow, Transformers et le package `ram` (*Recognize Anything*) :

```bash
pip install torch torchvision pillow timm transformers fairscale scipy
pip install git+https://github.com/xinyu1205/recognize-anything.git
```

### Modèle IA & fichiers de configuration
Placez le checkpoint RAM++ dans le sous-dossier `models/` à côté des scripts :
```text
PhAutoTagger/
├── autotag.py
├── gui.py
├── tags_fr.json          # Dictionnaire de traduction EN -> FR (optionnel)
├── tags_fr_todo.json     # Généré automatiquement pour les tags non traduits
├── black_list.json       # Liste des tags anglais à ignorer (optionnel)
└── models/
    └── ram_plus_swin_large_14m.pth
```
*(Téléchargeable depuis Hugging Face : `xinyu1205/recognize-anything-plus-model` -> `ram_plus_swin_large_14m.pth`)*

---

## 2. Utilisation en CLI (`autotag.py`)

### Commandes principales
* **Ajouter** des auto-tags sans écraser les tags existants :
  ```bash
  python3 autotag.py add /chemin/vers/raw --double-ext
  ```
* **Remplacer** uniquement les anciens auto-tags (`auto|...`) par les nouveaux :
  ```bash
  python3 autotag.py replace /chemin/vers/raw --double-ext
  ```
* **Supprimer** tous les auto-tags des `.xmp` (sans charger le modèle IA) :
  ```bash
  python3 autotag.py remove /chemin/vers/raw --double-ext
  ```
* **Synchroniser** les auto-tags des `.xmp` vers les JPEG des sous-dossiers :
  ```bash
  python3 autotag.py apply-jpg /chemin/vers/raw --double-ext --mode sync
  ```

### Options utiles
* `--double-ext` : lit/écrit `photo.ARW.xmp` (format darktable) au lieu de `photo.xmp`
* `--recursive` : parcourt les sous-dossiers récursivement
* `--limit N` : limite le traitement aux `N` premiers fichiers RAW
* `--no-fr` : conserve les tags en anglais
* `--dry-run` : simule l'exécution sans modifier les fichiers
* `--no-ui` : désactive l'en-tête graphique terminal

---

## 3. Utilisation en GUI (`gui.py`)

Lancez l'interface graphique :
```bash
python3 gui.py
```

1. **RAW_DIR** : sélectionnez le dossier contenant vos fichiers RAW (`[...]`).
2. **CMD** : choisissez l'action (`ADD`, `REPLACE`, `REMOVE`, `APPLY-JPG`).
3. **FLAGS / PARAMS** : cochez les options souhaitées (`--double-ext`, `--dry-run` est actif par défaut par sécurité).
4. **EXECUTE** : lance le traitement avec aperçu en direct et affichage des tags détectés.
5. **Raccourcis & affichage** : `TERMINAL` affiche les logs détaillés en bas ; `F11` bascule le plein écran (`Échap` pour en sortir).
