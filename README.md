# GAN vs. Diffusion - Gesichtergenerierung Vergleich

Hausarbeit: Quantitativer und qualitativer Vergleich von GANs und Diffusionsmodellen für Gesichtergenerierung.

## 🎉 Neue Features (v2.0)

- ✅ **Auto-Resume**: Diffusion-Generierung setzt automatisch fort bei Unterbrechung
- ✅ **Progress-Tracking**: Detaillierte Fortschrittsanzeige mit Zeitschätzung
- ✅ **FFHQ-Download**: Automatisierter Download von Referenzbildern
- ✅ **Colab-Utilities**: Vereinfachte Backup/Restore-Funktionen
- ✅ **Progress-Monitoring**: Tools zur Überwachung langer Generierungen

## Projektstruktur

```
.
├── configs/                          # Konfigurationsdateien
│   ├── gan_stylegan3_ffhq_256.yaml              # GAN Produktion (500 Samples)
│   ├── gan_stylegan3_ffhq_256_test.yaml         # GAN Test (10 Samples)
│   ├── diffusion_guided_ffhq_256.yaml           # Diffusion Produktion (500 Samples)
│   └── diffusion_guided_ffhq_256_test.yaml      # Diffusion Test (10 Samples)
├── data/                             # Reale Bilder für FID/KID Vergleich
│   └── real_256/
├── models/                           # Vortrainierte Modelle
│   ├── stylegan3-t-ffhqu-256x256.pkl
│   └── 256x256_diffusion_uncond.pt   # ⚠️ UNCOND version für FFHQ!
├── results/                          # Generierte Bilder und Metriken
│   ├── gan_stylegan3_ffhq_256/
│   │   ├── samples/                  # Generierte Bilder
│   │   ├── meta.json                 # Generierungsstatistiken
│   │   └── metrics.json              # Evaluierungsmetriken (nach eval)
│   └── diffusion_guided_ffhq_256/
│       ├── samples/
│       ├── progress.json             # ⭐ NEU: Zwischenfortschritt
│       ├── meta.json
│       └── metrics.json
├── src/                              # Quellcode
│   ├── generate_gan.py               # GAN Bildgenerierung
│   ├── generate_diffusion.py         # ⭐ Diffusion mit Auto-Resume
│   ├── eval_fid_kid.py               # Metriken-Berechnung
│   ├── download_ffhq.py              # ⭐ NEU: FFHQ Dataset Download
│   ├── check_progress.py             # ⭐ NEU: Progress Monitoring
│   ├── colab_utils.py                # ⭐ NEU: Colab Helper Functions
│   ├── config.py                     # Config-Loader
│   └── utils_io.py                   # I/O Hilfsfunktionen
├── colab_deployment.ipynb            # ⭐ Optimiertes Colab Notebook
├── guided-diffusion/                 # Guided Diffusion Submodul
└── stylegan3/                        # StyleGAN3 Submodul
```

## Setup

### 1. Abhängigkeiten installieren

```bash
pip install -r requirements.txt
pip install -e guided-diffusion
```

### 2. Modelle herunterladen

⚠️ **WICHTIG**: Verwende das **unconditional** Diffusion-Modell für FFHQ!

Die Modelle sollten bereits im `models/` Ordner liegen:
- `stylegan3-t-ffhqu-256x256.pkl` - StyleGAN3 FFHQ Uncurated
- `256x256_diffusion_uncond.pt` - Guided Diffusion FFHQ (unconditional)

Falls nicht vorhanden:
- StyleGAN3: https://catalog.ngc.nvidia.com/orgs/nvidia/models/stylegan3
- Guided Diffusion (unconditional):
  ```bash
  wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt -P models/
  ```

**⚠️ Häufiger Fehler**: Das conditional Modell (`256x256_diffusion.pt`) funktioniert NICHT mit FFHQ-Configs!

## Verwendung

### 🚀 Google Colab (Empfohlen)

Das optimierte Notebook `colab_deployment.ipynb` bietet:
- Automatisches Setup und Model-Download
- Auto-Resume für lange Diffusion-Generierungen
- Integriertes Backup/Restore zu Google Drive
- Progress-Monitoring mit Zeitschätzung

**Quick Start:**
1. Öffne `colab_deployment.ipynb` in Google Colab
2. Folge der aktualisierten Schnellstart-Anleitung
3. Nutze die neuen Utility-Funktionen: `status()`, `progress()`, `backup()`, `restore()`

### 💻 Lokale Verwendung

#### FFHQ Dataset herunterladen

**Automatischer Download (empfohlen):**
```bash
# Option 1: Sample Images (~1000 Bilder, ~250MB)
python src/download_ffhq.py --method samples --count 1000

# Option 2: Anleitung für manuellen Upload anzeigen
python src/download_ffhq.py --method instructions

# Verify dataset
python src/download_ffhq.py --verify
```

#### Bilder generieren

**GAN (StyleGAN3) - Test mit 10 Bildern:**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256_test.yaml
```

**GAN (StyleGAN3) - Produktion mit 500 Bildern:**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256.yaml
```

**Diffusion (Guided Diffusion) - Test mit 10 Bildern:**
```bash
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256_test.yaml
```

**Diffusion (Guided Diffusion) - Produktion mit 500 Bildern (mit Auto-Resume):**
```bash
# Einfach mehrfach ausführen bei Unterbrechung - setzt automatisch fort!
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256.yaml
```

#### ⭐ Progress Monitoring (NEU)

**Fortschritt überwachen während Generierung:**
```bash
# Quick summary
python src/check_progress.py --summary

# Detailed progress with time estimates
python src/check_progress.py

# Check specific progress file
python src/check_progress.py --file results/diffusion_guided_ffhq_256/progress.json
```

**Fortschritt überwachen:**

Die Skripte zeigen jetzt detailliertes Logging in der Konsole:

```
============================================================
Starting GAN image generation
============================================================
Total samples to generate: 10
Batch size: 4
Truncation PSI: 1.0
Output directory: results/gan_stylegan3_ffhq_256_test/samples
============================================================

[4/10] Generated batch of 4 images in 15.23s (0.26 img/s)
[8/10] Generated batch of 4 images in 14.98s (0.27 img/s)
[10/10] Generated batch of 2 images in 7.45s (0.27 img/s)

============================================================
Generation complete!
============================================================
Total images: 10
Total time: 37.66s
Average: 3.77s per image (0.27 img/s)
Images saved to: results/gan_stylegan3_ffhq_256_test/samples
============================================================
```

**Generierte Dateien:**
- Bilder: `results/[experiment_name]/samples/*.png`
- Meta-Informationen: `results/[experiment_name]/meta.json`

### Metriken berechnen

**FID und KID (Bildqualität):**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/gan_stylegan3_ffhq_256_test/samples --metrics fid,kid --image_size 256 --batch_size 32
```

**PRDC (Precision, Recall, Density, Coverage):**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/gan_stylegan3_ffhq_256_test/samples --metrics prdc --prdc_k 5 --prdc_max_samples 5000
```

**LPIPS Diversity (Diversität):**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/gan_stylegan3_ffhq_256_test/samples --metrics lpips --lpips_pairs 1000
```

**Alle Metriken auf einmal:**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/gan_stylegan3_ffhq_256_test/samples --metrics fid,kid,prdc,lpips --image_size 256
```

**Beispiel-Output der Evaluation:**

```
============================================================
Image Quality Evaluation
============================================================
Device: cpu
Real images: data/real_256
Fake images: results/gan_stylegan3_ffhq_256_test/samples
Metrics: fid,kid,prdc,lpips
============================================================

============================================================
Computing FID & KID
============================================================
Loading datasets...
Real images: 100
Fake images: 10
Initializing metrics on cpu...
Processing real images...
  Processed 32/100 real images
  Processed 64/100 real images
  Processed 96/100 real images
Processing fake images...
Computing final scores...

Results:
  FID: 123.4567
  KID: 0.012345 ± 0.001234
============================================================

============================================================
All metrics computed successfully!
============================================================
Results saved to: results/gan_stylegan3_ffhq_256_test/metrics.json
============================================================
```

Ergebnisse werden in `results/[experiment_name]/metrics.json` gespeichert.

## Metriken Erklärung

### Quantitative Metriken

- **FID (Fréchet Inception Distance)**: Misst die Ähnlichkeit zwischen realen und generierten Bildern. **Niedriger = besser** (0 = perfekt)
- **KID (Kernel Inception Distance)**: Alternative zu FID, robuster bei kleinen Datensätzen. **Niedriger = besser**
- **Precision**: Wie viele generierte Bilder sind realistisch? **Höher = besser** (0-1)
- **Recall**: Wie viel von der realen Datenverteilung wird abgedeckt? **Höher = besser** (0-1)
- **Density**: Durchschnittliche Anzahl generierter Bilder pro realer Nachbarschaft
- **Coverage**: Anteil realer Bilder mit generierten Nachbarn
- **LPIPS Diversity**: Durchschnittliche Distanz zwischen generierten Bildpaaren. **Höher = diverser**

### Qualitative Analyse

Visuelle Inspektion der generierten Bilder in `results/[experiment]/samples/`:
- Gesichtsqualität und Details
- Artefakte und Fehler
- Diversität der Gesichter
- Natürlichkeit

## Konfiguration anpassen

YAML-Dateien in `configs/` bearbeiten:

```yaml
experiment_name: mein_experiment
output_dir: results/mein_experiment
seed: 42
num_samples: 5000        # Anzahl zu generierender Bilder
batch_size: 4            # Batch-Größe (Speicher beachten!)
image_size: 256
truncation_psi: 1.0      # Nur GAN: Qualität vs. Diversität (0.5-1.0)
```

## 📋 Workflow für Experimente

### Lokaler Workflow

**1. FFHQ Dataset vorbereiten:**
```bash
python src/download_ffhq.py --method samples --count 1000
python src/download_ffhq.py --verify
```

**2. Test-Generierung (10 Samples):**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256_test.yaml
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256_test.yaml
```

**3. Qualitative Prüfung:**
Bilder in `results/*/samples/` ansehen

**4. Produktions-Generierung (500 Samples):**
```bash
# GAN (~15 Min auf GPU)
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256.yaml

# Diffusion (~17h auf GPU, mit Auto-Resume)
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256.yaml

# In anderem Terminal: Progress überwachen
python src/check_progress.py
```

**5. Metriken berechnen für GAN:**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/gan_stylegan3_ffhq_256/samples --metrics fid,kid,prdc,lpips
```

**6. Metriken berechnen für Diffusion:**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/diffusion_guided_ffhq_256/samples --metrics fid,kid,prdc,lpips
```

**7. Ergebnisse vergleichen:**
`metrics.json` Dateien in beiden Result-Ordnern analysieren

### Google Colab Workflow (Empfohlen für lange Läufe)

1. Öffne `colab_deployment.ipynb`
2. Führe Setup-Zellen aus (Zellen 1-3)
3. Mount Google Drive & lade Utilities
4. Test-Generierung durchführen
5. `backup()` nach GAN-Produktion
6. Diffusion in mehreren Sessions:
   - Session 1: Generierung starten → `backup()` vor Timeout
   - Session 2: `restore()` → Generierung läuft automatisch weiter → `backup()`
   - Session 3: `restore()` → Fertig stellen
7. Evaluation durchführen
8. Final `backup()` erstellen

**Vorteile Colab:**
- ✅ Kostenlose GPU (T4/V100)
- ✅ Auto-Resume bei Timeout
- ✅ Backup zu Google Drive
- ✅ Keine lokale Hardware nötig

## Troubleshooting

### CUDA/GPU Probleme
Das Projekt läuft auf CPU (langsamer, aber funktional). Für GPU-Nutzung `use_fp16: true` in Diffusion-Configs aktivieren.

### StyleGAN3 Custom CUDA Ops
Werden automatisch deaktiviert durch `os.environ['TORCH_EXTENSIONS_DIR']` in `generate_gan.py`. CPU-Modus wird erzwungen.

### Speicherprobleme
- Batch-Size reduzieren in Config-Dateien
- Für PRDC: `--prdc_max_samples` begrenzen
- Für LPIPS: `--lpips_pairs` reduzieren

### Lange Generierungszeiten
- Auf CPU ist die Generierung sehr langsam (mehrere Sekunden pro Bild)
- Diffusion ist deutlich langsamer als GAN (Hunderte von Denoising-Schritten)
- ✅ **NEU**: Auto-Resume erlaubt Unterbrechung und Fortsetzung
- Für schnellere Tests: `num_samples` in Config reduzieren

### Diffusion-Generierung unterbrochen

**Keine Sorge! Auto-Resume aktiviert:**

```bash
# Einfach nochmal ausführen - setzt automatisch fort
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256.yaml

# Progress checken
python src/check_progress.py
```

Das Script:
- ✅ Erkennt bereits generierte Bilder
- ✅ Startet bei nächstem Batch
- ✅ Speichert Progress nach jedem Batch
- ✅ Keine manuelle Intervention nötig

### Diffusion-Modell: Fehlerhafte Bilder / Hohe FID

**Problem**: Wenn Diffusion-Bilder schlecht aussehen (FID > 200, Precision = 0):

**Ursache**: Falsches Modell verwendet (conditional statt unconditional)

**Lösung**:
```bash
# 1. Richtiges Modell herunterladen
wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt -P models/

# 2. Alte falsche Bilder löschen
rm -rf results/diffusion_guided_ffhq_256/samples/*

# 3. Neu generieren mit korrekter Config
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256.yaml
```

**Config-Einstellungen prüfen**:
```yaml
gd_checkpoint: "models/256x256_diffusion_uncond.pt"  # ✅ UNCOND
gd_config:
  class_cond: false  # ✅ Muss false sein für FFHQ
```

### Colab Session Timeout

**Im Notebook:**
```python
# Vor Timeout
backup()

# Nach Reconnect
restore()
# Dann Generierung neu starten - läuft automatisch weiter!
```

### FFHQ Download funktioniert nicht

**Alternative Optionen:**
```bash
# Option 1: Manuelle Anleitung anzeigen
python src/download_ffhq.py --method instructions

# Option 2: Eigene Gesichtsbilder verwenden (min. 100 empfohlen)
# Einfach in data/real_256/ ablegen
```

## Systemanforderungen

- Python 3.11
- PyTorch 2.5+
- 16GB+ RAM (für große Batch-Sizes)
- GPU optional (deutlich schneller)

## Lizenz

Dieses Projekt nutzt:
- StyleGAN3 (NVIDIA License)
- Guided Diffusion (MIT License)
