# GAN vs. Diffusion - Gesichtergenerierung Vergleich

Hausarbeit: Quantitativer und qualitativer Vergleich von GANs und Diffusionsmodellen für Gesichtergenerierung.

## Projektstruktur

```
.
├── configs/                          # Konfigurationsdateien
│   ├── gan_stylegan3_ffhq_256.yaml              # GAN Produktion
│   ├── gan_stylegan3_ffhq_256_test.yaml         # GAN Test (10 Samples)
│   ├── diffusion_guided_ffhq_256.yaml           # Diffusion Produktion
│   └── diffusion_guided_ffhq_256_test.yaml      # Diffusion Test (10 Samples)
├── data/                             # Reale Bilder für FID/KID Vergleich
│   └── real_256/
├── models/                           # Vortrainierte Modelle
│   ├── stylegan3-t-ffhqu-256x256.pkl
│   └── 256x256_diffusion.pt
├── results/                          # Generierte Bilder und Metriken
│   ├── gan_stylegan3_ffhq_256_test/
│   │   ├── samples/                  # Generierte Bilder
│   │   ├── meta.json                 # Generierungsstatistiken
│   │   └── metrics.json              # Evaluierungsmetriken
│   └── diffusion_guided_ffhq_256_test/
├── src/                              # Quellcode
│   ├── generate_gan.py               # GAN Bildgenerierung
│   ├── generate_diffusion.py         # Diffusion Bildgenerierung
│   ├── eval_fid_kid.py               # Metriken-Berechnung
│   ├── config.py                     # Config-Loader
│   └── utils_io.py                   # I/O Hilfsfunktionen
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

Die Modelle sollten bereits im `models/` Ordner liegen:
- `stylegan3-t-ffhqu-256x256.pkl` - StyleGAN3 FFHQ Uncurated
- `256x256_diffusion.pt` - Guided Diffusion FFHQ

Falls nicht vorhanden:
- StyleGAN3: https://catalog.ngc.nvidia.com/orgs/nvidia/models/stylegan3
- Guided Diffusion: https://github.com/openai/guided-diffusion

## Verwendung

### Bilder generieren

**GAN (StyleGAN3) - Test mit 10 Bildern:**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256_test.yaml
```

**GAN (StyleGAN3) - Produktion mit 5000 Bildern:**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256.yaml
```

**Diffusion (Guided Diffusion) - Test mit 10 Bildern:**
```bash
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256_test.yaml
```

**Diffusion (Guided Diffusion) - Produktion mit 5000 Bildern:**
```bash
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256.yaml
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

## Workflow für Experimente

**1. Test-Generierung (10 Samples):**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256_test.yaml
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256_test.yaml
```

**2. Qualitative Prüfung:**
Bilder in `results/*/samples/` ansehen

**3. Produktions-Generierung (5000 Samples):**
```bash
python src/generate_gan.py --config configs/gan_stylegan3_ffhq_256.yaml
python src/generate_diffusion.py --config configs/diffusion_guided_ffhq_256.yaml
```

**4. Metriken berechnen für GAN:**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/gan_stylegan3_ffhq_256/samples --metrics fid,kid,prdc,lpips
```

**5. Metriken berechnen für Diffusion:**
```bash
python src/eval_fid_kid.py --real data/real_256 --fake results/diffusion_guided_ffhq_256/samples --metrics fid,kid,prdc,lpips
```

**6. Ergebnisse vergleichen:**
`metrics.json` Dateien in beiden Result-Ordnern analysieren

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
- Für schnellere Tests: `num_samples` in Config reduzieren

## Systemanforderungen

- Python 3.11
- PyTorch 2.5+
- 16GB+ RAM (für große Batch-Sizes)
- GPU optional (deutlich schneller)

## Lizenz

Dieses Projekt nutzt:
- StyleGAN3 (NVIDIA License)
- Guided Diffusion (MIT License)
