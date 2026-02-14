# GAN vs. Diffusion - Gesichtergenerierung Vergleich

Hausarbeit: Quantitativer und qualitativer Vergleich von StyleGAN3 (GAN) und Stable Diffusion 1.5 (Latent Diffusion) für Gesichtergenerierung bei 256×256 Auflösung.

## 🎯 Forschungsfrage

Vergleich von generativen Modellen für diverse Gesichtsgenerierung bei 256×256 Auflösung:
- **StyleGAN3-R** (GAN-basiert, FFHQ-Uncurated trainiert, unconditional)
- **Stable Diffusion 1.5** (Diffusion-basiert, LAION trainiert, text-conditional)

**Hinweis**: Ursprünglich geplant war ein unconditional-vs-unconditional Vergleich. Aufgrund technischer Probleme mit CompVis LDM (unfixable Farbstiche, Seed-Reproduzierbarkeit) wurde auf Stable Diffusion 1.5 gewechselt. Dies ist nicht perfekt fair (SD ist text-conditional), aber die beste verfügbare Alternative für einen funktionierenden Vergleich.

---

## 📋 Methodische Entscheidungen & Begründungen

### 1. **Modellwahl**

#### StyleGAN3-R (FFHQ-Uncurated 256×256)
- **Warum Uncurated?**
  - **Einziges verfügbares** vortrainiertes StyleGAN3-Modell bei 256×256 Auflösung
  - Alternative wäre FFHQ-Regular bei 1024×1024 mit Downsampling → unfairer Vergleich
- **Ist Uncurated ein Problem?**
  - **Nein!** Uncurated = höhere Diversität (Alter, Ethnien, Beleuchtung, Posen)
  - Das ist **gut** für generative Modelle (testet Robustheit)
  - Leicht niedrigere Durchschnittsqualität, aber realistischere Verteilung
- **Model**: `stylegan3-r-ffhqu-256x256.pkl` (NVIDIA, FFHQ-Uncurated 70k Bilder)

#### Stable Diffusion 1.5 (mit konsistentem Face-Prompt)
- **Warum Stable Diffusion statt CompVis LDM?**
  - **Problem mit CompVis LDM**: Unfixable grüner Farbstich in allen generierten Gesichtern
  - **Problem mit Seed-Reproduzierbarkeit**: Verschiedene Seeds produzierten identische Bilder
  - **Versuchte Lösungen**: Mehrere Color-Correction-Ansätze (Gray World, Channel Balancing) → alle fehlgeschlagen
  - **Entscheidung**: Wechsel zu Stable Diffusion 1.5 (keine Farbprobleme, korrekte Seed-Handhabung)
- **Ist text-conditional ein Problem?**
  - **Ja, aber mitigiert**: SD ist text-conditional, StyleGAN3 ist unconditional (nicht perfekt fair)
  - **Lösung**: Verwendung eines **konsistenten, einfachen Prompts** für alle Generierungen: `"a photo of a person's face"`
  - Kein Prompt-Engineering, keine Qualitäts-Modifikatoren → minimiert Vorteil
- **Warum nicht Guided Diffusion?**
  - 10-20× langsamer (~17h für 1000 Bilder vs. ~1.5h für SD)
  - Guided Diffusion wurde durch modernere Modelle ersetzt
- **Model**: `runwayml/stable-diffusion-v1-5` (LAION trainiert, 50 inference steps)

### 2. **Sample-Größe: 1000 statt empfohlener 10.000**

**Literatur-Empfehlung**: Heusel et al. (2017) empfehlen min. 10.000 Samples für robuste FID-Schätzungen.

**Unsere Wahl: 1000 Samples**
- **Grund**: Google Colab Free Tier Limitationen (~12h GPU-Zeit/Tag)
- **Zeit für 10k**: GAN ~3h, LDM ~20h → nicht machbar in einer Session
- **Zeit für 1k**: GAN ~20 Min, LDM ~2h → machbar mit Auto-Resume
- **Kompromiss**: Vertretbar für Vorlesungsprojekt, aber höhere Varianz als bei 10k

**Mitigation**:
- Real Images verdoppelt (2000 statt 1000) für stabilere FID-Berechnung
- Dokumentation der Limitation in Ergebnissen

### 3. **Metriken: FID, KID, LPIPS (ohne PRDC)**

**Verwendet**:
- **FID** (Fréchet Inception Distance): Standard-Metrik für Bildqualität [↓ besser]
- **KID** (Kernel Inception Distance): Robuster als FID bei kleinen Samples [↓ besser]
- **LPIPS Diversity**: Misst Diversität der generierten Gesichter [↑ besser]

**Entfernt: PRDC** (Precision, Recall, Density, Coverage)
- **Grund**: Hohe Varianz bei <5000 Samples (Kynkäänniemi et al., 2019)
- Bei 1000 Samples nicht reliable → würde falsche Schlüsse ermöglichen
- Alternative: FID + KID zusammen geben ähnliche Insights

### 4. **Diffusion Steps: 50 für Stable Diffusion**

**SD Configuration**: 50 Inference Steps
- **Grund**: Stable Diffusion ist effizienter als ältere Diffusion-Modelle
- 50 Steps sind Standard für SD 1.5 und liefern volle Qualität
- **Zeit**: 50 Steps → ~1.5h für 1000 Bilder (schneller als CompVis LDM mit 100 Steps)

### 5. **Real Images: 2000 FFHQ Bilder**

- **Ratio**: 2:1 Real-zu-Fake (empfohlen: min. 1:1, besser 2:1)
- **Quelle**: FFHQ Dataset via Kaggle
- **Grund für 2000**: Stabilisiert FID-Berechnung bei kleinerer Fake-Sample-Größe

---

## ⚠️ Limitationen

### Statistische Limitationen
1. **Sample-Größe**: 1000 statt empfohlener 10.000
   - **Konsequenz**: Höhere Varianz in FID/KID-Scores (~±5-10 Punkte)
   - **Mitigation**: Dokumentiert in Ergebnissen, Real Images verdoppelt

2. **Einzelner Seed**: Nur ein Run pro Modell (seed=42)
   - **Ideal**: 3-5 Runs mit verschiedenen Seeds → Mittelwert ± Standardabweichung
   - **Grund**: Zeit-Limitationen in Colab
   - **Konsequenz**: Keine Aussage über Reproduzierbarkeit/Varianz

### Methodische Limitationen
3. **Verschiedene Modell-Typen & Trainingsdatensätze**
   - StyleGAN3: **Unconditional**, FFHQ-Uncurated (70k Bilder, Flickr, höhere Diversität)
   - Stable Diffusion 1.5: **Text-conditional**, LAION (600M Bild-Text-Paare, sehr divers)
   - **Problem 1**: SD ist text-conditional → potenzieller Vorteil durch Prompt
     - **Mitigation**: Konsistenter, einfacher Prompt ohne Qualitäts-Modifikatoren
   - **Problem 2**: Unterschiedliche Trainingsdaten-Größe und -Qualität
     - **Mitigation**: Wird in Ergebnissen berücksichtigt (FID-Scores im Kontext interpretieren)
   - **Grund für SD**: CompVis LDM hatte unfixable technische Probleme (siehe Modellwahl)

4. **Kein perfekter unconditional-vs-unconditional Vergleich**
   - **Ursprünglicher Plan**: StyleGAN3-Uncurated vs CompVis LDM (beide unconditional)
   - **Tatsächlicher Vergleich**: StyleGAN3-Uncurated vs Stable Diffusion 1.5 (text-conditional)
   - **Grund**: Technische Zwänge, nicht methodische Präferenz
   - **Dokumentation**: Limitation wird in Hausarbeit ausführlich diskutiert

### Fehlende Analysen
5. **Keine Human Evaluation**
   - **Ideal**: 50-100 Bildpaare von 5-10 Personen bewerten lassen
   - **Grund**: Scope eines Vorlesungsprojekts überschreitend
   - **Alternative**: Qualitative Inspektion durch Autor

6. **Keine Ablationsstudie**
   - Keine systematische Variation von Hyperparametern
   - Z.B. truncation_psi für GAN, verschiedene Steps für LDM
   - **Grund**: Zeit- und Ressourcenbeschränkungen

---

## 🚀 Quick Start (Google Colab)

1. Öffne `colab_deployment.ipynb` in Google Colab
2. Führe Setup-Zellen aus (1-3)
3. GPU-Check (Runtime → Change runtime type → GPU T4)
4. Mount Google Drive für Backup
5. Test-Generierung (10 Bilder) zum Verifizieren
6. Produktion-Generierung (1000 Bilder)
7. Evaluation (FID/KID/LPIPS)

**Geschätzte Zeit**: ~3-4h Colab-Zeit total

---

## 📊 Evaluationsmetriken

### FID (Fréchet Inception Distance)
- Misst Ähnlichkeit zwischen realen und generierten Bildern
- **Niedriger = besser** (0 = perfekte Übereinstimmung)
- **Interpretation**: <50 = sehr gut, 50-100 = gut, >100 = schlecht

### KID (Kernel Inception Distance)
- Alternative zu FID, robuster bei kleinen Datensätzen
- **Niedriger = besser**
- **Vorteil**: Unbiased bei <10k Samples (im Gegensatz zu FID)

### LPIPS Diversity
- Durchschnittliche perzeptuelle Distanz zwischen generierten Bildpaaren
- **Höher = diverser** (mehr Variation in Gesichtern)
- **Check für Mode Collapse**: Wert nahe 0 → Modell generiert immer ähnliche Gesichter

---

## 🔧 Projektstruktur

```
.
├── configs/                          # YAML Konfigurationsdateien
│   ├── gan_stylegan3_ffhq_256.yaml          # GAN Produktion (1000 Samples)
│   ├── gan_stylegan3_ffhq_256_test.yaml     # GAN Test (10 Samples)
│   ├── ldm_ffhq_256.yaml                    # LDM Produktion (1000 Samples)
│   └── ldm_ffhq_256_test.yaml               # LDM Test (10 Samples)
├── data/                             # Real Images für Evaluation
│   └── real_256/                            # 2000 FFHQ Bilder
├── models/                           # Vortrainierte Modelle
│   ├── stylegan3-r-ffhqu-256x256.pkl       # StyleGAN3 FFHQ-Uncurated
│   └── (Stable Diffusion 1.5 lädt automatisch via HuggingFace)
├── results/                          # Generierte Bilder und Metriken
│   ├── gan_stylegan3_ffhq_256/
│   │   ├── samples/                         # 1000 generierte Bilder
│   │   ├── meta.json                        # Generierungs-Statistiken
│   │   └── metrics.json                     # FID/KID/LPIPS Scores
│   └── ldm_ffhq_256/
│       ├── samples/
│       ├── progress.json                    # Auto-Resume Progress
│       ├── meta.json
│       └── metrics.json
├── src/                              # Quellcode
│   ├── generate_gan.py                      # StyleGAN3 Generierung
│   ├── generate_ldm.py                      # Stable Diffusion Generierung
│   ├── eval_fid_kid.py                      # Metriken-Berechnung
│   ├── config.py                            # Config-Loader
│   └── utils_io.py                          # I/O Hilfsfunktionen
├── colab_deployment.ipynb            # Optimiertes Colab Notebook
├── guided-diffusion/                 # Guided Diffusion Submodul (nicht verwendet)
├── stylegan3/                        # StyleGAN3 Submodul
└── README.md                         # Diese Datei
```

---

## 📝 Zitierung

Wenn Sie dieses Projekt verwenden, bitte zitieren Sie:

```bibtex
@misc{gan_vs_diffusion_2025,
  title={Quantitative Comparison of StyleGAN3 and Stable Diffusion for Face Generation},
  author={[Ihr Name]},
  year={2025},
  note={Course Project, [Universität], Master Informatik}
}
```

---

## 📚 Referenzen

**Modelle**:
- **StyleGAN3**: Karras et al. (2021) - "Alias-Free Generative Adversarial Networks"
- **Stable Diffusion**: Rombach et al. (2022) - "High-Resolution Image Synthesis with Latent Diffusion Models"

**Metriken**:
- **FID**: Heusel et al. (2017) - "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium"
- **KID**: Bińkowski et al. (2018) - "Demystifying MMD GANs"
- **LPIPS**: Zhang et al. (2018) - "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric"

**Datasets**:
- **FFHQ**: Karras et al. (2019) - "A Style-Based Generator Architecture for Generative Adversarial Networks"
- **CelebA-HQ**: Karras et al. (2018) - "Progressive Growing of GANs for Improved Quality, Stability, and Variation"

---

## 📄 Lizenz

Dieses Projekt nutzt:
- **StyleGAN3**: NVIDIA Source Code License
- **Stable Diffusion / Diffusers**: CreativeML Open RAIL-M License
- **Guided Diffusion** (nicht verwendet): MIT License
