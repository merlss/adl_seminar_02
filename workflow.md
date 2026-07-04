# Projekt 6B – Pipeline Übersicht
## Empirical Vulnerability Assessment (CIFAR-10)

---

## Gesamtpipeline

```
CIFAR-10 Bild
     │
     ▼
[SCHRITT 1] Synthetische "Gehirnantworten" generieren
     │         (ResNet + lineare Projektion → "Voxels")
     ▼
[SCHRITT 2] Encoder trainieren
     │         (Bild → Voxels lernen)
     ▼
[SCHRITT 3] Decoder trainieren (der "Angriff")
     │         (Voxels → Bildrepräsentation rekonstruieren)
     ▼
[SCHRITT 4] Schutzmaßnahme testen
              (Gauss-Rauschen auf Encoder-Output)
              → Trade-off Kurve: Encoder-Qualität vs. Decoder-Genauigkeit
```

---

## Schritt 1: Synthetische Gehirnantworten generieren

Dies ist **nicht** der Encoder des Projekts — es ist nur das Werkzeug,
um realistische synthetische Daten zu erstellen, die echte fMRI-Daten simulieren.

---

### Option 1: ResNet-Aktivierungen direkt als "Voxels"

**Wie es funktioniert:**
- CIFAR-Bild → vortrainiertes ResNet-18 → 512-dimensionaler Aktivierungsvektor
- Dieser Vektor *ist* die synthetische Gehirnantwort
- Jede der 512 Dimensionen entspricht einem "Voxel"

**Vorteile:**
- Sehr einfach, kein Training nötig
- Schnell (alle 60.000 Bilder in ~10 Min auf CPU)
- Gut reproduzierbar

**Nachteile:**
- Die "Voxels" sind einfach CNN-Features — nicht wirklich gehirnartig
- Kein explizites Rauschen oder Dimensionsreduktion

**Geeignet wenn:** Man schnell starten will und die Privatsphäre-Analyse im Vordergrund steht.

---

### Option 2: Lineare Projektion (CNN → simulierte Voxels) ✅ *Empfohlen*

**Wie es funktioniert:**
- CIFAR-Bild → ResNet-18 → 512-dim Vektor
- 512-dim Vektor × zufällige Matrix W → ~100 "Voxels"
- Optional: Gauss-Rauschen hinzufügen, um Messfehler zu simulieren

```
Bild → ResNet → [512-dim] → W (512×100) → [100 Voxels] + ε (Rauschen)
```

**Vorteile:**
- Näher an echtem Brain Encoding (Ridge Regression auf fMRI macht genau das)
- Explizite Kontrolle über Dimensionalität und Rauschstärke
- Macht die Rausch-Schutzmaßnahme (Schritt 4) sauberer begründbar
- Wissenschaftlich besser argumentierbar im Paper

**Nachteile:**
- Eine Zeile mehr Code (eine Matrixmultiplikation)

**Geeignet wenn:** Man ein sauberes, gut begründetes Experiment will — was hier der Fall ist.

---

## Warum Option 2 besser für Projekt 6B ist

Der Kern des Projekts ist diese Frage:

> *Wenn ein Encoder Bild → Voxels lernt, wie viel Information über das Bild
> steckt noch in den Voxels — und kann ein Decoder das ausnutzen?*

Mit Option 2 hat man:
- Eine **kontrollierbare** Informationskette (man weiß genau, wie die Voxels entstanden)
- Eine **natürliche Stelle** für Rausch-Injektion (auf den Voxel-Output)
- Ein **realistischeres** Modell des Brain-Encoding-Prozesses

---

## Nächste Schritte

1. **Schritt 1 implementieren:** ResNet-Features extrahieren + lineare Projektion
2. **Daten speichern:** `features_train.npy`, `voxels_train.npy` etc.
3. **Encoder trainieren:** Ridge Regression oder kleines MLP (Bild → Voxels)
4. **Decoder trainieren:** MLP oder Ridge (Voxels → Bildrepräsentation)
5. **Rauschen injizieren:** σ variieren, Trade-off plotten