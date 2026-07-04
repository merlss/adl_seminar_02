# Projekt 6B — Empirical Vulnerability Assessment (Version A)
## Das "echte Brain-Encoding-Szenario"

Dieses Dokument beschreibt Aufbau, Architektur und Versuchslogik der Pipeline.
Der lauffähige Code liegt in den begleitenden `.py`-Dateien. Einstiegspunkt ist
`train.py`.

---

## 1. Die Grundidee in einem Satz

Wir messen, ob das Hinzufügen von kalibriertem Gauß-Rauschen auf die "Gehirndaten"
**echten Privatsphäre-Schutz** bietet (der Angriff bricht schneller ein, als die
legitime Nutzung leidet) oder nur **Qualitätsverlust** (beides degradiert gleich).

Das ist eine Tradeoff-Studie, **keine** State-of-the-Art-Rekonstruktion. Alle
Architekturentscheidungen sind darauf ausgerichtet, dass die zentrale σ-Kurve
**sauber interpretierbar** bleibt und das Rechenbudget klein ist.

---

## 2. Die vier Rollen — strikt getrennt

Der häufigste Denkfehler ist, ResNet und den Encoder zu vermischen. Sie sind
**verschiedene Dinge mit verschiedenen Aufgaben**:

| Komponente            | Aufgabe                                    | Gehört zum untersuchten System? |
|-----------------------|--------------------------------------------|---------------------------------|
| **ResNet-18 (frozen)**| erzeugt einmalig die synthetischen Voxels  | **Nein** — nur Datengenerator   |
| **Encoder** (separat) | lernt Bild → Voxels *neu*                  | **Ja** — das Brain-Encoding-Modell |
| **Angriff-Decoder**   | lernt Voxels → Bild (der "Angriff")        | **Ja** — der Inversion-Risk     |
| **Probe-Klassifikator**| misst, ob im rekonstruierten Bild noch die Klasse steckt | **Nein** — nur Mess-Instrument |

**Warum ResNet *und* ein separater Encoder (Version A)?**
ResNet ist der Stand-in für "die Natur, die ein Gehirn so reagieren lässt". Es
erzeugt die wahren Voxels und wird dann **eingefroren und beiseitegelegt**. Der
Encoder bekommt ResNet *nie zu sehen* — er bekommt nur Bild→Voxel-Paare und muss
die Abbildung **eigenständig neu lernen**, genau wie ein Neurowissenschaftler ein
Encoding-Modell auf Stimuli und gemessenem fMRI trainiert. Diese Trennung
verhindert einen Zirkelschluss: Wir testen nicht die Verwundbarkeit genau der
Features, aus denen wir die Voxels gebaut haben.

**Warum keine Skip-Connections im Decoder?**
Skip-Verbindungen (wie bei U-Net) leiten Information *um* den Engpass herum. Sie
würden das injizierte σ teilweise umgehen — die Rekonstruktion bliebe gut, obwohl
die Voxels verrauscht sind. Der Befund "Decoder fällt schneller" wäre dann ein
Architektur-Artefakt, kein Privacy-Effekt. Deshalb: ein einziger Bottleneck,
keine Skips.

---

## 3. Die Pipeline (entspricht workflow.md, Version A)

```
CIFAR-10 Bild  X
     │
     ▼
[SCHRITT 1]  Synthetische Gehirndaten erzeugen          (data_generation.py)
     │       ResNet-18 (eingefroren) → 512-dim Features
     │       → feste Zufallsprojektion W (512×100)
     │       → standardisieren  →  saubere Ziel-Voxels  V_clean   (KEIN Rauschen)
     ▼
[SCHRITT 2]  Encoder trainieren  (Bild → Voxel)          (models.py / train.py)
     │       separates kleines CNN, lernt X → V̂  ≈ V_clean
     ▼
[SCHRITT 3]  Angriff-Decoder trainieren (Voxel → Bild)   (models.py / train.py)
     │       Baseline OHNE Rauschen:  V̂ → X̂
     ▼
[SCHRITT 4]  σ-Sweep: Schutzmaßnahme testen              (train.py)
             released = V̂ + N(0, σ²)     ← Rauschen NUR an der Übergabe-Schnittstelle
             pro σ:  • Utility  = R²(released, V_clean)        (legitime Nutzung)
                     • Leakage  = Klassen-Accuracy auf Decoder(released)  (Angriff)
             → zwei Kurven gegen σ plotten und Steigungen vergleichen
```

---

## 4. Wo genau das Rauschen sitzt — und wo nicht

- **NICHT** auf den sauberen Ziel-Voxels `V_clean` (das ist die Ground Truth /
  das Trainingsziel — bleibt über das ganze Experiment sauber).
- **NICHT** im Encoder-Training (sonst kann man Encoder-Treue und Decoder-Leakage
  nicht mehr getrennt messen).
- **SONDERN** auf dem **Encoder-Output zur Decoder-Schnittstelle**:
  `released = encoder(bild) + N(0, σ²)`.

Das ist die **Differential-Privacy-Logik**: kalibriertes Rauschen in dem Moment,
in dem die "Gehirndaten" das geschützte System verlassen. Genau hier dockt die
Ienca-et-al.-Zitation (Differential Privacy als für Gehirndaten geeignetes
Werkzeug) technisch an, und es ist eine konkrete Umsetzung von Goering Rec. 4
("nur das Minimum entlang des Daten-Bogens weitergeben").

Das Rauschen wird **relativ zur Signal-Standardabweichung** skaliert (die Voxels
sind standardisiert, std ≈ 1). Damit ist σ direkt interpretierbar: σ = 0.5 heißt
"halbe Signalstärke an Rauschen".

---

## 5. Die zwei Metriken (der eigentliche Befund)

Pro σ brauchst du **zwei getrennte Kurven**, sonst gibt es kein Ergebnis:

1. **Utility (legitime Nutzung)** — `R²(released, V_clean)`:
   Repräsentieren die freigegebenen (verrauschten) Voxels noch treu die *wahre*
   Gehirnaktivität? Das ist der legitime Zweck des Encodings.

2. **Leakage (Angriff)** — Top-1-Klassen-Accuracy eines unabhängigen
   Probe-Klassifikators auf der Rekonstruktion `Decoder(released)`:
   Steckt im rekonstruierten Bild noch die richtige Klasse? Das ist die
   **semantische** Leakage — aussagekräftiger als reines Pixel-MSE, weil ein
   verrauschtes Bild pixelnah "okay" aussehen kann, ohne Inhalt zu tragen.
   (Pixel-MSE wird als Sekundärmetrik mitgeschrieben.)

**Interpretation:**
- Leakage-Kurve fällt **steiler** als Utility-Kurve  →  **echter Schutz**.
- Beide fallen **parallel**  →  nur Qualitätsverlust, Schutz illusorisch.

`train.py` normiert beide Kurven am Ende auf ihren σ=0-Wert und gibt den
relativen Abfall aus, damit der Steigungsvergleich direkt ablesbar ist.

---

## 6. Architektur-Details

**Encoder** (Bild 3×32×32 → 100 Voxels): 3 Conv-Blöcke (32→64→128, je
Conv+BN+ReLU+MaxPool, 32→16→8→4), dann Flatten→Linear(128·4·4→256)→Linear(256→100).
Bewusst **klein** und **anders als ResNet**.

**Angriff-Decoder** (100 Voxels → Bild 3×32×32): Linear(100→128·4·4)→Reshape→
3× ConvTranspose (128→64→32→3, je Stride 2: 4→8→16→32), Sigmoid-Output in [0,1].
**Keine Skip-Connections.**

**Probe-Klassifikator** (Bild → 10 Klassen): kleines unabhängiges CNN, einmal auf
echtem CIFAR trainiert. Wird **nur zum Messen** der Leakage benutzt — nicht der
ResNet-Generator, um Zirkularität zu vermeiden.

---

## 7. Rechenbudget — bewusst klein gehalten

- Standard nutzt **Teilmengen** (`N_TRAIN=10000`, `N_TEST=2000`) statt aller 60k
  Bilder. Reicht für den Tradeoff völlig und hält ResNet-Feature-Extraktion kurz.
- ResNet läuft **eingefroren, einmal** (kein Training, nur Vorwärtsdurchlauf).
- Encoder, Probe: je einmal trainiert.
- Decoder: pro σ **neu** trainiert (`RETRAIN_DECODER_PER_SIGMA = True`).
  Das ist die ehrliche "stärkster Angreifer"-Annahme: Der Angreifer optimiert
  seinen Decoder gegen das jeweilige Rauschniveau. Wenn das Budget zu knapp wird,
  Flag auf `False` setzen → ein fester Baseline-Decoder wird gegen alle σ getestet
  (schwächerer Angreifer, schneller).
- Alle Modelle < 1 Mio. Parameter; auf Colab-GPU Minuten, auf CPU lauffähig (mit
  kleineren N).

---

## 8. Grenzen (gehört ins Abstract)

- **CIFAR-10 sind Stimuli, keine Gehirndaten.** Der Proxy für Gehirnaktivität sind
  die *synthetischen Voxels* (ResNet-Features → Projektion), nicht die Bilder.
  Korrekte Formulierung: "CIFAR-10 als Stimuli, die Encoder-/Projektions-
  Repräsentation als Proxy für neuronale Aktivität".
- Die Voxels teilen mit echtem fMRI nur abstrakte Eigenschaften (niedrigdimensional,
  verlustbehaftet), **nicht** dessen biophysikalische Rausch- und
  Korrelationsstruktur (hämodynamische Verzögerung, räumliche Glättung, niedriges SNR).
- Damit demonstriert das Setup **Mechanismus und Verhalten** des Inversion-Risk und
  des Noise-Safeguards — die *absoluten Zahlen* sind nicht auf echtes fMRI übertragbar.
  Das hält die Studie ehrlich gegenüber dem Gilbert-&-Russo-Punkt (Proxy ≠ Gehirn,
  Decoding ist kooperationsabhängig).

---

## 9. Ausführen

```bash
pip install torch torchvision numpy matplotlib
python train.py
```

Outputs landen in `outputs_6b/`: `results.csv`, `tradeoff_curve.png`,
`reconstructions_*.png` (Beispielrekonstruktionen für ausgewählte σ).

Parameter zentral in `config.py` anpassen (Teilmengengröße, Epochen, σ-Werte,
Decoder-Retrain-Flag).
