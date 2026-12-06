# CLAUDE.md – Master rad: KD + kompresija za vizuelnu klasifikaciju na ESP32-S3

## O projektu
Praktični deo master rada (ELFAK Niš). Tema: primena destilacije znanja (KD) i tehnika kompresije (pruning, weight clustering, PTQ/QAT INT8) na lakoj CNN (EdgeDCNet9) za klasifikaciju slika, sa izvršavanjem na mikrokontroleru.
- Hardver: Waveshare/Geekworm ESP32-S3 N16R8 (2× Xtensa LX7 @ 240 MHz, 512 KB SRAM, 8 MB PSRAM, 16 MB Flash).
- Inferencija na uređaju: TensorFlow Lite Micro (esp-tflite-micro) + ESP-NN optimizovani kerneli, ESP-IDF, C/C++.
- Trening: TensorFlow/Keras na Google Colab-u (T4 GPU, ograničene sesije). Odluka: ostajemo na Kerasu (ne PyTorch), a na uređaju na TFLM (običan TFLite/LiteRT traži OS i ne radi na ESP32-S3).
- Redosled provere modela: najpre .tflite (INT8) u Python TFLite interpreteru na računaru (tačnost), zatim isti fajl na ESP32-S3 (latencija, RAM). Pločicu još nemam (uzimam je od profesora).
- Tekst rada je na srpskom (ćirilica) i NIJE deo ovog repozitorijuma; kod, komentari i README na engleskom.
- Tačan naslov/zadatak teme (prvi predlog): "Application of Knowledge Distillation and Deep Model Compression Techniques for Visual Classification on Embedded Edge Systems". Zadatak traži i energetsku efikasnost. Teorijski deo korisnik radi sam; sa Claude-om se radi samo praktični deo.
- **Git: Claude NIKADA ne radi commit ni push – to radi isključivo korisnik.**

## Modeli
- Učenik: EdgeDCNet9 (izvor: https://github.com/milangrujev-ivi/EdgeDCNetModels, autor M. Grujev; citirati). Originalna arhitektura:
  - Stem: Conv2D(3 filtera, 3×3, stride 2, valid, bez biasa, bez aktivacije).
  - 9 blokova: ZeroPadding2D(1) → DepthwiseConv2D 3×3 valid → ReLU6 → Conv2D 1×1 → ReLU6 (MobileNetV1 stil, bez residuala, bez BatchNorm-a, sve konvolucije use_bias=False).
  - Koraci blokova 1,2,1,2,1,2,1,2,1; kanali 3→6→12→12→24→24→48→48→48→48.
  - Glava: MaxPool2D(3×3) → Dropout(0.1) → Flatten → Dense(2, sigmoid), binary CE. ~11.4k parametara.
  - Poznati problemi: MaxPool 3×3 glava zavisi od rezolucije (na 160×160 ignoriše 16/25 pozicija poslednje 5×5 mape); nema BN ni biasa; vrlo uzak stem.
  - Provereno u repou: podrazumevani ulaz 160×160; tačno 11.366 parametara (isto na 96 i 160). Na 96×96 poslednja mapa je 3×3, pa je MaxPool2D(3×3) tada tačno global max pooling (1×1×48 → Dense). Repo nema licencu, skriptu za trening ni uputstvo za citiranje; sadrži sačuvane modele (.h5/.keras/.tflite, i "Q" verzije) za 96/160/224, nepoznato na kom skupu.
- Učitelj i referentni lagani model: MobileNetV2 (ImageNet težine; 2 faze: zamrznuto telo pa fino podešavanje sa LR ~1e-5, baza pozivana sa training=False).

## Planirana poboljšanja učenika (svako uvoditi i meriti POJEDINAČNO)
1. GlobalAveragePooling2D / GlobalMaxPooling2D glava. 2. BatchNorm (utapa se u konvoluciju pri konverziji). 3. Širi stem / width multiplier. 4. Rezidualne veze (opciono). 5. Izlaz kao logiti (bez aktivacije) zbog KD; softmax + categorical CE za višeklasne skupove. 6. Koraci prilagođeni ulaznoj rezoluciji (interna rezolucija).

## Skupovi podataka
- **Glavni: Visual Wake Words (VWW)** – Chowdhery i dr. 2019, arXiv:1906.05721. Binarna klasifikacija osoba / nema osobe, izveden iz COCO 2014 (oznaka "person" ako okvir osobe zauzima ≥ 0,5 % slike); ~115k trening + ~8k minival slika. Standardna ulazna rezolucija 96×96. Ceo eksperimentalni pipeline radi se na ovom skupu.
  - Nabavka podataka (odlučeno): MLPerf Tiny/Silabs `vw_coco2014_96` se NE koristi – meša sve slike, a njegovih 1000 test slika je deo trening skupa (mlcommons/tiny issue #135). Skup se generiše iz COCO 2014 (notebooks/01_prepare_vww.ipynb) po standardnoj podeli iz rada/pyvww: test = COCO minival (8.059 ID-jeva, lista iz TF Object Detection repoa), train = ostatak train2014+val2014 (maxitrain, ~115k). Oznaka: COCO `area` neke "person" anotacije > 0,5 % površine slike (bez filtriranja iscrowd). Validacija = 10 % maxitrain-a, stratifikovano, seed 42.
  - Čuvanje: cela slika razvučena na 160×160 (bez sečenja), JPEG q95, TFRecord na Drive-u (`MyDrive/master_rad/data/vww_160/`); 96×96 za učenika pravi se resize-om u pipeline-u, 160×160 ostaje za učitelja i eksperimente sa rezolucijom.
  - Poređenje: MLPerf Tiny referentni model za VWW (MobileNetV1 α=0,25, 96×96) i objavljeni rezultati (TFLM rad, MCUNet).
- **Dodatna evaluacija (bez treninga): Wake Vision test skup** (Banbury i dr., wakevision.ai) i njegovi fino podeljeni podskupovi (osvetljenje, udaljenost, starost/pol, prikazane osobe). Preuzima se samo test deo. Cilj: da li destilacija/kompresija više kvare tačnost na teškim slučajevima.
- **Drugi domen: MedMNIST+** (jedan podskup, npr. DermaMNIST ili BloodMNIST; `pip install medmnist`, zvanične podele) – samo ključne konfiguracije, kao provera uopštavanja zaključaka.
- Ne koristiti: CIFAR-10, Plant Pathology.

## Eksperimentalni protokol
- Fiksna podela train/val/test; 3–5 treninga sa različitim seed-om; prijaviti mean ± std. Bez k-fold CV.
- Neravnoteža klasa: težine klasa u gubitku; metrike accuracy, precision, recall, F1 (macro-F1 za višeklasne).
- Menjati jednu promenljivu po eksperimentu (kontrola promenljivih).
- Tehnike: KD (Hinton, temperatura T, alfa), nestrukturirani i strukturirani pruning, weight clustering, PTQ i QAT u INT8; ispitati uticaj REDOSLEDA i kombinacija.
- Napomena: TFLM izvršava guste kernele → nestrukturirani pruning i clustering smanjuju samo kompresovanu (zip) veličinu, ne RAM/latenciju; strukturirani pruning smanjuje i RAM i latenciju.
- Konverzija: potpuno INT8 uključujući ulaz/izlaz (inference_input_type = inference_output_type = tf.int8), reprezentativni skup za kalibraciju.
- Metrike na uređaju: veličina modela (Flash), arena_used_bytes (RAM), latencija po inferenciji (prosek preko više uzastopnih inferencija, bez inicijalizacije), sa i bez ESP-NN (dva build-a). Energija: odloženo.

## Radni tok (dogovoreno sa korisnikom)
- Metodologija nije konačna – menja se dogovorom tokom rada.
- Colab notebook-ovi su u `notebooks/`, numerisani redom pokretanja. Posle generisanja svakog notebook-a koji se pokreće na Colab-u, Claude to javlja u razgovoru; korisnik pokreće i pastuje output u razgovor.
- Colab je povezan sa Google Drive-om; koren je `MyDrive/master_rad/` (data/, models/, results/).
- Svaka verzija modela: prvo laptop (Python TFLite interpreter nad test skupom), zatim ESP32-S3. Svaki put prvo brzi test na 50 slika (samo da skripta ne puca – NE beleži se), pa test nad celim skupom.
- Rezultati celih testova se upisuju u `results.md` (+ mašinski čitljivo u `results/`). Meriti uobičajene metrike i one koje se koriste u benchmark-ovima korišćenih skupova, kao i TinyML metrike (parametri, Flash, RAM/arena, latencija...).
- Laptop: Windows 10, bez NVIDIA GPU; Python 3.12 i 3.10 instalirani (podrazumevani 3.14 – za TF koristiti 3.12 venv); TF i ESP-IDF još nisu instalirani; Google Drive for desktop nije instaliran.

## Tehničke napomene
- tensorflow-model-optimization (pruning/clustering/QAT) ne podržava Keras 3 – koristiti tf-keras (TF_USE_LEGACY_KERAS=1) ili proveriti aktuelnu kompatibilnost pre implementacije.
- Podatke pripremiti jednom (resize, podela, keš) i čuvati na Google Drive-u; učitelja istrenirati jednom i sačuvati.
- Svi rezultati u mašinski čitljivom obliku (CSV/JSON po eksperimentu: konfiguracija, seed, metrike) radi kasnijih tabela i grafika u radu.
