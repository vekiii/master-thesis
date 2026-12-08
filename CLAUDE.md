# CLAUDE.md – Master rad: KD + kompresija za vizuelnu klasifikaciju na ESP32-S3

## O projektu
Praktični deo master rada (ELFAK Niš). Tema: primena destilacije znanja (KD) i tehnika kompresije (pruning, weight clustering, PTQ/QAT INT8) na lakoj CNN (EdgeDCNet9) za klasifikaciju slika, sa izvršavanjem na mikrokontroleru.
- Hardver: Waveshare/Geekworm ESP32-S3 N16R8 (2× Xtensa LX7 @ 240 MHz, 512 KB SRAM, 8 MB PSRAM, 16 MB Flash).
- Inferencija na uređaju: TensorFlow Lite Micro (esp-tflite-micro) + ESP-NN optimizovani kerneli, ESP-IDF, C/C++.
- Trening: TensorFlow/Keras na Google Colab-u (T4 GPU, ograničene sesije). Odluka: ostajemo na Kerasu (ne PyTorch), a na uređaju na TFLM (običan TFLite/LiteRT traži OS i ne radi na ESP32-S3).
- Redosled provere modela: najpre .tflite (INT8) u Python TFLite interpreteru na računaru (tačnost), zatim isti fajl na ESP32-S3 (latencija, RAM). Pločica je preuzeta od profesora 2026-12-07.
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
  - Provereno u repou: podrazumevani ulaz 160×160; tačno 11.366 parametara (isto na 96 i 160). Na 96×96 poslednja mapa je 3×3, pa je MaxPool2D(3×3) tada tačno global max pooling (1×1×48 → Dense). Repo nema licencu ni skriptu za trening; sadrži sačuvane modele (.h5/.keras/.tflite, i "Q" verzije) za 96/160/224, trenirane na Plant Pathology (zdrav/bolestan list) – za nas nebitni.
  - Citirati: M. Grujev, D. Stojanović, A. Milosavljević, M. Ilić, V. Prodanović, "An efficient real-time apple disease classification approach using a novel lightweight neural network on an Arduino edge device", SSRN preprint (nije recenziran), https://ssrn.com/abstract=5430189. Rad: Adam + binary CE, 500 epoha, 10×10-fold CV, PTQ INT8, Arduino Nano 33 BLE Sense (TFLM + CMSIS-NN). Referentne vrednosti EdgeDCNet9Q: 96×96 → 36,2 KB model, 64,3 KB arena, 137,5 ms; 160×160 → 36,2 KB, 162,2 KB, 463,8 ms. Rad navodi 23,3k parametara za EdgeDCNet9, što se NE slaže sa kodom u repou (11.366) – pri poređenju to napomenuti.
- Učitelj i referentni lagani model: MobileNetV2 (ImageNet težine; 2 faze: zamrznuto telo pa fino podešavanje sa LR ~1e-5, baza pozivana sa training=False).
  - Učitelj (notebook 02, odlučeno): MobileNetV2 α=1.0, ulaz 160×160; ImageNet glava (GAP → Dense(1000)) zamenjena sa GAP → Dropout(0.2) → Dense(2) logiti; faza 1 Adam 1e-3 (zamrznuto telo), faza 2 Adam 1e-5 (celo telo); batch 128; bez težina klasa; mixed precision + deterministički režim; seed 25.
- Konvencija za sve modele: ulaz su sirovi pikseli float32 u [0, 255] (skaliranje je unutar modela), izlaz su 2 logita (bez softmax-a). Zajednički kod je u `src/` (vww_data, augment, models, training, metrics), sve na tf_keras.

- Trening učenika (odlučeno 2026-12-08): od nule (nije fine-tuning), patience **20** (min_delta 1e-3), Adam LR 1e-3 (Keras podrazumevano; original ne zadaje LR), batch 128, iste augmentacije, seed 25, bez LR warmup-a za sada. Svaka konfiguracija = poseban Colab notebook + poseban `RUN_NAME` i folder `results/<run>/`. Redosled: 03 = original (sigmoid + binary CE), 04 = isto ali logiti + softmax CE; posle toga Claude piše predlog sledećih koraka, a korisnik bira. Neke izmene se probaju izolovano, neke kumulativno (odlučuje se usput).
- `src/models.build_edgedcnet9` je verna kopija originala (11.366 parametara) + `Rescaling(1/255)` ispred. Kod modela nema pretprocesiranje, ali autorovi INT8 modeli (`EdgeDCNet9Q[96/160].tflite`) imaju ulaznu skalu 1/255, zero point 0 → trenirali su na pikseli/255, pa je /255 verno. Učenik se trenira u **float32** (mixed precision: na sintetičkoj proveri float16 nikad ne izađe iz početnog platoa). Nalaz: bez BN-a i sa Keras podrazumevanom inicijalizacijom (DepthwiseConv fan_in = 9·C) signal pri inicijalizaciji opada ~10⁻⁹ do glave → početni plato na ln 2 (na sintetičkim podacima ~1500 koraka sa /255, <240 sa sirovim 0–255). Argument za BN kao modifikaciju.
- Rezultat 03 (2026-12-08, `edgedcnet9_original_96_seed25`): test acc 0,7593 (val 0,7637), 153 epohe (najbolja 133), 15,5 s/epohi. Plato prvih 7 epoha. Bez overfittinga (train ≈ val) → ograničen kapacitetom/optimizacijom. Notebook 04 = `edgedcnet9_logits_96_seed25` (jedina razlika OUTPUT='logits').
- Rezultat 04 (2026-12-08): test acc 0,7592 (= original), AUC 0,838, val 0,7699; 140 epoha (najbolja 120); plato 4 epohe. Pomereno samo radno mesto (recall ↓, specificity ↑). Logits verzija je osnova za dalje modifikacije (KD); od sada je izlaz uvek logiti + softmax CE (odlučeno, bez povratka na sigmoid). Svaki novi trening = poseban notebook.
- Notebook 05 (`edgedcnet9_bn_96_seed25`): 04 + BatchNorm (Keras podrazumevano) posle svake konvolucije (stem, dw, pw), pre ReLU6; konvolucije i dalje bez biasa. `build_edgedcnet9(batchnorm=True)`. Keras broji 13.358 parametara, posle utapanja BN-a 11.864 (11.366 + 498 biasa). BN se prebacuje na nefuzionisani kernel (`unfuse_batchnorm`) radi determinizma. Pretpostavka korisnika: BN neće mnogo podići tačnost, ali će ubrzati i stabilizovati trening.
- Rezultat 05 (2026-12-08): test acc 0,7888 (+2,96 p.p. u odnosu na 04), AUC 0,873, val 0,7990; 125 epoha (najbolja 105), 22 s/epohi. Nema platoa, ~4× brže dostiže nivo iz 04, ali je val kriva ~2× šumovitija (konstantan LR) → argument za LR raspored.
- Notebook 06 (`edgedcnet9_bn_rlr_96_seed25`, odlučeno posle 05): 05 + smanjenje LR na platou (pravilo kao keras ReduceLROnPlateau: ×0,5 posle 8 epoha bez poboljšanja val loss-a > min_delta 1e-3, min 1e-5, cooldown 0), implementirano u `src/training.py` (`run_phase(..., reduce_lr=dict(...))`) da bi stanje LR-a bilo u checkpoint-u; ES brojač se ne resetuje pri smanjenju. Patience 8 a ne 5: reprodukcija pravila nad val loss-om iz 05 pokazala je da bi 5 smanjivalo LR već od epohe 26 zbog šuma. Ako se pokaže dobro, LR raspored postaje deo protokola za sve naredne modele.
- Redosled posle 06 (predlog): 07 GAP glava, 08 širina (stem 8 / ×1,5 / ×2), pa rezidualne veze i koraci ako ostane vremena – kumulativno na najboljem. Korisnik bira.
- Stari predlog posle 04 (pre rezultata 05): 06 GAP glava (izolovano), zatim kombinacija kao nova osnova, pa LR raspored (ReduceLROnPlateau) i širina (stem 8 / width ×1,5 / ×2); rezidualne veze i koraci ako ostane vremena. Korisnik bira.

## Planirana poboljšanja učenika (svako uvoditi i meriti POJEDINAČNO)
1. GlobalAveragePooling2D / GlobalMaxPooling2D glava. 2. BatchNorm (utapa se u konvoluciju pri konverziji). 3. Širi stem / width multiplier. 4. Rezidualne veze (opciono). 5. Izlaz kao logiti (bez aktivacije) zbog KD; softmax + categorical CE za višeklasne skupove. 6. Koraci prilagođeni ulaznoj rezoluciji (interna rezolucija).

## Skupovi podataka
- **Glavni: Visual Wake Words (VWW)** – Chowdhery i dr. 2019, arXiv:1906.05721. Binarna klasifikacija osoba / nema osobe, izveden iz COCO 2014 (oznaka "person" ako okvir osobe zauzima ≥ 0,5 % slike); ~115k trening + ~8k minival slika. Standardna ulazna rezolucija 96×96. Ceo eksperimentalni pipeline radi se na ovom skupu.
  - Nabavka podataka (odlučeno): MLPerf Tiny/Silabs `vw_coco2014_96` se NE koristi – meša sve slike, a njegovih 1000 test slika je deo trening skupa (mlcommons/tiny issue #135). Skup se generiše iz COCO 2014 (notebooks/01_prepare_vww.ipynb) po standardnoj podeli iz rada/pyvww: test = COCO minival (8.059 ID-jeva, lista iz TF Object Detection repoa), train = ostatak train2014+val2014 (maxitrain, ~115k). Oznaka: COCO `area` neke "person" anotacije > 0,5 % površine slike (bez filtriranja iscrowd). Validacija = 10 % maxitrain-a, stratifikovano, seed 42.
  - Čuvanje: cela slika razvučena na 160×160 (bez sečenja), JPEG q95, TFRecord na Drive-u (`MyDrive/master_rad/data/vww_160/`) – za učitelja i eksperimente sa rezolucijom (notebook 01).
  - 96×96 za učenika (odlučeno): pravi se OBAVEZNO direktno iz COCO originala (puno dekodiranje + jedan Lanczos resize, cela slika razvučena). Čuva se kao sirovi uint8 `.npy` po podeli (`x_/y_/id_<split>.npy`, redovi po image_id) u `MyDrive/master_rad/data/vww_96/` (notebook 01b). Iste oznake i podela kao 160 (čita `vww_metadata.csv.gz`). Pri treningu se ceo skup drži u RAM-u; isti test niz ide u PC interpreter i na ESP32-S3.
  - Poređenje: MLPerf Tiny referentni model za VWW (MobileNetV1 α=0,25, 96×96) i objavljeni rezultati (TFLM rad, MCUNet).
- **Dodatna evaluacija (bez treninga): Wake Vision test skup** (Banbury i dr., wakevision.ai) i njegovi fino podeljeni podskupovi (osvetljenje, udaljenost, starost/pol, prikazane osobe). Preuzima se samo test deo. Cilj: da li destilacija/kompresija više kvare tačnost na teškim slučajevima.
- **Drugi domen: MedMNIST+** (jedan podskup, npr. DermaMNIST ili BloodMNIST; `pip install medmnist`, zvanične podele) – samo ključne konfiguracije, kao provera uopštavanja zaključaka.
- Ne koristiti: CIFAR-10, Plant Pathology.

## Eksperimentalni protokol
- Fiksna podela train/val/test. Bez k-fold CV.
- Seed (odlučeno): prvo se SVE konfiguracije treniraju sa jednim fiksnim seed-om – trening seed = **25** (ne 42; seed 42 ostaje samo za već napravljenu val podelu). Kasnije, ako ostane vremena, ključne konfiguracije se ponavljaju sa još par seed-ova (mean ± std).
- Redosled konfiguracija određuje korisnik: kad dođe vreme, Claude navede listu preostalih konfiguracija (od prve do poslednje), a korisnik kaže da li se nastavlja na sledeću ili se neka preskače.
- Early stopping po val loss-u (kod KD-a: CE prema pravim oznakama na validaciji), uz vraćanje najboljih težina. Trening traje dok ga ne zaustavi early stopping (odlučeno; MAX_EPOCHS=1000 je samo sigurnosna granica); patience 5, min_delta 1e-3 (odlučeno; 1e-4 je brojao šum kao poboljšanje i nepotrebno produžavao trening).
- Checkpoint na Drive na svakih 2 epohe (odlučeno) + na kraju faze (`src/training.py`, dva slota a/b); sadrži sve za nastavak u novoj sesiji (trenutne težine, stanje optimizatora, epoha/faza, najbolje težine do sada i stanje early stopping-a, istorija metrika).
- Augmentacije (odlučeno, FIKSNE za sve modele, samo trening skup): okretanje levo-desno; mala rotacija ±10° sa popunom odrazom (reflect); osvetljenje, kontrast i zasićenje ±15–20 %. NE koristiti: okretanje gore-dole, sečenje, zoom out, šum. Kod KD-a učitelj (160) i učenik (96) dobijaju istu augmentaciju (isti nasumični parametri). Razlog: oznaka zavisi od veličine osobe (prag 0,5 % površine; 12,1 % "no person" trening slika sadrži sitnu osobu), pa augmentacije koje menjaju veličinu/vidljivost osobe kvare oznake.
- Kasniji dodatni eksperimenti (opciono): grayscale ulaz (manji ulazni tenzor/arena, ne parametri); otpornost na rotaciju (test skup okrenut za 90°/180°, bez menjanja treninga).
- Neravnoteža klasa: za VWW se težine klasa NE koriste (48 % / 52 %, praktično balansirano); težine klasa samo za izrazito neuravnotežene skupove (npr. MedMNIST). Metrike accuracy, precision, recall, F1 (macro-F1 za višeklasne).
- Menjati jednu promenljivu po eksperimentu (kontrola promenljivih).
- Tehnike: KD (Hinton, temperatura T, alfa), nestrukturirani i strukturirani pruning, weight clustering, PTQ i QAT u INT8; ispitati uticaj REDOSLEDA i kombinacija.
- Napomena: TFLM izvršava guste kernele → nestrukturirani pruning i clustering smanjuju samo kompresovanu (zip) veličinu, ne RAM/latenciju; strukturirani pruning smanjuje i RAM i latenciju.
- Konverzija: potpuno INT8 uključujući ulaz/izlaz (inference_input_type = inference_output_type = tf.int8), reprezentativni skup za kalibraciju.
- Metrike na uređaju: veličina modela (Flash), arena_used_bytes (RAM), latencija po inferenciji (prosek preko više uzastopnih inferencija, bez inicijalizacije), sa i bez ESP-NN (dva build-a). Energija: odloženo.

## Radni tok (dogovoreno sa korisnikom)
- Metodologija nije konačna – menja se dogovorom tokom rada.
- Colab notebook-ovi su u `notebooks/`, numerisani redom pokretanja. Posle generisanja svakog notebook-a koji se pokreće na Colab-u, Claude to javlja u razgovoru; korisnik pokreće i pastuje output u razgovor.
- Colab je povezan sa Google Drive-om; koren je `MyDrive/master_rad/` (data/, models/, results/).
- Colab notebook (sa izlazima) se automatski čuva u `G:\My Drive\Colab Notebooks\` – Claude može sam da pročita izlaze i greške odatle, ne mora da se kopiraju u razgovor.
- Svaka verzija modela: prvo laptop (Python TFLite interpreter nad test skupom), zatim ESP32-S3. Svaki put prvo brzi test na 50 slika (samo da skripta ne puca – NE beleži se), pa test nad celim skupom.
- Rezultati celih testova se upisuju u `results.md` (+ mašinski čitljivo u `results/<model>/`, jedan folder po istreniranom modelu: `training.json`, `training_history.csv`, `training_curves.png`, `<artifact>_pc.json`, `<artifact>_mcu_<espnn|ref>.json`, ...; isto i na Drive-u u `results/<model>/`).
- Vreme se meri po slici i po fazama, odvojeno (odlučeno 2026-12-08): učitavanje, prenos podataka (MCU: UART prijem + CRC i ostatak povratnog puta), pretprocesiranje (uint8→int8, na MCU-u radi pločica), čista inferencija (`Invoke`), postprocesiranje (dekvantizacija, softmax, odluka). Glavna latencija MCU-a = prosek N uzastopnih `Invoke` (BENCH).
- **Bez odobrenja korisnika ne pokretati nikakve zvanične testove, konverziju (kvantizaciju) ni nove korake eksperimenta** – samo predložiti. Kvantizacija/kompresija i merenje na modulu tek kad su svi modeli istrenirani (plan: prvo svi treninzi na Colab-u, modeli se čuvaju, pa po potrebi na modul). Meriti uobičajene metrike i one koje se koriste u benchmark-ovima korišćenih skupova, kao i TinyML metrike (parametri, Flash, RAM/arena, latencija...).
- Laptop: Windows 10, bez NVIDIA GPU; Python 3.12 i 3.10 instalirani (podrazumevani 3.14 – za TF koristiti 3.12 venv); TF i ESP-IDF se instaliraju tek kad zatrebaju (TF u venv-u pri prvom testu na laptopu, ESP-IDF u fazi firmvera); sistemski podrazumevani Python se ne menja. Venv držati VAN projekta (`D:\New folder\master_rad\.venv`).
- Kod ide preko GitHub-a (https://github.com/vekiii/master-thesis, grana `main`): folder projekta se NE sinhronizuje sa Google Drive-om (sukob sa `.git`). Repo je JAVAN (kloniranje bez tokena). Korisnik notebook-ove u Colab ubacuje sa lokalnog diska (File → Upload notebook); ako notebook-u treba kod iz `src/`, prva ćelija radi `git clone` javnog repoa – tada korisnik mora da pushuje pre pokretanja (notebook to treba da napomene). Drive (Google Drive for desktop, strimovanje My Drive kao G:) služi samo za podatke, modele i rezultate (`MyDrive/master_rad/`).
- Na modulu NEMA kamere: test skup se sa laptopa šalje na ESP32-S3 i tamo se radi inferencija. Iste pripremljene ulazne slike (INT8 ulazni tenzor) idu i u PC interpreter i na modul.
- Firmver i merenje (napravljeno 2026-12-07, `firmware/`, `scripts/mcu_run.py`):
  - Prenos: USB-UART (port "COM", CH343, COM3) na 2.000.000 baud; tekstualne komande + binarna slika + CRC-32. Oko 1 s po slici za učitelja (160×160).
  - Model NIJE ugrađen u firmver: upisuje se u flash particiju `model` (0x400000, do 12 MB) sa 64-bajtnim zaglavljem i mapira iz flash-a; jedan firmver za sve modele. Runner upisuje model samo ako se CRC razlikuje.
  - Arena: interna SRAM ako model stane (max ~260 KB), inače PSRAM (`--arena` za forsiranje). Latencija = esp_timer oko `Invoke()`; BENCH = 1 zagrevanje + N uzastopnih.
  - Dva build-a: `build/` (ESP-NN) i `build_ref/` (TFLM referentni kerneli, `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n`). Komponente: esp-tflite-micro 1.4.4, esp-nn 1.6.0 (`dependencies.lock` se commit-uje). esp-nn ima i opciju rada na 2 jezgra (nije uključena).
  - Izlazi modula se porede slika po slika sa PC interpreterom. PC evaluacija koristi TFLite **referentne** kernele (najbliži TFLM-u; na ovom laptopu i brži od optimizovanih).
  - Lokalni keš za evaluaciju: `D:\New folder\master_rad\cache\vww_<size>\` (test niz po image_id + 500 kalibracionih slika = prvih 500 iz train shard-a 000, isti ID-jevi za 96 i 160).
- Na modulu se meri SVAKI model, uključujući učitelja (MobileNetV2, verovatno uz arenu u PSRAM-u) – radi poređenja.
- Rezolucija: učenik 96×96 (kao benchmark-ovi VWW / MLPerf Tiny), učitelj 160×160 (odlučeno); skup se čuva i u 160×160 (učitelj, eksperiment sa rezolucijom) i u 96×96 iz originala (učenik).
- Pločica: ESP32-S3-WROOM-1(U)-N16R8 – 16 MB Quad flash, 8 MB **Octal** PSRAM (u sdkconfig: CONFIG_SPIRAM_MODE_OCT; GPIO35–37 zauzeti).
  - Preuzeta od profesora 2026-12-07; generička ploča u stilu DevKitC-1. Ima dva USB-C porta: "COM" (USB-UART čip CH343, na laptopu COM3, konzola UART0 na GPIO43/44) i "USB" (nativni USB-OTG / USB-Serial-JTAG, GPIO19/20). Ima dugmad RST i BOOT, RGB LED (verovatno WS2812 na GPIO48 – neprovereno) i crvenu LED za napajanje.
  - Provereno esptool-om: ESP32-S3 (QFN56) rev v0.2, 40 MHz kristal, MAC c4:9e:7e:14:9f:98, flash 16 MB (proizvođač 0x68 = Boya, QIO 80 MHz), octal PSRAM 8 MB (AP, 64 Mbit, 80 MHz).
  - Na njoj je bio profesorov ESP-IDF v5.5.6 projekat `camera_test`, koji je koristio 2.000.000 baud preko CH343 (korisno za brz prenos test skupa). Pun 16 MB backup je u `D:\New folder\master_rad\esp32_backup\camera_test_full_flash_16MB.bin` (vraćanje: `esptool write-flash 0 <fajl>`). Flash je zatim obrisan.
  - esptool 5.7 i pyserial su instalirani u laptop venv.
- ESP-IDF v5.5.6 instaliran (2026-12-07, offline instaler) u `D:\Espressif`. Izabrano: samo target ESP32-S3, WinUSB JTAG drajver, bez WCH drajvera (CH343 već radi), Defender izuzeci. Python 3.11 u `D:\Espressif\python_env\idf5.5_py3.11_env`.
  - Aktivacija iz Claude-ovog PowerShell-a (kao prečica "ESP-IDF 5.5 PowerShell"): `. "D:\Espressif\Initialize-Idf.ps1" -IdfId esp-idf-196c8e044634f2ee4a638cc04a937dc1` (`export.ps1` direktno NE radi).
  - Provereno: hello_world se gradi, flešuje na COM3 i radi. Build radi i iz putanje projekta sa razmakom (`D:\New folder\...`) – subst nije potreban.
- Energija: korisnik za sada nema merni uređaj; dogovoriće se sa profesorom.

## Tehničke napomene
- tensorflow-model-optimization (pruning/clustering/QAT) ne podržava Keras 3 – koristiti tf-keras (TF_USE_LEGACY_KERAS=1) ili proveriti aktuelnu kompatibilnost pre implementacije.
- Pruning (provereno lokalno, TF 2.21 + tf_keras 2.21 + tfmot 0.8.1): radi. Maska se ažurira samo na svakih `frequency` koraka (podrazumevano 100) – raspored proređivanja podesiti prema broju koraka. tfmot NE proređuje DepthwiseConv2D (ostaje gust); proređuju se Conv2D (i 1×1) i Dense. Kod EdgeDCNet9 to znači da nestrukturirani pruning pogađa samo stem, 1×1 konvolucije i glavu.
- Determinizam + fino podešavanje sa zamrznutim BN (training=False) na GPU: TF nema deterministički kernel za FusedBatchNormGradV3 u inference režimu → pre faze fine-tuninga pozvati `models.unfuse_batchnorm(model)` (ista funkcija, nefuzionisani kernel; provereno: izlazi identični, BN statistike ostaju zamrznute).
- tf_keras 2.21 na Windows-u ne učitava `.keras`/`.weights.h5` sa ugnježdenim modelom (putanje u h5 spaja sa `\`). Na laptopu učitavati preko `src.models.load_model()` (ispravlja putanje; na Colab-u nema efekta).
- PTQ učitelja daje ulaz tačno `pixel − 128` (scale 1, zero point −128), pa je ulaz modula prosto uint8 slika pomerena za 128.
- Laptop venv napravljen: `D:\New folder\master_rad\.venv` (Python 3.12, tensorflow 2.21.0, tf_keras 2.21.0, tensorflow-model-optimization 0.8.1).
- Podatke pripremiti jednom (resize, podela, keš) i čuvati na Google Drive-u; učitelja istrenirati jednom i sačuvati.
- Svi rezultati u mašinski čitljivom obliku (CSV/JSON po eksperimentu: konfiguracija, seed, metrike) radi kasnijih tabela i grafika u radu.
