# Progress Detail: Eye Disease Classification (COMP6826001)

**COMP6826001 Deep Learning, BINUS University**
Status per 21 Desember 2026 (notebook 06 dan 07 selesai, gerbang non-fundus aktif di app, acuan tugas = form submit terbaru).

Dokumen ini pelengkap [`progress_summary.md`](progress_summary.md). Summary berisi gambaran besar. Dokumen ini berisi semua detail yang ada di balik gambaran itu: keputusan desain beserta alasannya, alternatif yang sempat dipertimbangkan lalu ditolak, konfigurasi lengkap tiap notebook, angka per seed dan per kelas, masalah yang ditemui dan cara memperbaikinya, sampai detail app. Semua angka diambil dari file di `outputs/` dan output sel notebook di `notebooks/`.

---

## Daftar isi

1. [Konteks tugas](#1-konteks-tugas)
2. [Timeline](#2-timeline)
3. [Desain penelitian dan keputusan awal](#3-desain-penelitian-dan-keputusan-awal)
4. [Dataset: pemilihan, sumber, dan cara upload ke Kaggle](#4-dataset-pemilihan-sumber-dan-cara-upload-ke-kaggle)
5. [Preprocessing, augmentation, dan setting training bersama](#5-preprocessing-augmentation-dan-setting-training-bersama)
6. [Notebook 01: Dataset A (E1–E5)](#6-notebook-01-dataset-a-e1e5)
7. [Notebook 02: Persiapan data A + B + C](#7-notebook-02-persiapan-data-a--b--c)
8. [Notebook 03: Single-site vs pooled](#8-notebook-03-single-site-vs-pooled)
9. [Notebook 04: Federated Learning (FedAvg dan FedProx)](#9-notebook-04-federated-learning-fedavg-dan-fedprox)
10. [Eksperimen tambahan dan analisis: notebook 05, 05b, 06, 07, 07b, 07c](#10-eksperimen-tambahan-dan-analisis-notebook-05-05b-06-07-07b-07c)
11. [Ide yang dipertimbangkan tapi tidak dijalankan](#11-ide-yang-dipertimbangkan-tapi-tidak-dijalankan)
12. [Application (Streamlit)](#12-application-streamlit)
13. [Keterbatasan lengkap](#13-keterbatasan-lengkap)
14. [Catatan konsistensi dokumen](#14-catatan-konsistensi-dokumen)
15. [Cara reproduksi dan lingkungan](#15-cara-reproduksi-dan-lingkungan)
16. [Indeks file output](#16-indeks-file-output)

---

## 1. Konteks tugas

Ada dua dokumen tugas. Keputusan awal (sampai notebook 05 dan app versi pertama) dibuat berdasarkan **brief awal**. Pada 21 Desember 2026 tim menerima **form submit final project terbaru**, yang sekarang jadi acuan. Notebook 06, notebook 07, dan gerbang non-fundus di app dibuat untuk memenuhi form terbaru.

**Form submit terbaru (acuan sekarang)**

| Hal | Isi |
|---|---|
| Deliverable | Aplikasi yang berjalan dan technical report. **Video tidak lagi diminta.** |
| Rubric | Data Preparation & Experimental Workflow 20%, Model Construction 20%, Model Behavior & Performance Analysis 20%, Real-World Suitability & Limitations 15%, Working Application 15%, AI Usage, Verification & Reflection 10% |
| Eksperimen | Baseline dan minimal 2 skenario, tiap eksperimen dijelaskan apa yang berubah, kenapa, dan efeknya |
| Training analysis (bagian 12) | Training loss, validation loss, training metric, dan validation metric. Bahas overfitting, underfitting, stabilitas, dan gradien kalau relevan. |
| Error analysis (bagian 14) | Harus mencari pola, bukan hanya menghitung |
| Real-world (bagian 15) | Robustness, biaya komputasi (termasuk memori dan hardware), skalabilitas |
| User testing (bagian 17) | Diuji pengguna nyata. Metode pengganti harus disetujui dosen. |
| Report (bagian 18) | 10 bagian: Introduction (termasuk target user dan scope), Dataset, DL Fundamentals and Model, System Design, Experimental Methodology, Results, Analysis, Real-World Evaluation, Conclusion, AI Usage Declaration |
| AI (bagian 19–22) | AI Usage Log (tool, tujuan, komponen, cara verifikasi) dan refleksi kesalahan AI. AI Use Type tertulis "Integrated" dengan kalimat yang membatasi aplikasi AI, sementara bagian 19 menyebut AI boleh dipakai; sebaiknya dikonfirmasi ke dosen. |

**Brief awal (FM-BINUS-AA-FPU-875/R0, September 2025)**

| Hal | Isi |
|---|---|
| Bobot penilaian | Application 40% (functionality 20, usability 10, reliability 10), Report 40%, Video 20% |
| Report | 10–15 halaman, IEEE atau APA, appendix kontribusi tim |
| Video | < 5 menit |
| Platform app | Flask, Django, Streamlit, atau FastAPI, "with instructor approval". Deploy tidak diwajibkan. |
| Deadline | Minggu, minggu ke-14, 23:59 WIB. Telat −10% per hari. |
| Aturan kode | Plagiarisme atau penggunaan kode orang lain tanpa kredit = failing grade |
| Learning outcome | LO3: analisis perilaku model di berbagai skenario training. LO4: kelebihan dan keterbatasan pendekatan yang berbeda. |

Konsekuensinya sama di kedua dokumen: nilai lebih ditentukan oleh kedalaman eksperimen dan analisis, bukan angka akurasi. Topik klasifikasi penyakit mata 4 kelas sudah banyak dikerjakan di Kaggle (banyak notebook dengan akurasi 90%+), jadi pembedanya ada di desain eksperimen (multi-site, FL, audit data) dan analisis keterbatasan.

---|---|
| Bobot penilaian | Application 40% (functionality 20, usability 10, reliability 10), Report 40%, Video 20% |
| Report | 10–15 halaman, IEEE atau APA, appendix kontribusi tim. Di rubric, methodology (15) dan analysis (15) jadi porsi terbesar. |
| Video | < 5 menit. Lebih dari itu masuk kategori Poor. |
| Platform app | Flask, Django, Streamlit, atau FastAPI, "with instructor approval". Deploy tidak diwajibkan, yang diminta prototipe fungsional dengan UI. |
| Deadline | Minggu, minggu ke-14, 23:59 WIB. Telat −10% per hari. |
| Aturan kode | Plagiarisme atau penggunaan kode orang lain tanpa kredit = failing grade. |
| Learning outcome yang relevan | LO3: analisis perilaku model di berbagai skenario training. LO4: kelebihan dan keterbatasan pendekatan yang berbeda. |

Konsekuensinya: nilai lebih ditentukan oleh kedalaman eksperimen dan analisis, bukan angka akurasi. Topik klasifikasi penyakit mata 4 kelas sudah banyak dikerjakan di Kaggle (banyak notebook dengan akurasi 90%+), jadi pembedanya ada di desain eksperimen (multi-site, FL, audit data) dan analisis keterbatasan.

---

## 2. Timeline

| Tanggal | Kejadian | Commit |
|---|---|---|
| 13 Des 2026 | Struktur repo dan dokumentasi awal. Notebook 01 dijalankan di Kaggle. | `a4d2fee` |
| 14 Des 2026 | Hasil notebook 01 masuk repo. Notebook 02, 03, dan 04 dijalankan berurutan di hari yang sama. | `5129346`, `06ff6fb`, `4eb14af`, `efa5483` |
| 15 Des 2026 | Notebook 05 dibuat dan dijalankan dua kali (1 epoch lokal, lalu 2 epoch lokal). Hasil run kedua masuk repo. | `664a161`, `5fdc6ff` |
| 19 Des 2026 | App Streamlit dibuat, teks dan tampilan direvisi, dark mode ditambahkan, progress summary diperbarui. | `4b35613`, `64b0233`, `301dc7d`, `050884b`, `5ede06e` |
| 20–21 Des 2026 | Notebook 05b (FedAvg, 10 epoch lokal, maks 75 round) dijalankan di Kaggle, hasilnya masuk repo di folder terpisah. Dokumentasi notebook 05 dikoreksi soal epoch lokal. | `d5c11ed` |
| 21 Des 2026 | Form submit terbaru diterima. Audit ulang terhadap form. App diberi gerbang non-fundus (gambar random sebelumnya diprediksi yakin). Notebook 06 (training analysis) dan 07 (error analysis, gerbang, biaya inferensi) dibuat, dijalankan di Kaggle, dan hasilnya masuk repo. `ood_stats.npz` dipasang di app. Notebook 07b (halaman review kesalahan) dan 07c (pola kesalahan per sumber) dibuat dan dijalankan di laptop. | `786026f`, `3681cd3` |
| 22 Des 2026 | Checkpoint project (jadwal). | |

Total waktu GPU training (jumlah `train_minutes` semua run, belum termasuk caching dan evaluasi): notebook 01 ±59 menit, 03 ±44 menit, 04 ±62 menit, 05 ±75 menit, 05b ±355 menit, 06 ±74 menit. Notebook 07 tidak melatih model.

---

## 3. Desain penelitian dan keputusan awal

### 3.1 Dari "kalau FL bagus, pakai FL" ke tiga setting pembanding

Rencana awal: coba satu eksperimen dengan Federated Learning (FL), lalu pakai FL kalau hasilnya lebih bagus dari training biasa. Rencana ini diubah karena dua alasan:

- Kalau data, model, epoch, dan augmentation sama, **centralized training adalah batas atas**. FL hampir selalu sama atau sedikit di bawahnya. Kriteria "FL > centralized" akan membuat FL selalu terlihat gagal, padahal nilai FL ada di privasi (data tidak pernah dikumpulkan di satu tempat).
- Di app, yang di-deploy tetap satu model. FL tidak mengubah app, hanya mengubah cerita di report.

Framing yang dipakai: tiga setting dengan peran jelas.

| Setting | Data training | Peran |
|---|---|---|
| Single-site | Data satu site saja | Lower bound (tanpa kolaborasi) |
| FL (FedAvg, FedProx) | Semua site, data tetap di site masing-masing | Yang diuji |
| Pooled (centralized) | Semua site digabung | Upper bound |

Pertanyaan riset: *apakah kolaborasi lewat FL lebih baik daripada training di satu site, dan seberapa dekat hasilnya dengan kalau semua data digabung?*

### 3.2 Opsi partisi client

| Opsi | Isi | Keputusan |
|---|---|---|
| A. Satu dataset, client disimulasikan (split IID dan Dirichlet non-IID dengan α 0.1/0.5/1.0) | Apple-to-apple dengan centralized, mudah dijalankan | Tidak dipilih. Sudah ada paper dengan setup hampir sama di dataset yang sama, dan non-IID-nya buatan. |
| **B. Tiap dataset publik = satu site** | Non-IID alami (beda kamera, negara, distribusi kelas) | **Dipilih.** Lebih realistis untuk cerita FL di rumah sakit. |

### 3.3 "Centralized 1 dataset vs FL 3 dataset" tidak comparable

Sempat ada usulan membandingkan centralized di dataset A dengan FL di A+B+C. Ini **confounded**: jumlah data, domain, distribusi label, dan test set berubah bersamaan, jadi perbedaan hasil tidak bisa diatribusikan ke FL. Solusinya: semua setting memakai data yang sama, setiap site punya test set yang di-hold out dan sama untuk semua setting, dan setiap model dites di semua test set (matriks lintas site). Hasil centralized di dataset A otomatis berperan sebagai "single-site A".

Syarat fairness yang dikunci sejak awal:
- Test set per site sama untuk semua setting.
- Label space sama (4 kelas dataset A).
- Dedup lintas dataset sebelum split, karena dataset A berisi gabungan beberapa sumber publik dan bisa overlap dengan dataset lain.
- Preprocessing seragam.
- Budget training sama (pooled 30 epoch ≈ FL 30 round × 1 epoch lokal).

### 3.4 Istilah

Istilah "local-only" diganti **single-site**. "Local" di FL berarti per client, bukan "di PC lokal", dan istilah itu sempat membingungkan. Di report sebaiknya pakai "single-site" dan definisikan sekali di Methodology.

### 3.5 Urutan kerja

Dataset A dikerjakan dulu (CNN scratch dan EfficientNet), karena:
- Hasilnya langsung jadi baris single-site A.
- Arsitektur terbaik dari sini jadi backbone semua eksperimen multi-site, jadi pemilihan arsitektur tidak perlu diulang.
- Dua model saja (scratch vs pretrained) dianggap terlalu tipis untuk LO3, jadi ditambah variasi skenario training (frozen vs fine-tune, ablation augmentation, ablation class weight) tanpa menambah arsitektur.

### 3.6 Keputusan teknis lain

| Keputusan | Alasan |
|---|---|
| EfficientNet-B0 (bukan varian lebih besar) | Ringan di GPU Kaggle, ukurannya cocok untuk dataset ±4k gambar. |
| FedAvg ditulis manual di PyTorch, bukan Flower | Flower simulation berjalan di atas Ray: ada overhead dan risiko error environment di Kaggle. Versi manual ±50 baris, lebih mudah dijelaskan di report. |
| 3 seed (42, 123, 2024), lapor mean ± std | Supaya perbedaan kecil tidak dibaca sebagai efek nyata. |
| Model dipilih dari validation, test hanya untuk laporan | Mencegah test-set selection. |
| Tidak memakai APTOS, DDR, EyePACS | Dataset DR-only (tidak cocok untuk 4 kelas) dan sudah dipakai di project riset lain. |
| Klaim privasi ditulis "privacy-preserving secara arsitektur" | FedAvg tanpa differential privacy atau secure aggregation masih rentan model inversion. |

---

## 4. Dataset: pemilihan, sumber, dan cara upload ke Kaggle

### 4.1 Site A: Eye Diseases Classification (Kaggle)

- Sumber: `gunavenkatdoddi/eye-diseases-classification` di Kaggle. Lisensi ODbL (wajib atribusi).
- Isi mentah: 4.217 gambar (cataract 1.038, DR 1.098, glaucoma 1.007, normal 1.074).
- Gabungan beberapa dataset publik (IDRiD, Ocular Recognition/ODIR, HRF, retinal_dataset, DRIVE). Karena sudah berisi ODIR, **ODIR-5K tidak dipakai** sebagai site lain.
- Audit resolusi dan format per kelas:

| Kelas | n | Resolusi median | Resolusi unik | Resolusi dominan (porsi) | Format |
|---|---|---|---|---|---|
| cataract | 1.038 | 256×256 | 5 | 256×256 (61,7%) | jpg 938, png 100 |
| diabetic_retinopathy | 1.098 | 512×512 | 1 | 512×512 (100%) | jpeg 1.098 |
| glaucoma | 1.007 | 256×256 | 5 | 256×256 (59,6%) | jpg 906, png 101 |
| normal | 1.074 | 512×512 | 1 | 512×512 (100%) | jpg 1.074 |

  Tidak ada resolusi yang eksklusif untuk satu kelas (0/4.217), tapi pasangan (resolusi, ekstensi file) jelas berkorelasi dengan kelas. Ini dasar dugaan **shortcut learning**.

### 4.2 Site B: MuReD (pengganti dataset Sylhet)

**Riwayat:** site B awalnya dataset Sylhet dari Kaggle (`mahin661/...`). Setelah dicek, dataset ini ditolak karena:
- Kelas cataract berisi foto mata luar, bukan citra fundus.
- Ada 250 gambar identik yang labelnya berbeda.
- Semua gambar sudah di-resize ke 224×224 dan sebagian sudah di-augmentasi dengan noise.
- Asal-usulnya hanya dari deskripsi uploader.

Diganti **Multi-Label Retinal Diseases (MuReD)**:
- Rodriguez, Al-Marzouqi, Liatsis (Khalifa University), arXiv 2207.02335. Mendeley Data, DOI 10.17632/pc4mb3h8hz.2, CC BY 4.0.
- Gabungan ARIA, STARE, dan split training RFMiD. 2.208 gambar setelah gambar paling buram dibuang, 20 label **multi-label**.
- Label ada di `train_data.csv` dan `val_data.csv`, bukan di nama folder. Kedua CSV di-upload ke Kaggle sebagai dataset terpisah (`label-mured-eye-diseases`), gambarnya di `mured-eye-diseases-images-datasets`.
- Hanya gambar dengan **tepat satu** label dari DR, ODC, NORMAL yang dipakai. Dari 2.208 baris CSV: 966 dipakai (DR 357, ODC 119, NORMAL 490). Sisanya dibuang: multi-label 497, OTHER 148, DN 104, MH 82, BRVO 59, RS 53, ARMD 52, ODE 51, CRVO 45, MYA 40, CSR 31, TSLN 21.
- ODC (optic disc cupping) dipetakan ke `glaucoma` sebagai **proxy**. ODC adalah tanda glaucoma, bukan diagnosis pasti.
- MuReD tidak punya split test resmi (hanya train 774 / val 192 dari gambar terpakai). Split bawaan diabaikan, dibuat split 70/15/15 sendiri.
- Format: png dan tif, resolusi bervariasi (133 resolusi unik untuk DR, median ±1389×1391).

Sebagai sumber cadangan sempat dicatat Bajwa Hospital Multi Eye Disease Dataset (India, Mendeley `rgwpd4m785/3`, ±100 gambar per kelas normal/cataract/glaucoma). Tidak dipakai.

### 4.3 Site C: Eye Disease Image Dataset, Faridpur

- Sharmin et al., *Data in Brief* 57 (2024) 110979. Mendeley Data, DOI 10.17632/s9bfhswzjb.1, CC BY 4.0. Data dua rumah sakit mata di Faridpur, Bangladesh.
- Hanya folder **Original** yang dipakai (folder augmented ±16k gambar diabaikan).
- Kelas yang dipakai: Diabetic Retinopathy 1.509, Glaucoma 1.349, Healthy 1.024 (→ `normal`). Total 3.882.
- Masalah upload: zip asli punya folder `Central Serous Chorioretinopathy [Color Fundus]`, dan karakter `[ ]` ditolak Kaggle. Solusinya membuat zip berisi 3 folder yang dipakai saja, lalu upload sebagai private dataset (`eye-disease-image-dataset-rashid-3-class-only`).
- Semua gambar 2004×1690 jpg (satu resolusi untuk semua kelas, jadi tidak ada shortcut resolusi di C).

### 4.4 Label space

Label space mengikuti A: `cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`. Kelas di B dan C yang tidak ada di A dibuang. Akibatnya **cataract hanya ada di A**. Ini disengaja dan diperlakukan sebagai *label skew* (non-IID) yang realistis untuk FL.

Pemetaan nama folder (setelah dinormalisasi huruf kecil): `diabetic retinopathy`/`dr` → `diabetic_retinopathy`, `healthy`/`normal` → `normal`. MuReD: `DR` → `diabetic_retinopathy`, `ODC` → `glaucoma`, `NORMAL` → `normal`.

---

## 5. Preprocessing, augmentation, dan setting training bersama

### 5.1 Preprocessing (sama di semua notebook dan di app)

1. `crop_fundus(img, thr=10)`: mask = piksel dengan nilai maksimum channel > 10. Kalau mask > 5% area, gambar di-crop ke bounding box mask. Kalau hampir semua gelap, tidak di-crop.
2. Pad jadi persegi dengan warna hitam (gambar di tengah).
3. Resize ke 256×256 (bilinear).
4. Disimpan sebagai cache JPEG quality 95, nama file = MD5 gambar asli. Karena itu app juga melakukan JPEG round trip q95 supaya inputnya identik.
5. Saat training dan evaluasi, gambar cache di-resize/crop ke 224×224, lalu dinormalisasi mean `[0.485, 0.456, 0.406]` dan std `[0.229, 0.224, 0.225]` (ImageNet).

### 5.2 Augmentation (train saja)

```
RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.95, 1.05))
RandomHorizontalFlip()
RandomRotation(15)
ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
```
Eval: `Resize((224, 224))` saja.

### 5.3 Setting training standar (E3, dipakai di notebook 03–05)

| Parameter | Nilai |
|---|---|
| Model | torchvision `efficientnet_b0`, weight `IMAGENET1K_V1`, `classifier[1]` diganti `Linear(1280, 4)` |
| Parameter | 4,01 juta, semua trainable |
| Optimizer | AdamW, weight decay 1e-4. LR backbone (`features`) 1e-4, LR head (`classifier`) 1e-3 |
| Scheduler | CosineAnnealingLR, T_max = jumlah epoch (30) |
| Loss | CrossEntropyLoss |
| Batch size | 32 |
| Epoch maksimal | 30 |
| Early stopping | patience 7, berdasarkan val macro-F1 |
| Mixed precision | float16 autocast + GradScaler di GPU |
| Seed | 42, 123, 2024. `cudnn.benchmark = True`, jadi ada non-determinisme kecil antar run. |

Semua notebook punya `QUICK_RUN` (subset data, 2 epoch, 1 seed) untuk smoke test, dan otomatis melewati run yang sudah punya file `.json` + `.pt` (aman kalau sesi Kaggle putus). Di akhir tiap notebook ada sel yang membuat zip berisi output penting.

---

## 6. Notebook 01: Dataset A (E1–E5)

### 6.1 Dedup dan split

| Tahap | Hasil |
|---|---|
| Gambar mentah | 4.217 |
| Exact dedup (MD5) | 4.213. 4 gambar dibuang karena duplikat identik dengan label berbeda. |
| Near-duplicate (pHash 64 bit dari gambar cache, Hamming ≤ 4, digabung dengan union-find) | 845 pasangan, 800 gambar punya near-dup, **grup terbesar 93 gambar** |
| Buang grup near-dup yang labelnya konflik | 346 gambar di 46 grup dibuang → **3.867 gambar** |

Catatan penting: notebook mengeluarkan peringatan bahwa grup terbesar > 1% data, yang menandakan kemungkinan *chaining* (A mirip B, B mirip C, sehingga A dan C ikut satu grup walaupun berbeda). Threshold tidak diturunkan. Akibatnya sebagian dari 346 gambar yang dibuang mungkin sebenarnya gambar berbeda. Split ini tetap dipakai di semua notebook berikutnya supaya angka konsisten.

Split: `StratifiedGroupKFold` dua tahap (test 15%, lalu val 15% dari sisanya), `SPLIT_SEED = 42`. Ada assert bahwa tidak ada group atau MD5 yang menyeberang split.

| Kelas | Train | Val | Test |
|---|---|---|---|
| cataract | 678 | 133 | 123 |
| diabetic_retinopathy | 729 | 148 | 167 |
| glaucoma | 647 | 129 | 126 |
| normal | 708 | 139 | 140 |
| **Total** | **2.762** | **549** | **556** |

### 6.2 Eksperimen

| ID | Arsitektur | Mode | Aug | Class weight | LR |
|---|---|---|---|---|---|
| E1 | SimpleCNN (scratch) | full | ✓ | ✗ | 1e-3 |
| E2 | EfficientNet-B0 | frozen | ✓ | ✗ | 1e-3 (head saja) |
| E3 | EfficientNet-B0 | fine-tune | ✓ | ✗ | head 1e-3, backbone 1e-4 |
| E4 | EfficientNet-B0 | fine-tune | ✗ | ✗ | head 1e-3, backbone 1e-4 |
| E5 | EfficientNet-B0 | fine-tune | ✓ | ✓ | head 1e-3, backbone 1e-4 |

- **SimpleCNN**: 5 blok, masing-masing (Conv3×3-BN-ReLU) ×2 + MaxPool, channel 32-64-128-256-256, lalu global average pooling, dropout 0,3, Linear. 2,35 juta parameter. Sengaja tidak dibuat terlalu kecil supaya baseline-nya bermakna.
- **E2 frozen**: hanya 0,01 juta parameter (head) yang dilatih. BatchNorm backbone diset `eval()` supaya running stats tidak berubah.
- **E5 class weight**: bobot = N / (jumlah kelas × n_kelas) dari train set. Karena kelas di A hampir seimbang, bobotnya mendekati 1.

### 6.3 Hasil per seed

| Run | Best epoch | Val macro-F1 | Test acc | Test macro-F1 | Test AUC | Menit |
|---|---|---|---|---|---|---|
| E1 s42 | 27 | 0.8189 | 0.8543 | 0.8437 | 0.9662 | 5.0 |
| E1 s123 | 30 | 0.8377 | 0.8489 | 0.8387 | 0.9684 | 5.0 |
| E1 s2024 | 29 | 0.8168 | 0.8453 | 0.8351 | 0.9613 | 5.0 |
| E2 s42 | 21 | 0.8223 | 0.8597 | 0.8594 | 0.9684 | 3.7 |
| E2 s123 | 23 | 0.8296 | 0.8561 | 0.8564 | 0.9682 | 3.9 |
| E2 s2024 | 22 | 0.8305 | 0.8525 | 0.8522 | 0.9681 | 3.8 |
| E3 s42 | 19 | 0.9317 | 0.9388 | 0.9351 | 0.9914 | 4.5 |
| E3 s123 | 26 | 0.9370 | 0.9245 | 0.9195 | 0.9893 | 4.8 |
| **E3 s2024** | 16 | **0.9388** | 0.9388 | 0.9353 | 0.9907 | 3.7 |
| E4 s42 | 8 | 0.9293 | 0.9371 | 0.9326 | 0.9895 | 2.3 |
| E4 s123 | 12 | 0.9424 | 0.9299 | 0.9258 | 0.9915 | 2.9 |
| E4 s2024 | 9 | 0.9233 | 0.9317 | 0.9270 | 0.9890 | 2.4 |
| E5 s42 | 19 | 0.9299 | 0.9371 | 0.9335 | 0.9913 | 4.1 |
| E5 s123 | 17 | 0.9353 | 0.9299 | 0.9269 | 0.9892 | 3.8 |
| E5 s2024 | 16 | 0.9368 | 0.9406 | 0.9372 | 0.9911 | 3.7 |

E1 tidak pernah early stop (best epoch 27–30), jadi CNN scratch kemungkinan masih bisa naik dengan epoch lebih banyak. E4 (tanpa augmentation) berhenti paling cepat (best epoch 8–12), tanda overfit lebih cepat.

### 6.4 Metrik per kelas (rata-rata 3 seed, test A)

**Recall (sensitivity)**

| Eksperimen | cataract | DR | glaucoma | normal |
|---|---|---|---|---|
| E1 | 0.962 | 0.936 | **0.640** | 0.836 |
| E2 | 0.886 | 0.862 | 0.839 | 0.838 |
| E3 | 0.959 | 0.996 | 0.831 | 0.931 |
| E4 | 0.959 | 1.000 | 0.849 | 0.905 |
| E5 | 0.954 | 0.992 | 0.849 | 0.931 |

**Precision**

| Eksperimen | cataract | DR | glaucoma | normal |
|---|---|---|---|---|
| E1 | 0.839 | 0.981 | 0.740 | 0.800 |
| E2 | 0.940 | 0.977 | 0.736 | 0.788 |
| E3 | 0.947 | 0.990 | 0.932 | 0.863 |
| E4 | 0.954 | 0.998 | 0.884 | 0.883 |
| E5 | 0.964 | 0.988 | 0.920 | 0.867 |

**Specificity**

| Eksperimen | cataract | DR | glaucoma | normal |
|---|---|---|---|---|
| E1 | 0.948 | 0.992 | 0.933 | 0.929 |
| E2 | 0.984 | 0.991 | 0.912 | 0.924 |
| E3 | 0.985 | 0.996 | 0.982 | 0.950 |
| E4 | 0.987 | 0.999 | 0.967 | 0.959 |
| E5 | 0.990 | 0.995 | 0.978 | 0.952 |

**F1 per kelas**

| Eksperimen | cataract | DR | glaucoma | normal |
|---|---|---|---|---|
| E1 | 0.896 | 0.958 | 0.686 | 0.817 |
| E2 | 0.912 | 0.916 | 0.784 | 0.812 |
| E3 | 0.953 | 0.993 | 0.878 | 0.896 |
| E4 | 0.957 | 0.999 | 0.865 | 0.893 |
| E5 | 0.959 | 0.990 | 0.883 | 0.898 |

Glaucoma adalah kelas paling sulit di semua eksperimen. DR hampir sempurna di model fine-tune, yang juga konsisten dengan dugaan shortcut (semua DR 512×512 jpeg).

### 6.5 Error dan Grad-CAM (E3 s2024)

Confusion matrix test (baris = label asli, kolom = prediksi, urutan cataract, DR, glaucoma, normal):

```
cataract  [117,   0,   2,   4]
DR        [  0, 167,   0,   0]
glaucoma  [  2,   2, 107,  15]
normal    [  3,   1,   5, 131]
```

Pasangan salah klasifikasi terbanyak: glaucoma → normal (15), normal → glaucoma (5), cataract → normal (4), normal → cataract (3).

Porsi atensi Grad-CAM di luar area fundus (layer `features[-1]`):

| Kelas | Mean | Median | Maks |
|---|---|---|---|
| cataract | 0.125 | 0.095 | 0.338 |
| diabetic_retinopathy | 0.117 | 0.070 | 0.511 |
| glaucoma | 0.068 | 0.051 | 0.590 |
| normal | 0.078 | 0.067 | 0.489 |

Rata-ratanya rendah, tapi ada kasus individu dengan atensi luar fundus sampai 50–59%.

### 6.6 Kesimpulan dan model yang diekspor

- Fine-tune penuh (E3) jauh di atas scratch (E1) dan frozen (E2). Augmentation (E4) dan class weight (E5) tidak mengubah hasil secara berarti (selisih di dalam std).
- E3 dipakai sebagai setting standar notebook 03–05.
- Model yang diekspor: eksperimen dengan rata-rata val macro-F1 tertinggi (E3), lalu seed dengan val tertinggi di eksperimen itu (s2024, 0.9388) → `app/models/01/best_model_for_app.pt`. Checkpoint berisi `arch`, `mode`, `exp`, `tag`, `state_dict`, `classes`, `cache_size`, `img_size`, `mean`, `std`, `crop_threshold`, `val_macro_f1`, `test_macro_f1`.

Figure: `learning_curves.png`, `cm_E3_effb0_ft_s2024.png`, `gradcam_correct.png`, `gradcam_errors.png`, `near_duplicate_examples.png`.

---

## 7. Notebook 02: Persiapan data A + B + C

### 7.1 Input di Kaggle

- Dataset A (Kaggle publik), gambar MuReD dan CSV label MuReD (dua private dataset terpisah), Faridpur 3 kelas (private dataset).
- Model notebook 01 di-upload sebagai **Kaggle Model** (`best-model-01-finpro-dl`), `splits.csv` notebook 01 sebagai private dataset (`splits-csv-01-finpro-dl`).
- Path tiap input bisa diisi manual di CONFIG, dan kalau salah, notebook mencari otomatis berdasarkan potongan nama folder.

### 7.2 Site A memakai split notebook 01 persis

Baris A dicocokkan ke `splits.csv` notebook 01 lewat MD5 + label. Hasilnya 3.867 / 3.867 baris ketemu, dan split A sama persis dengan notebook 01. Ini supaya hasil notebook 01 tetap valid sebagai single-site A.

### 7.3 Dedup lintas site

Cache dibuat untuk 8.715 gambar (A 4.217 mentah, B 966, C 3.882), ±408 detik.

**Exact (MD5):**
- C: 3 duplikat identik dibuang.
- C: **350 gambar dibuang karena duplikat identik yang labelnya berbeda kelas** (noise label dari sumber).
- A dan B: tidak ada.

**Near-duplicate:**
- Kandidat: pHash Hamming ≤ 4 **atau** jarak piksel thumbnail 16×16 RMSE < 15 (skala 0–255).
- Verifikasi: korelasi pola pembuluh darah ≥ 0.92 **dan** MAE piksel 64×64 < 25. Pola pembuluh = high-pass grayscale 64×64 (gambar dikurangi Gaussian blur radius 3), tepi fundus dibuang dengan mask yang di-erode.
- Kenapa tidak pHash atau MAE saja: fundus yang berbeda tapi mirip warna dan tata letak bisa punya MAE kecil (0,9% pasangan berbeda punya MAE < 8), dan pHash tidak stabil untuk gambar minim tekstur. Pola pembuluh unik per mata.
- Kalibrasi threshold di 180 gambar asli C (±16 ribu pasangan): pasangan yang benar-benar berbeda punya korelasi maksimal 0.84 (p99 0.63). Duplikat simulasi (resize, JPEG q60, geser kecerahan) punya korelasi ≥ 0.96. Duplikat yang di-crop atau digeser ±5% tidak tertangkap (keterbatasan semua metode berbasis piksel).
- Hasil: 316.103 kandidat, **260 pasangan terverifikasi**, 315.843 ditolak.
- C: 15 gambar dibuang karena near-dup dengan label konflik. Near-dup lintas site: **tidak ada**.
- Grup near-dup terbesar di B/C: 3 gambar.

**Riwayat:** versi pertama dedup terlalu agresif dan membuat C tinggal 999 dari 3.882 gambar. Penyebabnya kriteria near-dup yang terlalu longgar: fundus berbeda yang mirip warna dan tata letaknya ikut dianggap duplikat. Threshold lalu dikalibrasi ulang di gambar asli dan verifikasi pola pembuluh ditambahkan, menghasilkan angka di atas.

| Site | Sebelum | Sesudah |
|---|---|---|
| A | 3.867 | 3.867 |
| B | 966 | 966 |
| C | 3.882 | 3.514 |

### 7.4 Audit kebocoran split A

Metode near-dup notebook 02 (yang lebih ketat dari pHash notebook 01) menemukan **23 pasangan near-duplicate yang menyeberang split di A**: test/train 12, train/val 10, test/val 1. Artinya **9 dari 556 gambar test A (1,6%) punya kembaran di train atau val**. Split A **tidak diubah** (supaya konsisten dengan notebook 01), dan angka ini dicatat sebagai keterbatasan. Karena near-dup hasil crop/geser tidak terdeteksi, 1,6% adalah batas bawah.

### 7.5 Skor noise

Skor noise = rata-rata selisih absolut gambar grayscale dengan versi median filter 3×3, hanya di area fundus.

| Site | Median | p99 | Maks |
|---|---|---|---|
| A | 0.58 | 1.51 | **5.67** |
| B | 0.69 | 1.17 | 1.56 |
| C | 0.78 | 1.42 | 2.09 |

Nilai maksimum A jauh di atas site lain, mendukung dugaan bahwa A berisi gambar yang sudah di-augmentasi dengan noise. Gambar paling noisy per site ada di `noisiest_images_per_site.png`.

### 7.6 Split B dan C

Per site, data diurutkan berdasarkan path, lalu `StratifiedGroupKFold` dua tahap seperti notebook 01 (`SPLIT_SEED = 42`). Ada assert minimal 8 grup per kelas dan assert tidak ada group/MD5 yang menyeberang split.

| Site | Kelas | Train | Val | Test | Total |
|---|---|---|---|---|---|
| A | cataract | 678 | 133 | 123 | 934 |
| A | diabetic_retinopathy | 729 | 148 | 167 | 1.044 |
| A | glaucoma | 647 | 129 | 126 | 902 |
| A | normal | 708 | 139 | 140 | 987 |
| B | diabetic_retinopathy | 253 | 50 | 54 | 357 |
| B | glaucoma | 94 | 12 | **13** | 119 |
| B | normal | 343 | 76 | 71 | 490 |
| C | diabetic_retinopathy | 1.074 | 213 | 212 | 1.499 |
| C | glaucoma | 832 | 163 | 171 | 1.166 |
| C | normal | 609 | 120 | 120 | 849 |
| | **Total** | **5.967** | **1.183** | **1.197** | **8.347** |

Proporsi kelas per site:

| Site | cataract | DR | glaucoma | normal |
|---|---|---|---|---|
| A | 0.242 | 0.270 | 0.233 | 0.255 |
| B | 0 | 0.370 | 0.123 | 0.507 |
| C | 0 | 0.427 | 0.332 | 0.242 |

Kolom di `splits_ABC.csv`: `site, path, label, y, md5, group, split, src_split, w, h, noise_score`.

### 7.7 Zero-shot model A ke B dan C

Model E3 s2024 dari notebook 01 dites langsung di test set ketiga site.

| | A | B | C |
|---|---|---|---|
| n test | 556 | 138 | 503 |
| Accuracy | 0.939 | 0.399 | 0.328 |
| Macro-F1 (kelas yang ada) | 0.935 | **0.294** | **0.267** |
| Recall cataract | 0.951 | – | – |
| Recall DR | 1.000 | 0.889 | 0.590 |
| Recall glaucoma | 0.849 | 0.154 | 0.205 |
| Recall normal | 0.936 | 0.070 | 0.042 |
| Porsi prediksi cataract | 0.219 | 0.007 | 0.121 |
| Porsi prediksi DR | 0.306 | **0.877** | 0.696 |
| Porsi prediksi glaucoma | 0.205 | 0.043 | 0.151 |
| Porsi prediksi normal | 0.270 | 0.072 | 0.032 |

Model A memprediksi sebagian besar gambar B dan C sebagai DR. Pengecekan reproduksi: macro-F1 test A di notebook 02 = 0.9353, sama dengan notebook 01, jadi preprocessing di dua notebook konsisten.

Figure: `class_distribution_per_site.png`, `samples_per_site.png`, `near_dup_rejected_examples.png`, `noisiest_images_per_site.png`, `zero_shot_confusion_matrices.png`.

---

## 8. Notebook 03: Single-site vs pooled

### 8.1 Setting

- Setting E3 (bagian 5.3), 4 setting × 3 seed = 12 run. Input: `splits_ABC.csv` (di-upload sebagai private dataset `02-finpro-dl-splits-abc`). Cache 8.347 gambar ±411 detik.
- Single-site: dilatih dengan train satu site, checkpoint dipilih dari val site itu sendiri.
- Pooled: train A+B+C digabung (5.967 gambar), checkpoint dipilih dari **rata-rata val macro-F1 per site** (supaya site kecil tidak tenggelam).
- Setiap model dites di test A, B, dan C. Macro-F1 dihitung atas kelas yang ada di site itu (A: 4 kelas, B dan C: 3 kelas). Juga dihitung macro-F1 test gabungan (semua test digabung).

### 8.2 Hasil per seed

| Run | n train | Best epoch / selesai | Val | Test A | Test B | Test C | Rata-rata per site | Menit |
|---|---|---|---|---|---|---|---|---|
| single_A s42 | 2.762 | 20 / 27 | 0.932 | 0.932 | 0.304 | 0.361 | 0.532 | 4.9 |
| single_A s123 | 2.762 | 28 / 30 | 0.939 | 0.922 | 0.361 | 0.359 | 0.547 | 4.8 |
| single_A s2024 | 2.762 | 16 / 23 | 0.939 | 0.932 | 0.260 | 0.269 | 0.487 | 3.6 |
| single_B s42 | 690 | 3 / 10 | 0.832 | 0.192 | 0.721 | 0.551 | 0.488 | 0.6 |
| single_B s123 | 690 | 5 / 12 | 0.853 | 0.253 | 0.757 | 0.571 | 0.527 | 0.5 |
| single_B s2024 | 690 | 8 / 15 | 0.875 | 0.241 | 0.774 | 0.620 | 0.545 | 0.7 |
| single_C s42 | 2.515 | 14 / 21 | 0.935 | 0.213 | 0.542 | 0.933 | 0.563 | 3.2 |
| single_C s123 | 2.515 | 15 / 22 | 0.935 | 0.203 | 0.500 | 0.937 | 0.546 | 3.1 |
| single_C s2024 | 2.515 | 4 / 11 | 0.915 | 0.173 | 0.416 | 0.906 | 0.498 | 1.6 |
| pooled s42 | 5.967 | 9 / 16 | 0.906 | 0.913 | 0.848 | 0.901 | 0.887 | 5.5 |
| **pooled s123** | 5.967 | 24 / 30 | 0.908 | 0.925 | 0.850 | 0.928 | **0.901** | 10.3 |
| pooled s2024 | 5.967 | 9 / 16 | 0.905 | 0.898 | 0.843 | 0.913 | 0.885 | 5.5 |

Single_B mencapai val terbaik di epoch 3–8: data kecil (690 gambar) cepat overfit.

### 8.3 Ringkasan (mean ± std)

| Training | Test A | Test B | Test C | Rata-rata per site | Test gabungan |
|---|---|---|---|---|---|
| single_A | 0.929 ± 0.006 | 0.308 ± 0.051 | 0.330 ± 0.053 | 0.522 ± 0.032 | 0.649 ± 0.016 |
| single_B | 0.229 ± 0.032 | 0.751 ± 0.027 | 0.581 ± 0.036 | 0.520 ± 0.029 | 0.375 ± 0.027 |
| single_C | 0.196 ± 0.021 | 0.486 ± 0.064 | 0.925 ± 0.017 | 0.536 ± 0.034 | 0.449 ± 0.019 |
| pooled | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | 0.891 ± 0.009 | 0.914 ± 0.012 |

ROC-AUC one-vs-rest:

| Training | A | B | C |
|---|---|---|---|
| single_A | 0.990 ± 0.001 | 0.534 ± 0.044 | 0.597 ± 0.038 |
| single_B | 0.623 ± 0.029 | 0.922 ± 0.009 | 0.907 ± 0.021 |
| single_C | 0.562 ± 0.006 | 0.904 ± 0.014 | 0.990 ± 0.003 |
| pooled | 0.986 ± 0.001 | 0.949 ± 0.011 | 0.987 ± 0.002 |

AUC lintas site antara B dan C (0.90–0.91) jauh lebih tinggi dari AUC A ke B/C (0.53–0.62). B dan C lebih mirip satu sama lain dibanding dengan A.

Recall per kelas per site (rata-rata 3 seed):

| Training | A cat | A DR | A gla | A nor | B DR | B gla | B nor | C DR | C gla | C nor |
|---|---|---|---|---|---|---|---|---|---|---|
| single_A | 0.959 | 0.996 | 0.836 | 0.919 | 0.895 | 0.205 | 0.061 | 0.612 | 0.320 | 0.064 |
| single_B | 0.030 | 0.136 | 0.185 | 0.812 | 0.840 | 0.410 | 0.930 | 0.814 | 0.168 | 0.997 |
| single_C | 0.000 | 0.098 | 0.810 | 0.200 | 0.821 | 1.000 | 0.192 | 0.981 | 0.910 | 0.886 |
| pooled | 0.954 | 0.970 | 0.807 | 0.917 | 0.833 | 0.692 | 0.948 | 0.983 | 0.838 | 0.939 |

### 8.4 Analisis cataract

| Training | Recall cataract (test A) | Salah prediksi cataract di B | Salah prediksi cataract di C |
|---|---|---|---|
| single_A | 0.959 ± 0.008 | 0.007 ± 0.007 | 0.114 ± 0.006 |
| single_B | 0.030 ± 0.021 | 0 | 0 |
| single_C | 0 | 0 | 0 |
| pooled | 0.954 ± 0.005 | 0 | 0 |

Single_A memprediksi 11,4% gambar C sebagai cataract (padahal C tidak punya cataract). Pooled tidak melakukannya sama sekali.

### 8.5 Model yang diekspor

`pooled_s123` → `app/models/03/best_model_for_app.pt` (dipakai app). Val score 0.9076, test rata-rata per site 0.901, test gabungan 0.925.

Figure: `learning_curves.png`, `cross_site_macro_f1_heatmap.png`, `cm_pooled_per_site.png`.

---

## 9. Notebook 04: Federated Learning (FedAvg dan FedProx)

### 9.1 Implementasi

Client = site A, B, C (train 2.762 / 690 / 2.515 gambar). Disimulasikan berurutan di satu GPU.

Per round:
1. Untuk tiap client: load state global → `model.train()` → **optimizer AdamW dibuat baru** (state Adam di-reset tiap round) dengan LR = LR dasar × `lr_scale(r)` → training `LOCAL_EPOCHS = 1` di data client.
2. `lr_scale(r) = 0.5 × (1 + cos(π (r − 1) / ROUNDS))`, cosine per round yang setara dengan CosineAnnealingLR per epoch di notebook 03.
3. FedProx: loss ditambah `0.5 × μ × Σ ‖w − w_global‖²` atas semua parameter, μ = 0.01. FedAvg = μ 0.
4. Agregasi: rata-rata berbobot jumlah data train tiap client untuk **semua tensor floating point di `state_dict`**, termasuk running mean/var BatchNorm. Tensor integer (`num_batches_tracked`) diambil dari client pertama.
5. Evaluasi model global di val tiap site. Skor = rata-rata val macro-F1 per site. Checkpoint disimpan kalau skor naik. Early stopping patience 7 round.

Budget: 30 round × 1 epoch lokal = 30 kali lihat tiap gambar, setara pooled 30 epoch.

Biaya komunikasi dihitung sebagai ukuran model × 2 (kirim global dan terima lokal) × 3 client × jumlah round: ±97 MB per round, ±2,9 GB untuk 30 round.

### 9.2 Hasil per seed

| Run | Best round / selesai | Val | Test A | Test B | Test C | Rata-rata per site | Menit | Komunikasi |
|---|---|---|---|---|---|---|---|---|
| fedavg s42 | 25 / 30 | 0.818 | 0.862 | 0.572 | 0.845 | 0.760 | 11.8 | 2.919 MB |
| fedavg s123 | 9 / 16 | 0.786 | 0.777 | 0.686 | 0.798 | 0.754 | 5.8 | 1.557 MB |
| **fedavg s2024** | 27 / 30 | 0.827 | 0.856 | 0.610 | 0.833 | 0.766 | 11.0 | 2.919 MB |
| fedprox s42 | 24 / 30 | 0.813 | 0.861 | 0.594 | 0.842 | 0.766 | 13.5 | 2.919 MB |
| fedprox s123 | 9 / 16 | 0.786 | 0.778 | 0.692 | 0.803 | 0.758 | 7.2 | 1.557 MB |
| fedprox s2024 | 22 / 29 | 0.822 | 0.852 | 0.643 | 0.808 | 0.767 | 13.0 | 2.822 MB |

Seed 123 berhenti dini di round 16 (best round 9) di FedAvg maupun FedProx, dan A-nya jauh lebih rendah. 4 dari 6 run mencapai val terbaik di round 22–27 dari 30. Ini yang memicu notebook 05.

### 9.3 Ringkasan

| Training | Test A | Test B | Test C | Rata-rata per site | Test gabungan |
|---|---|---|---|---|---|
| FedAvg | 0.832 ± 0.048 | 0.623 ± 0.058 | 0.825 ± 0.024 | 0.760 ± 0.006 | 0.822 ± 0.020 |
| FedProx | 0.830 ± 0.046 | 0.643 ± 0.049 | 0.818 ± 0.021 | 0.764 ± 0.005 | 0.821 ± 0.018 |

ROC-AUC: FedAvg A 0.967 ± 0.014, B 0.874 ± 0.007, C 0.977 ± 0.003. FedProx A 0.967 ± 0.014, B 0.881 ± 0.004, C 0.975 ± 0.002.

Recall per kelas:

| Training | A cat | A DR | A gla | A nor | B DR | B gla | B nor | C DR | C gla | C nor |
|---|---|---|---|---|---|---|---|---|---|---|
| FedAvg | 0.867 | 0.776 | 0.870 | 0.819 | 0.883 | 0.718 | **0.474** | 0.945 | 0.614 | 0.972 |
| FedProx | 0.873 | 0.766 | 0.870 | 0.817 | 0.883 | 0.769 | **0.493** | 0.945 | 0.591 | 0.981 |

Cataract: recall di test A FedAvg 0.867 ± 0.017, FedProx 0.873 ± 0.012 (pooled 0.954). Salah prediksi cataract di C ±0,7–0,8%.

### 9.4 Gap closed: versi awal salah, lalu dikoreksi

Versi pertama di notebook menghitung gap closed **per site**: (FL − single_X) / (pooled − single_X). Hasilnya aneh: FedAvg A 591%, B −132%, C 885% (rata-rata 448%). Penyebabnya: di A dan C, pooled ≈ single-site, sehingga penyebutnya hampir nol dan rasionya meledak.

Koreksi (`gap_closed_corrected.csv`): gap closed dihitung pada **rata-rata macro-F1 per site**. Lower bound = rata-rata tiga model single-site = 0.5259, upper bound = pooled = 0.8910.
- FedAvg: (0.7598 − 0.5259) / (0.8910 − 0.5259) = **64.1%**
- FedProx: **65.1%**

Versi per site hanya dihitung kalau pooled − single_X > 0.02, jadi hanya B yang punya nilai (FedAvg −132%, FedProx −111%). Artinya untuk site B, FL lebih buruk dari training sendiri (FL − single_B: FedAvg −0.128, FedProx −0.108).

### 9.5 Model yang diekspor

`fedavg_s2024` → `app/models/04/best_model_for_app.pt` (tidak dipakai di app).

Figure: `learning_curves.png`, `cross_site_macro_f1_heatmap.png`, `cm_best_fl_per_site.png`, `all_settings_mean_per_site.png`.

---

## 10. Eksperimen tambahan dan analisis: notebook 05, 05b, 06, 07, 07b, 07c

### 10.1 Motivasi dan setting

Pertanyaan: apakah FL di notebook 04 hanya belum konvergen (4 dari 6 run mencapai val terbaik di round 22–27)?

Setting `fedavg_long` sama dengan FedAvg notebook 04, kecuali:

| Parameter | Notebook 04 | Notebook 05 |
|---|---|---|
| Round maksimal | 30 | 100 |
| Cosine LR | sepanjang 30 round | sepanjang 100 round |
| Patience | 7 round | 10 round |
| **Local epoch** | **1** | **2** |

> **Riwayat run:** notebook 05 dijalankan dua kali. Run pertama memakai 1 epoch lokal (hanya jumlah round yang berubah dari notebook 04) dan berhenti sendiri lewat early stopping, sama seperti sebagian run di notebook 04 (seed 123 berhenti di round 16). Karena itu epoch lokal dinaikkan ke 2 (`LOCAL_EPOCHS = 2`) untuk melihat apakah skor terbaiknya masih bisa naik. Hasil di `outputs/05_fl_convergence/` (zip `20261215_0754`) adalah run kedua: config notebook berisi `LOCAL_EPOCHS = 2`, dan log-nya konsisten (±40 detik per round vs ±22 detik di notebook 04). Hasil run pertama tidak disimpan. Karena notebook 05 hanya eksperimen tambahan, hasilnya dilaporkan apa adanya, dengan catatan bahwa dua hal berubah sekaligus: jumlah round dan jumlah epoch lokal.

### 10.2 Hasil

| Seed | Best round / selesai | Best val | Val di round 30 | Best val s.d. round 30 | Kenaikan val setelah round 30 | Test A | Test B | Test C | Rata-rata per site | Menit | Komunikasi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 35 / 45 | 0.8279 | 0.8054 | 0.8151 | +0.0128 | 0.892 | 0.683 | 0.850 | 0.808 | 30.7 | 4.379 MB |
| 123 | 29 / 39 | 0.8219 | 0.7996 | 0.8219 | 0 | 0.864 | 0.669 | 0.832 | 0.788 | 25.7 | 3.795 MB |
| 2024 | 18 / 28 | 0.8094 | – | 0.8094 | 0 | 0.820 | 0.629 | 0.854 | 0.767 | 18.3 | 2.725 MB |

Ringkasan: Test A 0.858 ± 0.036, B 0.660 ± 0.028, C 0.845 ± 0.012, rata-rata per site **0.788 ± 0.020**, test gabungan 0.840 ± 0.019. AUC A 0.973, B 0.887, C 0.977. Gap closed **71.7%**.

Recall per kelas: A cataract 0.881, DR 0.868, glaucoma 0.910, normal 0.779. B DR 0.870, glaucoma 0.821, **normal 0.507**. C DR 0.945, glaucoma 0.657, normal 0.981. Salah prediksi cataract di C 0,9%.

### 10.3 Uji perbedaan dengan FedAvg 30 round

Paired per seed (rata-rata macro-F1 per site):

| Seed | FedAvg 04 | FedAvg 05 | Selisih |
|---|---|---|---|
| 42 | 0.7595 | 0.8081 | +0.0485 |
| 123 | 0.7535 | 0.7883 | +0.0347 |
| 2024 | 0.7663 | 0.7673 | +0.0009 |

Rata-rata selisih +0.028. Paired t-test: t = 1.98, df = 2, **p = 0.19** (tidak signifikan). Dengan n = 3, power uji ini rendah, jadi "tidak signifikan" bukan bukti bahwa efeknya nol.

### 10.4 Interpretasi

- Val sudah plateau di ±0.80–0.82 sejak ±round 20. Hanya 1 dari 3 seed yang val-nya naik setelah round 30.
- Sebagian kenaikan berasal dari seed 123 yang di notebook 04 berhenti terlalu dini (round 16).
- Walaupun training jauh lebih panjang (round lebih banyak dan epoch lokal 2×), sisa gap ke pooled tetap ±0.10. Ini mendukung kesimpulan bahwa gap terutama disebabkan heterogenitas data antar site (non-IID), terutama site B (recall normal B ±0.51, banyak normal B diprediksi DR atau glaucoma).
- Karena local epoch juga naik ke 2, efek "lebih banyak round" tidak bisa dipisahkan dari efek "lebih banyak epoch lokal". Epoch lokal lebih besar juga bisa menambah client drift di data non-IID.
- Budget training notebook 05 jauh di atas pooled (hingga 45 round × 2 epoch), jadi hasilnya dilaporkan sebagai eksperimen tambahan (*upper estimate* FedAvg). Hasil utama FL tetap notebook 04.

### 10.5 Penggabungan hasil di luar Kaggle

Di Kaggle, output notebook 04 tidak ter-attach ke notebook 05 (`Hasil notebook 04: None`), jadi tabel otomatis di notebook hanya berisi single-site, pooled, dan `fedavg_long`. Tabel gabungan semua setting (`summary_all_settings_incl_04.csv`) dan grafik `all_settings_incl_04.png` dibuat ulang di luar Kaggle dari CSV notebook 03, 04, dan 05, dengan label sumbu yang lebih jelas. File `all_settings_with_long_fl.png` adalah versi dari notebook (tanpa FedAvg/FedProx 30 round).

Figure: `convergence_val_curves.png`, `learning_curves.png`, `cross_site_macro_f1_heatmap.png`, `cm_best_fl_long_per_site.png`, `all_settings_with_long_fl.png`, `all_settings_incl_04.png`.

### 10.6 Notebook 05b: FedAvg dengan 10 epoch lokal

**Motivasi.** Run notebook 05 (2 epoch lokal) berhenti lewat early stopping paling lambat di round 45. Notebook 05b dijalankan untuk melihat apakah skor FedAvg masih bisa naik kalau tiap client training lebih lama per round. Ini eksperimen tambahan, hasil notebook 05 tidak ditimpa.

**Setting.** `notebooks/05b_fl_convergence_ep10.ipynb` identik dengan notebook 05 kecuali `LOCAL_EPOCHS = 10` dan `ROUNDS = 75` (cosine LR sepanjang 75 round). Patience tetap 10 round, 3 seed. Zip output dari Kaggle masih bernama `05_fl_convergence_20261220_1507.zip` karena `ZIP_PREFIX` tidak diganti. Di repo isinya disimpan di `outputs/05b_fl_convergence_ep10/`.

Sebelum dijalankan, waktunya diperkirakan ±3 menit per round (±18 detik per epoch lokal untuk A+B+C, ditambah ±4 detik validasi). Realisasinya ±3,2 menit per round.

**Hasil per seed**

| Seed | Best round / selesai | Best val | Val di round 30 | Kenaikan val setelah round 30 | Test A | Test B | Test C | Rata-rata per site | Test gabungan | Menit | Komunikasi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 21 / 31 | 0.8276 | 0.8160 | 0 | 0.879 | 0.687 | 0.840 | 0.802 | 0.851 | 98.7 | 3.017 MB |
| 123 | 39 / 49 | 0.8400 | 0.8159 | +0.019 | 0.896 | 0.658 | 0.874 | 0.809 | 0.873 | 154.5 | 4.768 MB |
| 2024 | 22 / 32 | 0.8161 | 0.8144 | 0 | 0.876 | 0.678 | 0.850 | 0.801 | 0.861 | 101.6 | 3.114 MB |

**Ringkasan:** Test A 0.883 ± 0.011, B 0.674 ± 0.015, C 0.855 ± 0.017, rata-rata per site **0.804 ± 0.004**, test gabungan 0.862 ± 0.011. ROC-AUC A 0.982, B 0.895, C 0.979. Gap closed **76.2%**.

Recall per kelas: A cataract 0.913, DR 0.904, glaucoma 0.902, normal 0.814. B DR 0.870, glaucoma 0.795, **normal 0.559**. C DR 0.964, glaucoma 0.676, normal 0.967. Recall cataract di test A 0.913 ± 0.012 (pooled 0.954), salah prediksi cataract di C 0,7%.

**Perbandingan semua varian FedAvg**

| Training | Epoch lokal | Round (selesai) | Test A | Test B | Test C | Rata-rata per site | Gap closed |
|---|---|---|---|---|---|---|---|
| FedAvg (04) | 1 | 16–30 | 0.832 ± 0.048 | 0.623 ± 0.058 | 0.825 ± 0.024 | 0.760 ± 0.006 | 64.1% |
| FedAvg konvergen (05) | 2 | 28–45 | 0.858 ± 0.036 | 0.660 ± 0.028 | 0.845 ± 0.012 | 0.788 ± 0.020 | 71.7% |
| FedAvg konvergen (05b) | 10 | 31–49 | 0.883 ± 0.011 | 0.674 ± 0.015 | 0.855 ± 0.017 | 0.804 ± 0.004 | 76.2% |
| Pooled (03) | – | 16–30 epoch | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | 0.891 ± 0.009 | 100% |

Paired per seed (rata-rata macro-F1 per site):

| Pembanding | Selisih per seed (42, 123, 2024) | Rata-rata | p (paired t-test, df 2) |
|---|---|---|---|
| 05b vs 04 | +0.043, +0.056, +0.035 | **+0.044** | 0.018 |
| 05b vs 05 | −0.006, +0.021, +0.034 | +0.016 | 0.30 |
| 05b vs pooled | −0.085, −0.092, −0.083 | −0.087 | < 0.001 |

Per site, 05b vs 04: A +0.052 (p = 0.26), B +0.052 (p = 0.35), C +0.030 (p = 0.34). Per site tidak ada yang signifikan, karena variasi antar seed di notebook 04 besar (terutama seed 123).

**Interpretasi**
- 10 epoch lokal memberi skor FL tertinggi sejauh ini dan variasi antar seed paling kecil (std 0.004).
- Val ketiga seed sudah ±0.815 di round 30, dan hanya seed 123 yang masih naik setelahnya. Jadi tambahan round di atas 30 hampir tidak berperan; kenaikannya datang dari training lokal yang lebih panjang per round.
- Client drift yang sempat dikhawatirkan (10 epoch lokal di data non-IID, terutama site B yang hanya 690 gambar) tidak terlihat di metrik test: B justru naik dari 0.623 (04) dan 0.660 (05) ke 0.674.
- Gap ke pooled tetap ±0.09 dan konsisten di 3 seed. B masih di bawah single-site B (0.751), dan recall normal B baru 0.56. Lebih banyak komputasi lokal membantu, tapi heterogenitas data antar site tetap jadi batas utama.
- Kehati-hatian: n = 3, p = 0.018 tanpa koreksi multiple comparison, dan setting 05/05b dipilih setelah melihat hasil sebelumnya. Budget-nya jauh di atas pooled (310–490 kali lihat data per client, pooled 30 epoch), dengan total ±5,9 jam GPU dan komunikasi 3,0–4,8 GB per run. Hasilnya dilaporkan sebagai eksplorasi. Hasil utama FL tetap notebook 04 (budget setara pooled).

**Tabel dan grafik gabungan.** Notebook 05b juga tidak meng-attach output notebook 04, jadi tabel `summary_all_settings_incl_04_05.csv` (single-site, pooled, FedAvg/FedProx 30 round, FedAvg 2 epoch lokal, FedAvg 10 epoch lokal) dan grafik `all_settings_incl_04_05.png` dibuat di luar Kaggle dari `all_runs.csv` notebook 03, 04, 05, dan 05b. Di grafik, batang 10 epoch lokal diberi arsiran supaya bisa dibedakan dari batang 2 epoch lokal tanpa bergantung pada warna.

Figure: `convergence_val_curves.png`, `learning_curves.png`, `cross_site_macro_f1_heatmap.png`, `cm_best_fl_long_per_site.png`, `all_settings_with_long_fl.png`, `all_settings_incl_04_05.png`.

---

### 10.7 Notebook 06: Training analysis (run tambahan untuk bagian 12 form)

**Kenapa dibuat.** Form submit final project (versi terbaru) bagian 12 mewajibkan training loss, validation loss, training metric, dan validation metric. Notebook 01 tidak merekam metrik train, notebook 03–05 tidak merekam val loss maupun metrik train. Nilai per epoch tidak bisa direkonstruksi dari checkpoint, jadi semua setting dilatih ulang dengan **1 seed (42)** dan konfigurasi identik.

**Yang dicatat per epoch (per round untuk FedAvg):** train loss/acc/F1 dua versi (running saat training dengan augmentation, dan evaluasi ulang seluruh train set mode eval), val loss/acc/F1 gabungan dan per site, val score (kriteria checkpoint), grad norm rata-rata dan maksimum (setelah unscale AMP), step yang dilewati AMP, learning rate, puncak memori GPU, RAM proses utama dan termasuk worker DataLoader. Val loss dihitung tanpa class weight supaya bisa dibandingkan antar eksperimen.

**Lingkungan:** Kaggle, Tesla T4 (14,9 GB), 4 CPU, RAM 32 GB, torch 2.11.0+cu130, batch 32, AMP fp16, 2 worker. Total ±74 menit training.

| Setting | Best / selesai | Train F1 (eval) | Val F1 | Val loss naik dari minimum | Indikasi | Menit | GPU peak (MB) |
|---|---|---|---|---|---|---|---|
| E1 CNN scratch | 28 / 30 | 0.821 | 0.801 | +2% | underfitting, tidak stabil | 7.0 | 1.338 |
| E2 EffNet-B0 frozen | 21 / 28 | 0.855 | 0.822 | +2% | - | 5.9 | 344 |
| E3 EffNet-B0 fine-tune | 28 / 30 | 1.000 | 0.933 | +10% | - (batas) | 7.4 | 1.466 |
| E4 tanpa augmentation | 8 / 15 | 1.000 | 0.929 | **+41%** | overfitting | 3.4 | 1.460 |
| E5 + class weight | 19 / 26 | 1.000 | 0.928 | +17% | overfitting | 6.1 | 1.461 |
| Single-site B | 3 / 10 | 0.851 | 0.832 | +28% | overfitting | 0.8 | 1.463 |
| Single-site C | 21 / 28 | 0.998 | 0.936 | +26% | overfitting | 6.2 | 1.463 |
| Pooled | 9 / 16 | 0.977 | 0.908 | +16% | overfitting | 8.4 | 1.465 |
| FedAvg (per round) | 25 / 30 | 0.916 | 0.856 | +2% | - | 15.6 | 1.508 |

- Val F1 tetap stabil walaupun val loss naik: model makin yakin (confidence makin ekstrem) tanpa makin sering salah. Ini pola overfitting di sisi kalibrasi, bukan di akurasi.
- E3 vs E4: tanpa augmentation, val loss naik 41% setelah epoch 2 dan early stop di epoch 15. Dengan augmentation kenaikannya ±10%.
- E1 scratch belum konvergen di epoch 30, dan loss train (eval) serta val melonjak di epoch 3–4. Train loss running tidak ikut melonjak, jadi lonjakan muncul di mode eval (running statistics BatchNorm), bukan dari proses training.
- FedAvg masih naik pelan sampai round ±25 dan tidak overfit (val loss hampir tidak naik). Gap train vs val tetap ±0.06.
- Single-site A identik dengan E3 (konfigurasi, data, dan seed sama), jadi hasilnya sama persis.
- Gradien tidak meledak (norma maksimal ±23). Step yang dilewati AMP GradScaler (1–3 per run, 111 di FedAvg) adalah perilaku normal mixed precision. Di FL jumlahnya tinggi karena GradScaler dibuat ulang tiap round per client; ini juga terjadi di notebook 04 (±2% step, ±4,5% untuk site B).
- Angka test 1 seed ini dekat dengan run lama seed 42 (selisih ≤ 0.02). Hasil utama tetap 3 seed di notebook 01, 03, 04.
- Di log notebook, baris FedAvg tertulis `ep01`, `ep02`, dst. Itu nomor **round** (label log dipakai bersama semua setting). Kolom `epoch` di `history_fedavg_s42.csv` juga berarti round.

**Catatan pengukuran.** `gpu_peak_alloc_mb` adalah alokasi tensor PyTorch, `gpu_peak_reserved_mb` termasuk cache allocator (lebih dekat dengan `nvidia-smi`, ±1,6–1,7 GB untuk EfficientNet-B0). RAM proses utama naik dari ±2,2 GB ke ±3,7 GB sepanjang notebook karena semua run berjalan di satu proses, jadi bukan RAM per run yang terisolasi. RAM "termasuk worker" (sampai ±21,9 GB di FedAvg dengan 3 loader) menjumlahkan RSS tiap proses worker yang sebagian memorinya dipakai bersama, jadi itu batas atas, bukan pemakaian nyata.

**Koreksi tabel indikasi.** Aturan otomatis di notebook (`training_behavior.csv`) menandai semua run dengan "gradien besar/non-finite" karena menghitung step yang dilewati AMP sebagai masalah. Tabel `training_behavior_corrected.csv` dibuat ulang dari `history_*.csv` di luar Kaggle dengan aturan yang sama kecuali bagian gradien: step AMP dipisah ke kolom `amp_skipped_steps`, dan "gradien meledak" hanya kalau norma gradien finite > 100.

Figure: `training_curves_datasetA.png`, `training_curves_multisite.png`, `training_curves_fl.png`, `loss_per_site.png`.

---

### 10.8 Notebook 07: Error analysis model app, gerbang non-fundus, biaya inferensi

**Kenapa dibuat.** (1) Form bagian 14 minta error analysis yang mencari pola, dan sebelumnya analisis kesalahan mendalam hanya ada untuk model A, bukan model pooled yang dipakai app. (2) App memberi prediksi yakin untuk gambar apa pun: dua meme diprediksi DR 100% dan glaucoma 86% tanpa peringatan, karena `fundus_check` lama hanya mengecek kegelapan, warna merah, dan saturasi. (3) Bagian 15 minta biaya komputasi termasuk memori.

**Metode gerbang.** Lapis 1: porsi piksel gelap (maks channel ≤ 20) di 4 sudut 16×16 gambar 128×128; threshold = nilai terbesar dari 0,00–0,50 yang menolak ≤ 1% fundus train+val. Lapis 2: jarak Mahalanobis minimum fitur 1280 dimensi (global average pooling `features[-1]`) ke rata-rata fitur tiap kelas, kovarians bersama dari train fundus dengan shrinkage Ledoit-Wolf (shrinkage 0,010); threshold = persentil 99 skor val fundus (Lee et al., 2018). Diuji di test fundus dan gambar non-fundus, dibandingkan dengan max softmax probability (Hendrycks & Gimpel, 2017). Notebook memberi status "AMAN dipasang di app" kalau fundus test tertolak ≤ 5% dan non-fundus tertolak ≥ 90%; hasil run: AMAN (fundus test tertolak 2,8% total).

**Lingkungan:** Kaggle Tesla T4, 4 CPU, RAM 32 GB. Checkpoint diambil dari Kaggle Model `finpro-dl-best-model-03` (tag `pooled_s123`, val 0,9076). CIFAR-10 test 1.000 gambar diunduh dari internet.

Model: `pooled_s123` (model app). Tanpa training. Sumber: `outputs/07_pooled_error_ood_cost/results/`.

**Error analysis (test, 1.197 gambar):** 90 salah (7,5%). Akurasi A 0,926, B 0,877, C 0,936.

| Pasangan tertukar terbanyak | n | Porsi dari kelas asli | Confidence rata-rata |
|---|---|---|---|
| C: glaucoma → normal | 22 | 12,9% | 0,82 |
| A: glaucoma → normal | 18 | 14,3% | 0,92 |
| B: DR → normal | 11 | 20,4% | 0,91 |
| A: normal → glaucoma | 7 | 5,0% | 0,78 |
| C: normal → glaucoma | 5 | 4,2% | 0,87 |
| B: glaucoma → normal | 4 | 30,8% | 0,97 |

- Sebagian besar kesalahan adalah penyakit yang diprediksi **normal** (false negative), terutama glaucoma.
- Gambar yang salah punya confidence dan margin lebih rendah (signifikan di ketiga site, Mann-Whitney p ≤ 0,0002). Tapi 46 dari 90 kesalahan tetap punya confidence ≥ 0,9. ECE 0,047.
- Kualitas gambar (kecerahan, kontras, ketajaman, luas area fundus) dan atensi Grad-CAM di luar retina **tidak** berbeda konsisten antara gambar benar dan salah. Hanya kecerahan di A (p = 0,045) dan kontras di C (p = 0,032) yang signifikan, dan arahnya tidak sama. Jadi kesalahan tidak bisa dijelaskan oleh kualitas gambar saja.
- Pola visual per gambar (misalnya cupping yang samar atau label yang meragukan) perlu dilihat manual: `errors_for_review.csv` (kolom `analysis` kosong) dan `figures/pooled_errors_*.png`.

**Gerbang non-fundus (dipasang di app, `app/models/03/ood_stats.npz`):**

| Data | n | Ditolak sudut gelap | Ditolak Mahalanobis | Ditolak gabungan |
|---|---|---|---|---|
| Fundus test A | 556 | 0,9% | 0,7% | 1,6% |
| Fundus test B | 138 | 5,8% | 2,9% | **8,0%** |
| Fundus test C | 503 | 0% | 2,6% | 2,6% |
| CIFAR-10 (non-fundus) | 1.000 | 91,1% | 99,1% | 99,9% |
| Foto natural-images Kaggle | 15 | 86,7% | 100% | 100% |
| Sintetis (warna polos, noise, gradien, lingkaran) | 200 | 99,0% | 51,0% | 99,0% |

- Threshold: sudut gelap ≥ 0,09 (menolak 0,99% fundus train+val), Mahalanobis ≤ 3.341 (persentil 99 val fundus, kovarians Ledoit-Wolf).
- AUROC fundus vs non-fundus: Mahalanobis 0,980, sudut gelap 0,992, **max softmax (confidence) cuma 0,680**. Confidence tidak bisa dipakai untuk menolak input aneh.
- Fundus dari site B paling sering tertolak (8%), karena sebagian gambar MuReD tidak punya sudut gelap penuh.
- Data non-fundus dari Kaggle hanya 15 gambar (yang ter-attach ternyata output notebook "natural-images", bukan dataset lengkapnya). Pengujian terutama bertumpu pada CIFAR-10 (gambar 32×32 di-upscale) dan gambar sintetis.
- Dicek ulang di app: 20/20 contoh fundus lolos, dan kedua meme yang sebelumnya diprediksi DR 100% dan glaucoma 86% sekarang ditolak oleh kedua lapis.

**Biaya inferensi (`inference_cost.json`):**

| Item | Nilai |
|---|---|
| Parameter, ukuran | 4,01 juta, checkpoint 15,6 MB + `ood_stats.npz` 5,8 MB |
| FLOPs | 0,77 GFLOPs (0,38 GMACs) per gambar 224×224 |
| CPU 2 thread, model saja | 32 ms per gambar (p95 35 ms), batch 16: 29 gambar/detik |
| CPU 2 thread, pipeline app lengkap (preprocessing + prediksi + Grad-CAM + gerbang) | 219 ms per gambar (p95 246 ms) |
| GPU T4 | batch 1: 8,5 ms (117 gambar/detik, 114 MB). Batch 32: 39 ms (820 gambar/detik, 433 MB) |
| RAM app (proses terpisah) | 602 MB setelah import, 651 MB setelah model dimuat, puncak 803 MB saat inferensi |

**Catatan.** RAM notebook (±3,9 GB) bukan RAM app, karena notebook menyimpan fitur semua gambar; RAM app diukur di proses Python terpisah yang hanya memuat model dan `ood_stats.npz`. Latency CPU diukur dengan 2 thread supaya mendekati Streamlit Community Cloud. Kolom `analysis` di `errors_for_review.csv` sengaja kosong: penarikan pola dari gambar harus dilakukan tim setelah melihat gambarnya.

Figure: `pooled_cm_per_site.png`, `pooled_reliability.png`, `pooled_errors_most_confident.png`, `pooled_errors_site_A/B/C.png`, `ood_scores.png`.

### 10.9 Notebook 07b dan 07c: review kesalahan dan pola per sumber gambar

**Kenapa:** notebook 07 menunjukkan bahwa kualitas gambar tidak menjelaskan kesalahan, dan kolom `analysis` di `errors_for_review.csv` masih kosong. Form bagian 14 meminta pola, bukan hitungan. Dua notebook ini dibuat untuk dua kebutuhan berbeda: 07c mencari pola secara kuantitatif, 07b menyiapkan alat untuk review manual per gambar.

**Notebook 07c (`07c_error_patterns.ipynb`)**
- Input hanya `splits_ABC.csv` (notebook 02) dan `pooled_test_predictions.csv` (notebook 07). Tanpa gambar, model, atau GPU. Dijalankan di laptop dalam beberapa detik.
- Ide utamanya: pecah tiap site berdasarkan **sumber gambar**. Di A sumber ditandai resolusi asli (512×512, 256×256, lain). Di B sumber dibaca dari nama file MuReD (`aria_*` = ARIA, `im*` = STARE, angka = RFMiD). C hanya punya satu resolusi (2004×1690).
- Uji: Fisher exact untuk 2×2, Mann-Whitney untuk statistik gambar, interval Wilson 95% untuk error rate.

Hasil:

| Kelompok (test) | Salah | Error rate (Wilson 95%) | Catatan |
|---|---|---|---|
| A glaucoma, sumber 512×512 | 18/38 | 47% (33–63%) | 17 jadi normal, median confidence 0,99 |
| A glaucoma, sumber 256×256 | 4/78 | 5% (2–12%) | Fisher OR 16,6, p = 1,8×10⁻⁷ |
| A normal (semua 512×512) | 10/140 | 7% (4–13%) | |
| B DR, ARIA + STARE | 9/20 | 45% (26–66%) | |
| B DR, RFMiD | 2/34 | 6% (2–19%) | Fisher OR 13,1, p = 0,001 |
| B glaucoma (proxy ODC) | 4/13 | 31% (13–58%) | n sangat kecil |
| C glaucoma | 23/171 | 13% (9–19%) | 22 jadi normal, median confidence 0,82, 8 dari 23 margin < 0,5 |
| C DR | 3/212 | 1% (0,5–4%) | |

Komposisi train A per sumber: semua normal (708) dan semua DR (729) dari sumber 512×512. Glaucoma 512 hanya 193 gambar (±11% dari kelompok 512), sisanya glaucoma 256 (399) dan resolusi lain (55).

**Apakah jejak sumber hilang setelah preprocessing?** Ukuran gambar hilang (semua di-crop, di-pad, di-resize ke 256 lalu 224), tapi statistik gambar hasil preprocessing masih berbeda antar sumber. Median glaucoma 512 vs glaucoma 256: ketajaman 88,8 vs 128,1 (p = 0,02), kecerahan 78,1 vs 98,3 (p = 0,05), skor noise (gambar asli) 0,51 vs 0,66 (p = 0,0003). Jadi model masih bisa "melihat" sumber. Di dalam glaucoma 512, gambar yang salah cenderung lebih terang dan noise-nya lebih mirip kelompok normal dibanding yang benar, tapi belum signifikan (p 0,06 dan 0,09, n = 18 vs 20).

**Interpretasi:**
- A: konsisten dengan shortcut. Kesalahannya searah (ke normal) dan sangat yakin. Penjelasan lain yang belum bisa disingkirkan: glaucoma dari sumber 512 memang lebih sulit atau labelnya lebih meragukan. Untuk memisahkan perlu eksperimen terkontrol (misalnya menyeimbangkan sumber per kelas saat training), dan itu tidak dijalankan.
- B: domain shift di dalam satu site. ARIA dan STARE adalah dataset lama yang jumlahnya kecil di train (DR: 35 ARIA + 48 STARE vs 170 RFMiD).
- C: tidak ada penanda sumber, kesalahan lebih ragu. Lebih cocok dengan kasus sulit (cupping ringan) daripada shortcut.
- Batasan: kelompok dibentuk setelah melihat data (post-hoc), tanpa koreksi perbandingan berganda, satu model (`pooled_s123`).

**Notebook 07b (`07b_error_review.ipynb`)**
- Input: checkpoint model app, `pooled_test_predictions.csv`, dan gambar asli. Gambar dicari berdasarkan nama file lalu dicocokkan md5-nya dengan `splits_ABC.csv`, jadi bisa jalan di Kaggle atau dengan folder dataset lokal.
- Dijalankan di laptop (CPU) dengan salinan dataset lokal: 120 gambar (90 salah + 30 pembanding), ±30 detik. Prediksi dicek ulang: 120/120 sama dengan notebook 07, selisih confidence maksimum < 0,0001.
- Contoh pembanding: 3 gambar yang diprediksi benar per (site, kelas), diacak dengan seed 0. Cara pemilihannya sempat diganti karena `groupby().apply()` membuang kolom grup di pandas versi baru, sehingga hasilnya beda antar versi.
- Output: `review/error_review.html` (2,6 MB, satu file, bisa dibuka offline), `results/review_items.csv`, `results/consistency_with_07.csv`.
- Fitur halaman: filter site, pasangan kelas, status, dan kategori; 7 kategori penyebab (bisa diubah di config notebook); catatan dan inisial reviewer; simpan otomatis di browser; Export dan Import CSV; klik gambar untuk memperbesar. Diuji di Chromium: isian bertahan setelah reload, export lalu import di browser lain mengembalikan isian, tidak ada error di console, tidak ada scroll horizontal di lebar 390 px.
- File HTML berisi gambar dataset, jadi masuk `.gitignore` dan tidak di-commit. Yang di-commit hanya notebook dan CSV tanpa gambar.
- **Keputusan tim (21 Desember):** review manual 90 kesalahan tidak dilakukan. Form bagian 14 hanya meminta analisis pola, dan itu sudah dipenuhi notebook 07 dan 07c. Kolom `analysis` di `errors_for_review.csv` tetap kosong. Halaman 07b disimpan sebagai alat opsional.

---

## 11. Ide yang dipertimbangkan tapi tidak dijalankan

| Ide | Status dan alasan |
|---|---|
| Partisi Dirichlet satu dataset (IID vs non-IID buatan) | Diganti site = dataset asli (bagian 3.2). |
| Centralized di 1 dataset vs FL di 3 dataset | Ditolak karena confounded (bagian 3.3). |
| Flower | Diganti FedAvg manual (bagian 3.6). |
| GroupNorm atau FedBN untuk mengatasi BatchNorm di non-IID | Tidak dijalankan. BN ikut dirata-rata di FedAvg dan ini relevan untuk keterbatasan. |
| Focal loss, resolusi 384 | Tidak dijalankan. Class weight (E5) sudah menunjukkan imbalance di A tidak berpengaruh. |
| FedProx di notebook 05 (`fedprox_long`) | Opsi tersedia di config, tidak dijalankan (±2× waktu, dan FedProx ≈ FedAvg di notebook 04). |
| **DANN** (Domain-Adversarial Neural Network) | Secara teknis bisa, tapi kurang cocok di setting ini: (1) setting-nya supervised multi-site, semua site punya label, jadi DANN tidak punya peran "target domain tanpa label" yang jadi kekuatannya; (2) label shift antar site (B dan C tanpa cataract, proporsi kelas berbeda) bisa membuat penyamaan distribusi fitur justru merugikan; (3) versi FL dari DANN butuh desain tambahan (domain discriminator di mana, bagaimana diagregasi). Kalau tetap mau, bentuk yang paling masuk akal adalah eksperimen terpisah leave-one-site-out (latih di dua site, uji di site ketiga), setelah app selesai. |
| Classifier kecil "fundus vs bukan fundus" | Diganti heuristik sederhana di app (bagian 12.4). |
| Platform app lain | Lihat bagian 12.1. |

---

## 12. Application (Streamlit)

### 12.1 Pemilihan platform

- **FastAPI** dihindari karena butuh backend API terpisah dan frontend sendiri, lebih banyak pekerjaan untuk hasil yang sama.
- **Hugging Face Spaces** sempat jadi pilihan pertama. Waktu dicek pertengahan Desember 2026, Streamlit di HF Spaces harus lewat Docker SDK, dan opsi hosting gratisnya terbatas (sebagian jenis Space butuh paket berbayar). Kondisi ini bisa berubah, jadi cek ulang kalau mau pindah.
- **Dipilih: Streamlit + Streamlit Community Cloud**, deploy langsung dari repo GitHub publik. Batas resource Community Cloud (±2 core, memori ±2,7 GB, bisa berubah) cukup untuk inference EfficientNet-B0 di CPU.
- Brief menulis platform "with instructor approval". Pastikan sudah dikonfirmasi ke dosen.

Keputusan fitur: hanya model **pooled** (tidak ada pilihan model), repo **public**, semua fitur ditambah contoh gambar untuk pengguna yang tidak punya citra fundus.

### 12.2 Contoh gambar

`app/make_samples.py` mengambil `--n 2` gambar per (site, kelas) dari **test split** `splits_ABC.csv` dengan `--seed 7`, memperkecil sisi terpanjang ke ≤ 1024 px, dan menyimpan JPG + `samples.csv` (site, label, file asli, sumber, lisensi). B dan C tidak punya cataract, jadi total 20 gambar (A 8, B 6, C 6). Contoh A ditambahkan belakangan setelah folder dataset A tersedia di lokal (`datasets/DatasetA-eye-diseases-classification/dataset`, tidak di-commit).

### 12.3 Hasil uji semua contoh

| Site | Contoh | Prediksi | Confidence | Benar? |
|---|---|---|---|---|
| A | Cataract 1 | Cataract | 100.0% | ✓ |
| A | Cataract 2 | Cataract | 100.0% | ✓ (atensi di luar retina 54%) |
| A | DR 1 | DR | 100.0% | ✓ |
| A | DR 2 | DR | 100.0% | ✓ |
| A | Glaucoma 1 | Glaucoma | 100.0% | ✓ |
| A | Glaucoma 2 | Glaucoma | 100.0% | ✓ |
| A | Normal 1 | Normal | 95.4% | ✓ |
| A | Normal 2 | Normal | 100.0% | ✓ |
| B | DR 1 | DR | 100.0% | ✓ |
| B | DR 2 | DR | 100.0% | ✓ |
| B | Glaucoma 1 | Glaucoma | 96.6% | ✓ |
| B | Glaucoma 2 | Glaucoma | 98.5% | ✓ |
| B | Normal 1 | Normal | 99.3% | ✓ |
| B | Normal 2 | Normal | 99.6% | ✓ |
| C | DR 1 | DR | 100.0% | ✓ |
| C | DR 2 | DR | 100.0% | ✓ |
| C | Glaucoma 1 | **Normal** | 96.6% | ✗ (sengaja tetap ditampilkan) |
| C | Glaucoma 2 | Glaucoma | 94.9% | ✓ |
| C | Normal 1 | Normal | 99.9% | ✓ |
| C | Normal 2 | Normal | 96.0% | ✓ |

19 dari 20 benar. Atensi Grad-CAM di luar retina: B dan C 1–6%, contoh A lain 4–22% (cataract 1 ±18%, glaucoma ±21–22%, DR ±4%, normal ±10–16%), cataract 2 dari A 54%. Inference ±0,1 detik per gambar di CPU.

### 12.4 Detail perilaku app

| Fitur | Detail |
|---|---|
| Validasi upload | Ekstensi jpg/jpeg/png/tif/tiff/bmp, maks. 15 MB (cek di kode dan `maxUploadSize = 15` di config). File yang tidak bisa dibuka sebagai gambar menampilkan error. |
| Gerbang non-fundus (`input_gate`) | Dua lapis. (1) Porsi piksel gelap di 4 sudut ≥ 0,09. (2) Jarak Mahalanobis fitur 1280 dimensi ≤ 3.341. Threshold dari notebook 07 (`app/models/03/ood_stats.npz`). Kalau gagal, prediksi disembunyikan dan muncul alasan penolakan; pengguna bisa mencentang "Tetap tampilkan prediksi" dan hasilnya diberi peringatan. Tanpa `ood_stats.npz`, hanya lapis 1 dengan threshold default 0,10. Detail di bagian 10.8. |
| Peringatan warna (`fundus_check`) | Hanya untuk gambar yang lolos gerbang. Heuristik di gambar 128×128: area terang (piksel dengan nilai maks > 10) < 15%, warna rata-rata tidak dominan merah (bukan r > g dan r > b × 1,15), atau saturasi HSV rata-rata < 40. |
| Detail pemeriksaan input | Expander berisi skor sudut gelap, jarak Mahalanobis, threshold masing-masing, dan waktu proses di CPU. |
| Confidence rendah | Peringatan kalau confidence < 0,60 atau selisih kelas pertama dan kedua < 0,20. |
| Grad-CAM | Hook di `model.features[-1]`. Bisa dipilih untuk kelas apa saja. Overlay colormap JET, alpha 0,45. Persentase atensi di luar retina ditampilkan, dan muncul catatan shortcut learning kalau > 30%. |
| Tab hasil | Membaca CSV dan PNG langsung dari `outputs/`. Kalau file tidak ada, tampil keterangan, bukan error. |
| Privasi | Gambar upload hanya diproses di memori, tidak disimpan. |
| Tema | Light: latar `#fbfaf7`, teks `#1d2733`, aksen teal `#0f6e6e` (kontras teks 14,5:1, aksen 5,3–5,8:1). Dark: latar `#11181f`, teks `#e8edf2`, aksen `#4fd1c5` (kontras 8,4–15,2:1). |
| Default dark | Streamlit hanya mengikuti setelan sistem. App menyimpan pilihan "Dark" ke localStorage browser lewat skrip kecil (`st.iframe`, fallback `components.html` untuk Streamlit lama) pada kunjungan pertama, lalu memuat ulang halaman sekali. Pengguna bisa ganti ke Light atau System lewat menu titik tiga → Settings. Kalau Streamlit mengubah format penyimpanan tema, default bisa kembali ikut sistem, toggle tetap jalan. |

### 12.5 Masalah yang ditemui saat membangun app

| Masalah | Perbaikan |
|---|---|
| `use_container_width` deprecated di Streamlit terbaru | Diganti `width='stretch'`. |
| Contoh yang dipilih dicari di semua contoh, bukan di dataset yang sedang dipilih | Pencarian dibatasi ke contoh dari dataset terpilih. |
| Grid contoh tidak rata karena ukuran gambar beda-beda | Thumbnail persegi 240 px dengan padding hitam, label tombol dipendekkan. |
| Teks UI kaku, banyak emoji dekoratif | Teks ditulis ulang (istilah teknis tetap bahasa Inggris), emoji dihapus, ditambah tiga angka ringkasan di tab hasil dan kotak hasil prediksi. |
| Gambar random (meme) diprediksi dengan yakin: DR 100%, glaucoma 86%, tanpa peringatan. `fundus_check` lama lolos karena meme tidak gelap, dominan merah-oranye, dan cukup berwarna. | Gerbang non-fundus dua lapis (bagian 10.8). Confidence tidak bisa dipakai karena AUROC-nya hanya 0,68. |
| `st.components.v1.html` dijadwalkan dihapus Streamlit | Skrip dark mode dipindah ke `st.iframe`, dengan fallback. |
| Nama kelas terpotong di kotak hasil ("Diabetic Retin…") | Kolom metrik dibuat lebih lebar (rasio 2,2 : 1 : 1,4). |

### 12.6 Deploy

1. share.streamlit.io → Create app → repo `Akira006/CNN-Eye-Diseases`, branch `main`, **Main file path `app/app.py`** (bukan default `streamlit_app.py`).
2. Advanced settings → Python 3.12.
3. Dependency dibaca dari `app/requirements.txt` (Community Cloud memeriksa folder entrypoint dulu sebelum root), yang memakai `--extra-index-url https://download.pytorch.org/whl/cpu` dengan `torch==2.6.0+cpu` dan `torchvision==0.21.0+cpu` supaya install ringan.
4. Belum terverifikasi apakah extra index PyTorch bisa diakses dari Community Cloud. Kalau build gagal di tahap torch, ganti tiga baris itu dengan `torch` dan `torchvision` biasa.
5. Status per 21 Desember: app sudah ter-deploy di Streamlit Community Cloud (terlihat dari screenshot app online), tapi link-nya belum dicatat di repo.

### 12.7 Kejadian di repo

- Commit `64b0233` "Added Dev Container Folder" (`.devcontainer/devcontainer.json`) muncul di remote, kemungkinan dibuat otomatis saat menyiapkan deploy atau Codespaces. Ini membuat `git push` lokal ditolak (remote punya commit yang tidak ada di lokal). Diselesaikan dengan `git pull --rebase origin main` lalu `git push`, tanpa force push.
- Di Windows, beberapa file terdeteksi "modified" hanya karena beda line ending (CRLF vs LF), isinya sama. Jangan ikut di-commit.
- File brief tugas (`docs/brief_COMP6826001_Final_Project.docx`) dihapus dari repo karena repo publik.

---

## 13. Keterbatasan lengkap

**Data**
- Dataset A: resolusi dan format file berkorelasi dengan kelas (bagian 4.1), jadi skor A mungkin optimis karena shortcut. Notebook 07c menunjukkan dampaknya di model app: glaucoma dari sumber 512×512 salah 47%, dari sumber 256×256 5% (bagian 10.9).
- MuReD (B) adalah gabungan tiga dataset. DR dari ARIA dan STARE salah 45%, dari RFMiD 6% (n kecil).
- Dataset A berisi gambar yang diduga hasil augmentasi noise (skor noise maks 5,67).
- Dedup notebook 01 memakai pHash dengan chaining (grup terbesar 93), sehingga 346 gambar yang dibuang mungkin sebagian bukan duplikat.
- Kebocoran split A ≥ 1,6% (9/556 gambar test). Batas bawah, karena near-dup hasil crop/geser tidak terdeteksi.
- Tidak ada patient ID asli di semua dataset. Pengelompokan near-dup hanya aproksimasi.
- Glaucoma di B memakai proxy ODC, dan test glaucoma B hanya 13 gambar, jadi metrik glaucoma B tidak stabil.
- C kehilangan 350 gambar karena duplikat identik dengan label berbeda di sumbernya.
- Cataract hanya ada di A (label skew), dan semua cataract berasal dari sumber dengan resolusi khas.
- Tidak ada external test set (site keempat yang tidak dipakai training).

**Eksperimen**
- 3 seed cukup untuk mean ± std, tapi lemah untuk uji statistik.
- `cudnn.benchmark = True` membuat hasil tidak deterministik 100%.
- Hyperparameter E3 diambil dari dataset A dan tidak di-tuning ulang untuk multi-site atau FL.
- FL disimulasikan berurutan di satu mesin. Tidak ada partial participation, dropout client, atau delay jaringan.
- Optimizer state di-reset tiap round FL, dan BatchNorm ikut dirata-rata (tidak memakai FedBN).
- Tanpa differential privacy atau secure aggregation: privasi hanya dari arsitektur.
- Notebook 05 mengubah dua variabel sekaligus (round dan local epoch).
- Setting notebook 05 dan 05b dipilih setelah melihat hasil run sebelumnya, jadi keduanya eksplorasi dan rawan terlihat lebih baik karena kebetulan. Paired test dengan n = 3 juga tidak dikoreksi untuk perbandingan berganda.
- Kurva training (notebook 06) hanya 1 seed dan run ulang, jadi angka test-nya bisa sedikit beda dari run lama (selisih ≤ 0,02, E1 paling besar).
- Di FL (notebook 04, 05, 05b, 06), AMP GradScaler dibuat ulang tiap round per client, sehingga ±1 batch per client per round terlewat karena overflow fp16 (±2% step, ±4,5% untuk site B).

**App**
- Gerbang non-fundus menolak 2,8% fundus test secara keseluruhan dan 8,0% fundus site B.
- Data non-fundus untuk menguji gerbang terbatas: 1.000 gambar CIFAR-10 (32×32 yang di-upscale), 200 gambar sintetis, dan 15 foto Kaggle. Gambar yang mirip fundus tapi bukan fundus (misalnya foto layar yang menampilkan fundus, atau foto mata luar dengan latar gelap) belum diuji.
- Threshold Mahalanobis ditetapkan di persentil 99 val fundus, jadi sekitar 1% fundus dari distribusi yang sama memang diharapkan tertolak.
- Model hanya mengenal 4 kelas. Penyakit lain (misalnya AMD, myopia) tetap dipaksa masuk ke salah satu kelas.
- Bukan alat diagnosis medis.

---

## 14. Catatan konsistensi dokumen

Dokumen sebelum 21 Desember 2026 mengacu ke brief awal (bobot App 40% / Report 40% / Video 20%, ada video). Sejak 21 Desember acuannya form submit terbaru (bagian 1), dan bagian to-do di `progress_summary.md` sudah disesuaikan.

Dua hal di dokumen lain sempat tidak sesuai dengan data dan sudah diperbaiki pada 20 Desember 2026:

| Lokasi | Sebelumnya tertulis | Diperbaiki jadi |
|---|---|---|
| `docs/progress_summary.md`, `docs/experiments_03_04.md`, `README.md` (bagian notebook 05) | Local epoch notebook 05 tetap 1, jadi hanya jumlah round yang berubah | Hasil yang dilaporkan memakai 2 epoch lokal, run 1 epoch lokal tidak disimpan (bagian 10.1) |
| `README.md` (Etika & keterbatasan) | "Site B dan C sama-sama berasal dari Bangladesh" | Hanya C dari Bangladesh. B (MuReD) gabungan ARIA, STARE, dan RFMiD. Kalimat lama sisa dari saat site B masih dataset Sylhet. |

---

## 15. Cara reproduksi dan lingkungan

**Lingkungan training:** Kaggle Notebook, GPU Tesla T4, torch 2.11.0+cu130, torchvision 0.26.0+cu130, Internet ON (download weight EfficientNet-B0 `efficientnet_b0_rwightman-7f5810bc.pth`, 20,5 MB).

**Urutan:**
1. Notebook 01 dengan dataset A. Output: `splits.csv`, `best_model_for_app.pt`.
2. Upload model 01 sebagai Kaggle Model dan `splits.csv` sebagai dataset. Notebook 02 dengan A, B (gambar + CSV label), C, model 01, `splits.csv`. Output: `splits_ABC.csv`.
3. Upload `splits_ABC.csv` sebagai dataset. Notebook 03.
4. Upload `all_runs.csv` notebook 03 sebagai dataset. Notebook 04.
5. Notebook 05 (attach `all_runs.csv` 03 dan 04 kalau mau tabel gabungan langsung di notebook).
6. Notebook 05b, sama seperti 05. Sebaiknya jalankan per seed (`SEEDS = [42]`, lalu `[123]`, lalu `[2024]`), karena satu seed bisa makan 1,5–2,5 jam.
7. Notebook 06 dengan A, B, C, dan `splits_ABC.csv`. Semua setting di `RUN`, 1 seed, ±75 menit di T4.
8. Notebook 07 dengan A, B, C, `splits_ABC.csv`, `app/models/03/best_model_for_app.pt` (di-upload sebagai Kaggle Model), satu dataset foto non-fundus (opsional), dan Internet ON untuk CIFAR-10. ±15–20 menit. Kalau keluar status "AMAN dipasang di app", salin `ood_stats.npz` ke `app/models/03/`.
9. Notebook 07c di laptop (atau Kaggle dengan dua CSV sebagai input): baca `outputs/02_.../splits_ABC.csv` dan `outputs/07_.../results/pooled_test_predictions.csv`, tulis ke `outputs/07c_error_patterns/`. Butuh pandas, scipy, matplotlib.
10. Notebook 07b di laptop atau Kaggle: atur `INPUT_ROOT` ke folder yang berisi gambar asli, checkpoint model app, dan `pooled_test_predictions.csv`. Butuh torch, torchvision, opencv. Hasilnya `review/error_review.html` (jangan di-commit).

Tiap notebook: jalankan dulu dengan `QUICK_RUN = True`, lalu `QUICK_RUN = False` lewat Save Version → Save & Run All. Download zip output, extract ke `outputs/<nama notebook>/`, pindahkan `best_model_for_app.pt` ke `app/models/<nomor>/`. Folder `cache/` dan `checkpoints/` tidak perlu di-download.

Nama zip output yang dipakai: `01_datasetA_centralized_20261213_1709.zip`, `02_prepare_ABC_dedup_split_20261214_1258.zip`, `03_singlesite_vs_pooled_20261214_1432.zip`, `04_federated_fedavg_20261214_1717.zip`, `05_fl_convergence_20261215_0754.zip`, untuk 05b `05_fl_convergence_20261220_1507.zip` (diekstrak ke `outputs/05b_fl_convergence_ep10/`), `06_training_analysis_20261221_0700.zip`, dan `07_pooled_error_ood_cost_20261221_0746.zip`.

**App lokal:**
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

---

## 16. Indeks file output

| File | Isi |
|---|---|
| `outputs/01_.../splits.csv` | Split A: `path, label, y, md5, group, split, w, h` |
| `outputs/01_.../results/all_runs.csv` | 15 run E1–E5: metrik test lengkap per kelas (precision, recall, specificity, F1), best epoch, waktu |
| `outputs/01_.../results/summary_mean_std.csv` | Mean ± std per eksperimen |
| `outputs/01_.../results/audit_resolution_per_class.csv` | Audit resolusi dan format A |
| `outputs/01_.../results/test_predictions_E3_effb0_ft_s2024.csv` | Prediksi test per gambar + confidence + rasio atensi luar fundus |
| `outputs/01_.../results/<run>.json`, `<run>_test_probs.npy` | Detail per run (history per epoch, confusion matrix) dan probabilitas test |
| `outputs/02_.../splits_ABC.csv` | Split final A, B, C |
| `outputs/02_.../results/dedup_report.json` | Angka dedup sebelum/sesudah, kebocoran A |
| `outputs/02_.../results/audit_resolution_per_site.csv` | Audit resolusi per site dan kelas |
| `outputs/02_.../results/zero_shot_modelA_per_site.csv` | Zero-shot model A |
| `outputs/03_.../results/all_runs.csv` | 12 run: macro-F1, accuracy, AUC, recall, porsi prediksi per site |
| `outputs/03_.../results/summary_cross_site_macro_f1.csv`, `summary_cross_site_auc.csv`, `summary_recall_per_class.csv`, `summary_cataract.csv` | Ringkasan notebook 03 |
| `outputs/04_.../results/all_runs.csv` | 6 run FL |
| `outputs/04_.../results/summary_all_settings_macro_f1.csv` | Notebook 03 + 04 |
| `outputs/04_.../results/gap_closed.csv` | Gap closed versi per site (salah, disimpan untuk riwayat) |
| `outputs/04_.../results/gap_closed_corrected.csv` | Gap closed yang dipakai |
| `outputs/05_.../results/convergence_summary.csv` | Best round, val di round 30, kenaikan setelah round 30 |
| `outputs/05_.../results/summary_all_settings_incl_04.csv` | Tabel paling lengkap: semua setting 03–05 |
| `outputs/05_.../results/gap_closed_mean_per_site.csv` | Gap closed `fedavg_long` |
| `outputs/05b_fl_convergence_ep10/results/` | Hasil 05b, struktur file sama dengan 05 |
| `outputs/05b_.../results/summary_all_settings_incl_04_05.csv` | Tabel paling lengkap: semua setting 03, 04, 05, 05b |
| `outputs/05b_.../figures/all_settings_incl_04_05.png` | Grafik rata-rata macro-F1 per site untuk semua setting |
| `outputs/06_training_analysis/results/history_<setting>_s42.csv` | Metrik per epoch (per round untuk FedAvg): train/val loss, acc, F1, grad norm, LR, memori GPU, RAM |
| `outputs/06_.../results/training_behavior_corrected.csv` | Indikasi overfitting/underfitting/stabilitas (versi koreksi, step AMP dipisah) |
| `outputs/06_.../results/runs_summary.csv`, `hardware.json` | Parameter, waktu, memori GPU dan RAM per run; spesifikasi Kaggle |
| `outputs/06_.../figures/training_curves_*.png`, `loss_per_site.png` | Kurva train vs val |
| `outputs/07_pooled_error_ood_cost/results/pooled_test_predictions.csv` | Prediksi model app per gambar test + skor kualitas + atensi Grad-CAM |
| `outputs/07_.../results/pooled_confusion_pairs.csv`, `pooled_error_vs_quality.csv`, `pooled_error_rate_by_quality.csv` | Error analysis |
| `outputs/07_.../results/errors_for_review.csv` | Daftar 90 kesalahan untuk dianalisis manual (kolom `analysis` kosong) |
| `outputs/07_.../results/ood_gate_evaluation.csv`, `ood_auroc.csv` | Evaluasi gerbang non-fundus |
| `outputs/07_.../results/inference_cost.json` | Biaya inferensi: FLOPs, latency CPU/GPU, RAM app, memori GPU |
| `app/models/01/`, `03/`, `04/` | Checkpoint E3 s2024 (A), pooled s123 (dipakai app), FedAvg s2024 |
| `app/models/03/ood_stats.npz` | Statistik gerbang non-fundus untuk app (salinan dari `outputs/07_.../ood_stats.npz`) |
| `outputs/07c_error_patterns/results/error_patterns_summary.csv` | Error rate per kelompok sumber + Wilson CI |
| `outputs/07c_.../results/A_*.csv`, `B_*.csv` | Komposisi per sumber, error rate per kelas dan sumber, statistik gambar setelah preprocessing |
| `outputs/07c_.../figures/error_rate_by_source_group.png` | Figure error rate per kelompok sumber |
| `outputs/07b_error_review/results/review_items.csv`, `consistency_with_07.csv` | Daftar item halaman review, cek ulang prediksi |
| `outputs/07b_error_review/review/error_review.html` | Halaman review manual (lokal saja, tidak di-commit) |
