# Eye Disease Classification from Fundus Images — CNN, Centralized vs Federated Learning

**Course:** COMP6826001 Deep Learning — Final Project, BINUS University
**Task:** Multi-class classification citra fundus retina ke 4 kelas: `cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`

> ⚠️ **Disclaimer:** Project ini adalah prototipe riset untuk keperluan akademik, **bukan alat diagnosis medis**. Hasil prediksi tidak boleh dipakai untuk keputusan klinis.

---

## Ringkasan

Project ini membangun dan mengevaluasi model CNN untuk klasifikasi penyakit mata dari citra fundus, dalam dua tahap:

1. **Single-site (Dataset A)** — membandingkan CNN dari nol (*scratch*) dengan EfficientNet-B0 pretrained (frozen vs fine-tune), plus ablation augmentation dan class weighting.
2. **Multi-site (Dataset A, B, C)** — membandingkan tiga skenario training:
   - **Single-site**: tiap site melatih model hanya dengan datanya sendiri (*lower bound*)
   - **Federated Learning (FedAvg / FedProx)**: site berkolaborasi lewat agregasi weight, data tidak pernah keluar dari site
   - **Centralized pooled**: semua data digabung (*upper bound*)

Pertanyaan utama tahap 2: *seberapa dekat performa FL dengan pooled training, dan apakah FL lebih baik daripada training di satu site saja?*

Detail desain & protokol evaluasi notebook 03–05: [`docs/experiments_03_04.md`](docs/experiments_03_04.md).
Ringkasan progres untuk anggota kelompok (alur, keputusan, hasil, to-do): [`docs/progress_summary.md`](docs/progress_summary.md).

---

## Struktur repo

```
notebooks/   Notebook training — dijalankan di Kaggle (GPU, Internet ON)
outputs/     Hasil yang di-download dari /kaggle/working (satu folder per notebook)
app/         Aplikasi Streamlit (prediksi, Grad-CAM, contoh gambar, hasil eksperimen)
data/        Dataset TIDAK di-commit — lihat data/README.md untuk link & lisensi
report/      Proposal, figure final, laporan akhir
video/       Naskah demo video (< 5 menit)
docs/        Progress summary & detail, protokol eksperimen, contribution log
```

## Alur notebook

| # | Notebook | Isi | Status |
|---|---|---|---|
| 01 | `notebooks/01_datasetA_centralized.ipynb` | Dataset A: audit, dedup, group-aware split, eksperimen E1–E5, Grad-CAM, export model | ✅ |
| 02 | `notebooks/02_prepare_ABC_dedup_split.ipynb` | Harmonisasi label ke 4 kelas A, dedup lintas site (MD5 + korelasi pola pembuluh), split per site, zero-shot model A ke B/C | ✅ |
| 03 | `notebooks/03_singlesite_vs_pooled.ipynb` | Single-site A/B/C (lower bound) vs pooled A+B+C (upper bound), evaluasi lintas site | ✅ |
| 04 | `notebooks/04_federated_fedavg.ipynb` | Federated Learning (FedAvg & FedProx) dengan A, B, C sebagai client, gap closed vs notebook 03 | ✅ |
| 05 | `notebooks/05_fl_convergence.ipynb` | Eksperimen tambahan: FedAvg sampai konvergen (maks 100 round, 2 epoch lokal, patience 10), dibandingkan dengan FL 30 round & pooled | ✅ |
| 05b | `notebooks/05b_fl_convergence_ep10.ipynb` | Eksperimen tambahan: sama dengan 05, tapi 10 epoch lokal per round dan maks 75 round | ✅ |
| 06 | `notebooks/06_training_analysis.ipynb` | Run ulang 1 seed (E1–E5, single-site, pooled, FedAvg) dengan logging lengkap per epoch: train/val loss dan metrik, grad norm, memori GPU, RAM | ✅ |
| 07 | `notebooks/07_pooled_error_ood_cost.ipynb` | Model app (pooled): error analysis, kalibrasi gerbang non-fundus (`ood_stats.npz`), biaya komputasi inferensi | ✅ |
| 07b | `notebooks/07b_error_review.ipynb` | Halaman HTML untuk review manual 90 kesalahan model app (gambar, Grad-CAM kelas prediksi dan asli, contoh pembanding, export CSV). CPU. | ✅ |
| 07c | `notebooks/07c_error_patterns.ipynb` | Pola kesalahan model app per sumber gambar (resolusi asli di A, sub-dataset MuReD di B). Hanya CSV, tanpa GPU. | ✅ |

---

## Dataset

| Site | Dataset | Asal | Kelas | Lisensi |
|---|---|---|---|---|
| A | Eye Diseases Classification (EDC), Kaggle | Gabungan beberapa dataset publik (IDRiD, ODIR, HRF, dll.) | 4 kelas | ODbL |
| B | Multi-Label Retinal Diseases (MuReD), Mendeley | ARIA + STARE + RFMiD (train) | DR, ODC→glaucoma (proxy), normal — **tanpa cataract** | CC BY 4.0 |
| C | Eye Disease Image Dataset (Sharmin et al., 2024), Mendeley | 2 rumah sakit mata di Faridpur, Bangladesh | DR, glaucoma, normal (**tanpa cataract**) | CC BY 4.0 |

Link, DOI, dan catatan lengkap ada di [`data/README.md`](data/README.md).

---

## Metodologi (ringkas)

**Data cleaning & split**
- Exact duplicate (MD5) dihapus; duplikat yang labelnya beda antar kelas dibuang.
- Near-duplicate (perceptual hash) dikelompokkan ke satu *group* supaya tidak terpecah ke train dan test.
- Split **70/15/15** dengan `StratifiedGroupKFold` (proporsi kelas terjaga, tidak ada group leakage), disimpan ke `splits.csv`.
- Audit resolusi per kelas untuk mendeteksi potensi *shortcut learning* (model belajar sumber/kamera, bukan penyakit).

**Preprocessing**
Crop border hitam fundus → pad menjadi persegi → resize 256 → input model 224 × 224, normalisasi ImageNet. Preprocessing yang **sama persis** dipakai di app.

**Eksperimen Dataset A**

| ID | Model | Mode | Augmentation | Class weight |
|---|---|---|---|---|
| E1 | CNN scratch (5 blok conv) | full training | ✓ | ✗ |
| E2 | EfficientNet-B0 (ImageNet) | frozen backbone | ✓ | ✗ |
| E3 | EfficientNet-B0 (ImageNet) | full fine-tune | ✓ | ✗ |
| E4 | EfficientNet-B0 (ImageNet) | full fine-tune | ✗ | ✗ |
| E5 | EfficientNet-B0 (ImageNet) | full fine-tune | ✓ | ✓ |

**Protokol evaluasi**
- Tiap eksperimen dijalankan dengan **3 seed** (42, 123, 2024) → hasil dilaporkan sebagai **mean ± std**. Split data dikunci (`SPLIT_SEED = 42`), jadi variasi yang terukur murni berasal dari proses training.
- Pemilihan model & early stopping memakai **validation macro-F1**. Test set hanya dipakai untuk pelaporan akhir.
- Metrik: accuracy, macro-F1, ROC-AUC (one-vs-rest), precision, recall (sensitivity), specificity per kelas, confusion matrix.
- Explainability: **Grad-CAM** + rasio atensi di luar area fundus sebagai indikator shortcut.

---

## Hasil

### Notebook 01 — Dataset A (single-site)
Sumber: `outputs/01_datasetA_centralized/results/summary_mean_std.csv` — mean ± std dari 3 seed.
Setelah dedup: **3.867 gambar** (train 2.762 / val 549 / test 556).

| ID | Setup | Val macro-F1 | Test accuracy | Test macro-F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| E1 | CNN scratch | 0.8245 ± 0.0115 | 0.8495 ± 0.0045 | 0.8392 ± 0.0043 | 0.9653 ± 0.0036 |
| E2 | EffNet-B0 frozen | 0.8275 ± 0.0045 | 0.8561 ± 0.0036 | 0.8560 ± 0.0036 | 0.9682 ± 0.0002 |
| E3 | EffNet-B0 fine-tune | **0.9359 ± 0.0037** | 0.9341 ± 0.0083 | 0.9300 ± 0.0091 | 0.9905 ± 0.0011 |
| E4 | EffNet-B0 fine-tune, tanpa aug | 0.9317 ± 0.0098 | 0.9329 ± 0.0037 | 0.9285 ± 0.0036 | 0.9900 ± 0.0013 |
| E5 | EffNet-B0 fine-tune, class weight | 0.9340 ± 0.0036 | 0.9359 ± 0.0055 | 0.9325 ± 0.0052 | 0.9905 ± 0.0012 |

Model untuk app: E3, seed 2024 (val macro-F1 tertinggi) → `app/models/01/best_model_for_app.pt`.

> ⚠️ Catatan validitas: audit resolusi menunjukkan seluruh gambar DR dan normal berukuran 512×512, sedangkan mayoritas cataract & glaucoma 256×256, dan format file juga berbeda per kelas. Ada risiko *shortcut learning* (model mengenali sumber gambar, bukan penyakit) — akan diuji lewat evaluasi lintas site (notebook 03–04).

### Notebook 03 — Single-site vs Pooled (A, B, C)
Sumber: `outputs/03_singlesite_vs_pooled/results/summary_cross_site_macro_f1.csv`. Macro-F1 atas kelas yang ada di tiap site, mean ± std dari 3 seed.

| Training | Test A | Test B | Test C | **Rata-rata per site** |
|---|---|---|---|---|
| single_A | **0.929 ± 0.006** | 0.308 ± 0.051 | 0.330 ± 0.053 | 0.522 ± 0.032 |
| single_B | 0.229 ± 0.032 | **0.751 ± 0.027** | 0.581 ± 0.036 | 0.520 ± 0.029 |
| single_C | 0.196 ± 0.021 | 0.486 ± 0.064 | **0.925 ± 0.017** | 0.536 ± 0.034 |
| pooled | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | **0.891 ± 0.009** |

Model pooled terbaik → `app/models/03/best_model_for_app.pt`.

### Notebook 04 — Federated Learning (client A, B, C)
Sumber: `outputs/04_federated_fedavg/results/summary_all_settings_macro_f1.csv` & `gap_closed_corrected.csv`. 30 round × 1 epoch lokal (budget = pooled), 3 seed.

| Training | Test A | Test B | Test C | **Rata-rata per site** | Gap closed* |
|---|---|---|---|---|---|
| single-site (rata-rata 3 model) | – | – | – | 0.526 | 0 % |
| FedAvg | 0.832 ± 0.048 | 0.623 ± 0.058 | 0.825 ± 0.024 | **0.760 ± 0.006** | **64.1 %** |
| FedProx (μ = 0.01) | 0.830 ± 0.046 | 0.643 ± 0.049 | 0.818 ± 0.021 | **0.764 ± 0.005** | **65.1 %** |
| pooled | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | 0.891 ± 0.009 | 100 % |

\*Gap closed = (FL − single) / (pooled − single) pada rata-rata macro-F1 per site. Gap closed per site tidak dipakai karena di site A & C pooled ≈ single (penyebut ≈ 0).
Recall cataract di test A: FedAvg 0.867, FedProx 0.873 (pooled 0.954). Komunikasi ±2.9 GB per run 30 round. Model FL terbaik → `app/models/04/best_model_for_app.pt`.

### Notebook 05 — FedAvg sampai konvergen (eksperimen tambahan)
Sumber: `outputs/05_fl_convergence/results/summary_all_settings_incl_04.csv` & `convergence_summary.csv`. Maks 100 round, **2 epoch lokal per round**, early stopping patience 10, 3 seed. Budget > pooled → *upper estimate*, bukan hasil utama.
Riwayat: run pertama dengan 1 epoch lokal sudah berhenti sendiri lewat early stopping, lalu dicoba 2 epoch lokal untuk mencari konvergensi. Hasil run 1 epoch lokal tidak disimpan.

| Training | Test A | Test B | Test C | **Rata-rata per site** | Gap closed |
|---|---|---|---|---|---|
| FedAvg 30 round (04) | 0.832 ± 0.048 | 0.623 ± 0.058 | 0.825 ± 0.024 | 0.760 ± 0.006 | 64.1 % |
| FedAvg sampai konvergen (05) | 0.858 ± 0.036 | 0.660 ± 0.028 | 0.845 ± 0.012 | **0.788 ± 0.020** | **71.7 %** |
| pooled | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | 0.891 ± 0.009 | 100 % |

- Semua run berhenti sendiri di round 28–45 (round terbaik 18, 29, 35); val plateau ±0.80–0.82 sejak ±round 20. Hanya 1/3 seed yang val-nya naik setelah round 30 (+0.013).
- Selisih vs FedAvg 30 round (paired per seed): +0.028 rata-rata per site, tapi tidak signifikan (paired t-test, n = 3, p = 0.19). Sebagian kenaikan berasal dari seed 123 yang di notebook 04 berhenti terlalu dini (round 16).
- Kesimpulan: training lebih lama (round lebih banyak dan 2 epoch lokal, efek keduanya tidak bisa dipisahkan) hanya menutup sedikit gap; sisa gap ke pooled (±0.10) lebih disebabkan heterogenitas data antar site (non-IID), terutama site B (recall normal di B hanya 0.51, normal di B banyak lari ke DR & glaucoma).

### Notebook 06: Training analysis (run tambahan, 1 seed)
Sumber: `outputs/06_training_analysis/results/training_behavior_corrected.csv`, `runs_summary.csv`, `history_*.csv`; kurva di `figures/training_curves_*.png`. GPU Tesla T4, batch 32, AMP fp16.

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

### Notebook 07: Error analysis, gerbang non-fundus, biaya inferensi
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
- Pola visual per gambar (misalnya cupping yang samar atau label yang meragukan) perlu dilihat manual. Lihat halaman review notebook 07b di bawah.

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

**Pola kesalahan per sumber gambar (notebook 07c, tanpa GPU, hanya dari CSV):**

| Kelompok (test) | Salah | Error rate | Catatan |
|---|---|---|---|
| A glaucoma, sumber 512×512 | 18/38 | 47% | 17 jadi normal, median confidence 0,99 |
| A glaucoma, sumber 256×256 | 4/78 | 5% | Fisher p = 1,8×10⁻⁷ vs baris atas |
| B DR, ARIA + STARE | 9/20 | 45% | sub-dataset lama MuReD |
| B DR, RFMiD | 2/34 | 6% | Fisher p = 0,001 vs baris atas |
| C glaucoma | 23/171 | 13% | satu resolusi, kesalahan lebih ragu (median confidence 0,82) |

- **A:** di train, semua gambar normal dan DR berasal dari sumber 512×512, sedangkan glaucoma 512 hanya ±11% dari kelompok itu. Ukuran gambar sendiri hilang saat preprocessing (semua jadi 256 lalu 224), tapi ciri sumber lain masih tersisa: setelah preprocessing, glaucoma 512 dan glaucoma 256 masih beda ketajaman (p = 0,02) dan noise (p = 0,0003). Dugaan: model sebagian memakai ciri sumber, sehingga glaucoma dari sumber 512 dianggap normal dengan sangat yakin. Penjelasan lain (glaucoma dari sumber itu memang lebih sulit) belum bisa disingkirkan.
- **B:** domain shift di dalam satu site. ARIA dan STARE sedikit di train dan karakter gambarnya beda dari RFMiD. n kecil.
- **C:** tidak ada penanda sumber, dan kesalahannya lebih ragu. Lebih cocok dengan kasus yang memang sulit (cupping ringan) daripada shortcut.
- Semua kelompok dibentuk setelah melihat hasil (post-hoc), satu model (seed 123). Detail dan batasan: `notebooks/07c_error_patterns.ipynb`, hasil di `outputs/07c_error_patterns/`.

**Review manual per gambar (notebook 07b, opsional):** form bagian 14 hanya meminta analisis yang mencari pola, dan itu sudah dipenuhi notebook 07 dan 07c. Tim memutuskan tidak mereview 90 kesalahan satu per satu. Halaman ini tetap tersedia kalau ingin memperkuat dugaan shortcut di A (misalnya cek 18 gambar A glaucoma ke normal). Isinya: halaman `outputs/07b_error_review/review/error_review.html` berisi 90 kesalahan, masing-masing dengan gambar setelah preprocessing, Grad-CAM kelas prediksi, Grad-CAM kelas asli, dan 3 contoh benar dari site dan kelas yang sama. Reviewer memilih kategori penyebab dan menulis catatan, lalu Export CSV. Kolom `analysis` di CSV itu siap ditempel ke `errors_for_review.csv`. File HTML berisi gambar dataset, jadi **tidak di-commit** (ada di `.gitignore`) dan dibagikan ke tim lewat jalur internal. Prediksi di halaman ini dicek ulang di CPU: 120/120 sama dengan notebook 07.

### Notebook 05b: FedAvg dengan 10 epoch lokal (eksperimen tambahan)
Sumber: `outputs/05b_fl_convergence_ep10/results/summary_all_settings_incl_04_05.csv` & `convergence_summary.csv`. Sama dengan notebook 05, kecuali **10 epoch lokal per round** dan maks 75 round. Dijalankan untuk melihat apakah skor FedAvg masih bisa naik setelah notebook 05.

| Training | Test A | Test B | Test C | **Rata-rata per site** | Gap closed |
|---|---|---|---|---|---|
| FedAvg 30 round, 1 epoch lokal (04) | 0.832 ± 0.048 | 0.623 ± 0.058 | 0.825 ± 0.024 | 0.760 ± 0.006 | 64.1 % |
| FedAvg konvergen, 2 epoch lokal (05) | 0.858 ± 0.036 | 0.660 ± 0.028 | 0.845 ± 0.012 | 0.788 ± 0.020 | 71.7 % |
| FedAvg konvergen, 10 epoch lokal (05b) | 0.883 ± 0.011 | 0.674 ± 0.015 | 0.855 ± 0.017 | **0.804 ± 0.004** | **76.2 %** |
| pooled | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | 0.891 ± 0.009 | 100 % |

![Semua setting](outputs/05b_fl_convergence_ep10/figures/all_settings_incl_04_05.png)

- Run berhenti sendiri di round 31, 49, 32 (round terbaik 21, 39, 22). Val sudah ±0.815 di round 30, hanya seed 123 yang naik setelahnya (+0.019).
- Paired per seed: vs FedAvg 30 round (04) +0.044 (p = 0.018), vs 2 epoch lokal (05) +0.016 (p = 0.30), vs pooled −0.087 (p < 0.001). n = 3 dan konfigurasi 05/05b dipilih setelah melihat hasil sebelumnya, jadi anggap eksplorasi.
- Lebih banyak training lokal per round memberi skor FL tertinggi dan paling stabil antar seed, dan site B tidak turun (0.674). Tapi gap ke pooled tetap ±0.09, dan B masih di bawah single-site B (0.751, recall normal B 0.56), jadi heterogenitas data antar site tetap jadi batas utama.
- Budget jauh di atas pooled (31–49 round × 10 epoch lokal), ±99–155 menit per seed di T4, komunikasi 3.0–4.8 GB per run. Hasil utama FL tetap notebook 04.

---

## Cara menjalankan

### Training (Kaggle)
1. Upload notebook dari `notebooks/` ke Kaggle.
2. Attach dataset (lihat `data/README.md`).
3. Settings: **Accelerator = GPU (T4 / P100)**, **Internet = ON** (untuk download pretrained weight).
4. Jalankan dulu dengan `QUICK_RUN = True` sebagai smoke test, lalu `QUICK_RUN = False` untuk run penuh lewat **Save Version → Save & Run All**.
5. Download hasil dari tab Output: `splits.csv`, `results/`, `figures/`, `best_model_for_app.pt` → extract zip ke `outputs/`, lalu pindahkan `best_model_for_app.pt` ke `app/models/<nomor>/`. Folder `cache/` dan `checkpoints/` tidak perlu di-download.

Run yang sudah selesai otomatis di-skip kalau notebook dijalankan ulang dengan output yang sama, jadi aman kalau sesi Kaggle terputus.

### App (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
App memakai model **pooled** (`app/models/03/best_model_for_app.pt`): prediksi + probabilitas, Grad-CAM, contoh gambar dari test set, dan ringkasan hasil eksperimen.
Deploy ke Streamlit Community Cloud dan cara menambah contoh gambar: lihat [`app/README.md`](app/README.md).

---

## Etika & keterbatasan
- Dataset A merupakan gabungan beberapa sumber → risiko shortcut learning, dicek lewat audit resolusi dan Grad-CAM.
- Tidak ada patient ID asli; pengelompokan near-duplicate dengan pHash adalah aproksimasi.
- Site C hanya berasal dari dua rumah sakit di Bangladesh, site B gabungan beberapa dataset publik (ARIA, STARE, RFMiD), dan tidak ada external test set dari sumber keempat.
- Site C tidak memiliki kelas cataract → *label skew* antar site.
- FedAvg tanpa differential privacy / secure aggregation bersifat *privacy-preserving secara arsitektur*, bukan jaminan privasi penuh.
- App tidak menyimpan gambar yang di-upload pengguna.

---

## Referensi dataset
Sitasi lengkap setiap dataset tercantum di [`data/README.md`](data/README.md) dan di bagian References laporan.

## Tim
Pembagian kerja dan log kontribusi: [`docs/contribution_log.md`](docs/contribution_log.md).
