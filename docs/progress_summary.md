# Progress Final Project: Eye Disease Classification (sampai app Streamlit)

**COMP6826001 Deep Learning, BINUS University**
Status per 21 Desember 2026: **semua eksperimen training (notebook 01–06) dan app Streamlit selesai**. Notebook 07 (error analysis model app, gerbang non-fundus, biaya inferensi) juga selesai, dan gerbang non-fundus sudah aktif di app. Yang tersisa: user testing, AI Usage Log, dan technical report (lihat bagian 9).

> **Baru 21 Desember:** notebook 06 (kurva training lengkap untuk bagian 12 form) dan notebook 07 (error analysis, gerbang non-fundus, biaya inferensi) di bagian 4. Notebook 07b (halaman review kesalahan) dan 07c (pola kesalahan per sumber gambar) juga di bagian 4. App sekarang menolak gambar non-fundus (bagian 8).
>
> **Baru sejak update 19 Desember:** notebook 05b (FedAvg dengan 10 epoch lokal) di bagian 4 dan grafik baru di bagian 5.
>
> **Baru sejak update 15 Desember:** bagian 8 (app Streamlit: fitur, dokumentasi kode, hasil uji, cara jalanin dan deploy), lokasi file app di bagian 7, dan daftar to-do yang diperbarui di bagian 9.

Dokumen ini buat teman kelompok yang belum ikut dari awal: apa yang sudah dikerjakan, kenapa diputuskan begitu, hasilnya apa, dan apa artinya. Detail lengkap (konfigurasi, angka per seed dan per kelas, riwayat keputusan, masalah dan perbaikannya) ada di [`docs/progress_detail.md`](progress_detail.md). Detail teknis lain ada di [`README.md`](../README.md), [`data/README.md`](../data/README.md), dan [`docs/experiments_03_04.md`](experiments_03_04.md).

---

## 1. Ringkasan satu paragraf

Kita membangun CNN untuk mengklasifikasi citra fundus retina ke 4 kelas (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`). Di tahap 1, dengan satu dataset (A), **EfficientNet-B0 fine-tune** jauh lebih bagus dari CNN scratch (macro-F1 0.930 vs 0.839). Tapi waktu model itu dites ke dataset dari sumber lain (B dan C), skornya **anjlok ke ±0.3**. Artinya model yang dilatih di satu sumber data nggak bisa dipakai di tempat lain. Di tahap 2 kita bandingkan tiga cara training dengan 3 dataset: **single-site** (tiap site latih sendiri), **pooled** (semua data digabung), dan **Federated Learning** (site kolaborasi tanpa berbagi data). Hasilnya: pooled paling bagus secara rata-rata (0.891), FL ada di tengah (0.760–0.804, menutup ±64–76% gap), dan single-site paling jelek (±0.52). Model pooled sekarang dipakai di **app Streamlit** untuk demo prediksi dan Grad-CAM.

---

## 2. Istilah yang sering muncul

| Istilah | Arti singkat |
|---|---|
| **Site** | Satu sumber data (anggap satu rumah sakit). Di project ini: A, B, C. |
| **Single-site** | Model dilatih hanya dengan data satu site. Jadi *lower bound*. |
| **Pooled / centralized** | Semua data digabung lalu dilatih satu model. Jadi *upper bound*, tapi di dunia nyata sering nggak boleh karena privasi data pasien. |
| **Federated Learning (FL)** | Tiap site training di datanya sendiri, lalu cuma kirim **weight model** ke server. Server merata-rata weight-nya, lalu model gabungan dikirim balik. Data nggak pernah keluar dari site. |
| **FedAvg** | Algoritma FL dasar: rata-rata weight, dibobot jumlah data tiap site. |
| **FedProx** | FedAvg + penalti supaya model lokal nggak melenceng terlalu jauh dari model global. Dirancang untuk data antar site yang beda distribusi. |
| **Epoch lokal** | Berapa kali tiap client melatih datanya sendiri dalam satu round sebelum weight dikirim ke server. |
| **Round** | Satu siklus FL: kirim model → training lokal → agregasi. |
| **Non-IID** | Distribusi data antar site berbeda (kelas, kamera, populasi). Ini musuh utama FL. |
| **Macro-F1** | Rata-rata F1 semua kelas, dengan bobot sama per kelas. Dipakai karena kelasnya nggak seimbang. |
| **Rata-rata macro-F1 per site** | Metrik utama tahap 2: macro-F1 dihitung di test A, B, C masing-masing, lalu dirata-rata. |
| **Gap closed** | (FL − single) / (pooled − single). 0% = FL nggak lebih baik dari training sendiri, 100% = FL setara pooled. |
| **Seed** | Angka acak untuk inisialisasi training. Tiap eksperimen dijalankan 3× (seed 42, 123, 2024) supaya hasilnya bukan kebetulan, lalu dilaporkan **mean ± std**. |
| **Leakage** | Gambar yang sama atau hampir sama muncul di train dan test, sehingga skor test terlalu optimis. |
| **Shortcut learning** | Model belajar "ciri sumber gambar" (resolusi, format, kamera), bukan penyakitnya. |

---

## 3. Dataset

| Site | Dataset | Isi setelah cleaning | Catatan |
|---|---|---|---|
| **A** | Eye Diseases Classification (Kaggle, gunavenkatdoddi) | 3.867 gambar, 4 kelas | Gabungan beberapa dataset publik. Satu-satunya site yang punya **cataract**. |
| **B** | MuReD (Mendeley, CC BY 4.0) | 966 gambar: DR 357, glaucoma 119, normal 490 | Glaucoma diwakili label ODC (optic disc cupping) sebagai *proxy*. Nggak ada cataract. Test glaucoma cuma ±13 gambar. |
| **C** | Eye Disease Image Dataset, Faridpur (Mendeley, CC BY 4.0) | 3.514 gambar, 3 kelas (DR, glaucoma, normal) | Data rumah sakit mata di Bangladesh. Nggak ada cataract. |

**Keputusan label:** label space ikut dataset A (4 kelas). Kelas di B/C yang nggak ada di A dibuang. Akibatnya B dan C nggak punya cataract. Ini disengaja, karena justru mensimulasikan kondisi FL yang realistis (*label skew*).

**Riwayat pemilihan site B:** awalnya pakai dataset Sylhet (Kaggle), tapi ditolak dan diganti MuReD. Alasannya: kelas cataract-nya ternyata foto mata luar (bukan fundus), ada 250 gambar identik yang labelnya beda, semua gambar sudah di-resize ke 224×224 dan sebagian di-augmentasi pakai noise, dan asal-usulnya cuma dari deskripsi uploader. Kita juga sengaja pakai sumber resmi (Mendeley/DOI), bukan re-upload di Kaggle.

---

## 4. Yang sudah dikerjakan, per notebook

Semua notebook jalan di **Kaggle (GPU)**. Output (CSV, JSON, figure) ada di `outputs/<nomor notebook>/`, model terbaik di `app/models/<nomor>/`.

### Notebook 01: Dataset A saja (`01_datasetA_centralized.ipynb`)
**Tujuan:** pilih arsitektur dan setting training terbaik.

Langkah:
1. Audit data: duplikat, resolusi per kelas, format file.
2. **Dedup**: exact duplicate (MD5) dihapus. Near-duplicate dikelompokkan supaya nggak kepecah ke train dan test.
3. Split **70/15/15** pakai `StratifiedGroupKFold` (proporsi kelas terjaga, satu grup duplikat nggak nyebrang split). Split dikunci (`SPLIT_SEED = 42`) dan disimpan di `splits.csv`.
4. Lima eksperimen, masing-masing 3 seed:

| ID | Setup | Test macro-F1 |
|---|---|---|
| E1 | CNN scratch | 0.839 ± 0.004 |
| E2 | EfficientNet-B0 frozen | 0.856 ± 0.004 |
| **E3** | **EfficientNet-B0 full fine-tune** | **0.930 ± 0.009** |
| E4 | E3 tanpa augmentation | 0.929 ± 0.004 |
| E5 | E3 + class weight | 0.933 ± 0.005 |

5. Grad-CAM untuk melihat bagian gambar yang diperhatikan model.

**Kesimpulan:** transfer learning dengan fine-tune penuh menang jauh. Augmentation dan class weight efeknya kecil (masih dalam std). **E3 jadi konfigurasi standar** untuk semua notebook berikutnya.

⚠️ **Temuan penting (shortcut risk):** di dataset A, **semua** gambar DR dan normal berukuran 512×512, sedangkan cataract dan glaucoma kebanyakan 256×256, dan format filenya juga beda per kelas. Jadi model *bisa saja* mengenali sumber gambar, bukan penyakit. Ini yang mendorong tahap 2.

### Notebook 02: Siapkan data A + B + C (`02_prepare_ABC_dedup_split.ipynb`)
**Tujuan:** gabungkan tiga dataset dengan bersih dan adil.

- Harmonisasi label ke 4 kelas A (MuReD dibaca dari CSV label, kelas lain dibuang).
- **Dedup lintas site:** exact (MD5) + near-duplicate. Near-duplicate dicek dengan korelasi pola pembuluh darah (high-pass filter, threshold 0.92) karena perceptual hash biasa banyak salah di gambar fundus. Versi pertama dedup terlalu agresif (C sempat tinggal 999 dari 3.882 gambar), jadi threshold-nya dikalibrasi ulang di gambar asli. Di versi final C kehilangan 368 gambar, 350 di antaranya **duplikat persis yang labelnya beda kelas** (data noise dari sumbernya).
- Split per site 70/15/15 → `splits_ABC.csv`.
- **Audit leakage A:** 9 dari 556 gambar test (1,6%) punya pasangan near-duplicate di train. Ini batas bawah, karena A diduga juga berisi salinan hasil flip/noise yang belum terdeteksi.
- **Zero-shot test:** model terbaik notebook 01 (dilatih di A) dites langsung ke B dan C:

| Test di | A | B | C |
|---|---|---|---|
| Macro-F1 model A | 0.935 | **0.294** | **0.267** |

Model A memprediksi 88% gambar B sebagai DR. **Model single-site nggak generalize ke sumber lain**, dan ini motivasi utama untuk training multi-site.

### Notebook 03: Single-site vs Pooled (`03_singlesite_vs_pooled.ipynb`)
**Tujuan:** ukur batas bawah dan batas atas. Setting training = E3, 3 seed, dan setiap model dites di **ketiga** test set.

| Model dilatih di | Test A | Test B | Test C | **Rata-rata per site** |
|---|---|---|---|---|
| single_A | **0.929** | 0.308 | 0.330 | 0.522 |
| single_B | 0.229 | **0.751** | 0.581 | 0.520 |
| single_C | 0.196 | 0.486 | **0.925** | 0.536 |
| **pooled** | 0.912 | 0.847 | 0.914 | **0.891** |

**Kesimpulan:** tiap model single-site cuma jago di site-nya sendiri. Pooled bagus di semua site dan hampir nggak kehilangan performa di A (0.912 vs 0.929). Recall cataract di A tetap tinggi (0.954), padahal B dan C nggak punya cataract.

### Notebook 04: Federated Learning (`04_federated_fedavg.ipynb`)
**Tujuan:** kalau data nggak boleh digabung, seberapa dekat FL ke pooled?

- Simulasi FL manual di PyTorch, dengan A, B, C sebagai 3 client.
- **30 round × 1 epoch lokal.** Budget-nya setara pooled 30 epoch (tiap gambar dilihat jumlah kali yang sama), jadi perbandingannya adil.
- FedAvg (dibobot jumlah data) dan FedProx (μ = 0.01). Model dipilih berdasarkan rata-rata val macro-F1 per site.

| Training | Test A | Test B | Test C | **Rata-rata per site** | Gap closed |
|---|---|---|---|---|---|
| single-site (rata-rata) | – | – | – | 0.526 | 0 % |
| FedAvg | 0.832 | 0.623 | 0.825 | **0.760 ± 0.006** | **64.1 %** |
| FedProx | 0.830 | 0.643 | 0.818 | **0.764 ± 0.005** | **65.1 %** |
| pooled | 0.912 | 0.847 | 0.914 | 0.891 | 100 % |

**Kesimpulan:**
- FL jelas lebih baik dari training sendiri dan menutup ±2/3 gap ke pooled **tanpa berbagi data**.
- FedProx ≈ FedAvg (selisihnya di dalam std).
- **Site B dirugikan:** di FL B dapat 0.62–0.64, lebih rendah dari single_B (0.751). B cuma ±11,6% dari total data (966 dari 8.347 gambar, porsi yang sama di train), jadi bobotnya kecil saat agregasi.
- Recall cataract di A turun dari 0.95 (pooled) ke ±0.87. Dua dari tiga client nggak punya cataract.
- Biaya komunikasi ±2,9 GB per run.

*Catatan:* gap closed sempat dihitung per site dan angkanya aneh (+591%, −132%) karena di A dan C pooled ≈ single (penyebutnya hampir nol). Sudah dikoreksi jadi gap closed pada **rata-rata per site** (`gap_closed_corrected.csv`).

### Notebook 05: FL sampai konvergen (`05_fl_convergence.ipynb`, eksperimen tambahan)
**Pertanyaan:** di notebook 04, sebagian run mencapai val terbaik di round 22–27. Jangan-jangan FL cuma belum konvergen?

- FedAvg dengan maksimal 100 round dan **2 epoch lokal per round**, berhenti otomatis kalau val nggak naik 10 round berturut-turut. Setting lain sama dengan 04. Run pertama dengan 1 epoch lokal (cuma jumlah round yang berubah) sudah berhenti sendiri lewat early stopping, lalu notebook dijalankan ulang dengan 2 epoch lokal untuk mencari konvergensi. Yang disimpan dan dilaporkan adalah run 2 epoch lokal; hasil run 1 epoch lokal tidak disimpan.

| | Rata-rata per site | Gap closed |
|---|---|---|
| FedAvg 30 round (04) | 0.760 ± 0.006 | 64.1 % |
| FedAvg sampai konvergen (05) | 0.788 ± 0.020 | 71.7 % |
| pooled | 0.891 ± 0.009 | 100 % |

**Kesimpulan (hati-hati menafsirkan):**
- Semua run berhenti sendiri di round 28–45. Val sudah plateau di ±0.80–0.82 sejak ±round 20, dan cuma 1 dari 3 seed yang val-nya naik setelah round 30.
- Kenaikan +0.028 **nggak signifikan** (paired t-test, n = 3, p = 0.19). Sebagian kenaikan datang dari seed 123 yang di notebook 04 kebetulan berhenti terlalu dini.
- Jadi **sisa gap FL vs pooled (±0.10) terutama disebabkan heterogenitas data antar site (non-IID), bukan karena training kurang lama.** Site B tetap yang paling jelek: recall normal B cuma 0.51, banyak normal yang diprediksi DR atau glaucoma.
- Karena jumlah round dan epoch lokal sama-sama berubah, efek keduanya nggak bisa dipisahkan.
- Budget training di 05 lebih besar dari pooled, jadi hasil 05 dilaporkan sebagai eksperimen tambahan. **Hasil utama tetap notebook 04.**

### Notebook 05b: FedAvg dengan 10 epoch lokal (`05b_fl_convergence_ep10.ipynb`, eksperimen tambahan)
**Pertanyaan:** kalau tiap client training lebih lama per round, apakah skor FL masih bisa naik?

- Sama dengan notebook 05, kecuali **10 epoch lokal per round** dan maksimal 75 round. Hasil 05 nggak ditimpa, hasil 05b ada di `outputs/05b_fl_convergence_ep10/`.

| Training | Test A | Test B | Test C | **Rata-rata per site** | Gap closed |
|---|---|---|---|---|---|
| FedAvg 30 round, 1 epoch lokal (04) | 0.832 ± 0.048 | 0.623 ± 0.058 | 0.825 ± 0.024 | 0.760 ± 0.006 | 64.1 % |
| FedAvg konvergen, 2 epoch lokal (05) | 0.858 ± 0.036 | 0.660 ± 0.028 | 0.845 ± 0.012 | 0.788 ± 0.020 | 71.7 % |
| FedAvg konvergen, 10 epoch lokal (05b) | 0.883 ± 0.011 | 0.674 ± 0.015 | 0.855 ± 0.017 | **0.804 ± 0.004** | **76.2 %** |
| pooled | 0.912 ± 0.014 | 0.847 ± 0.004 | 0.914 ± 0.014 | 0.891 ± 0.009 | 100 % |

**Kesimpulan (hati-hati menafsirkan):**
- Ini skor FL tertinggi sejauh ini (0.804, gap tertutup 76%) dan paling stabil antar seed. Site B nggak turun, malah sedikit naik (0.674).
- Dibanding FedAvg 30 round (04), naiknya +0.044 dan konsisten di 3 seed (p = 0.018). Dibanding 2 epoch lokal (05), naiknya +0.016 dan nggak signifikan (p = 0.30).
- Tapi gap ke pooled masih ±0.09, dan B masih di bawah single-site B (0.751). Jadi lebih banyak training lokal membantu, tapi nggak menghapus masalah heterogenitas data antar site.
- Budget-nya jauh di atas pooled (round 31–49 × 10 epoch lokal, ±6 jam GPU untuk 3 seed), dan setting ini dipilih setelah melihat hasil 04 dan 05. Jadi ini eksplorasi, **hasil utama tetap notebook 04**.

### Notebook 06: Training analysis (`06_training_analysis.ipynb`, run tambahan 1 seed)
**Kenapa:** form final project bagian 12 minta training loss, validation loss, training metric, dan validation metric per epoch. Run lama nggak merekam training metric (dan val loss di 03–05), jadi semua setting dilatih ulang 1 seed dengan konfigurasi yang sama sambil dicatat. Sekalian dicatat memori GPU dan RAM untuk bagian 15.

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

---

### Notebook 07: Error analysis model app, gerbang non-fundus, biaya inferensi (`07_pooled_error_ood_cost.ipynb`)
**Kenapa:** form bagian 14 minta error analysis yang mencari pola untuk model yang dipakai, bagian 15 minta robustness dan biaya komputasi, dan app sebelumnya yakin salah untuk gambar random (meme diprediksi DR 100%).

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

### Notebook 07b dan 07c: review kesalahan dan pola per sumber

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

---

## 5. Gambaran besar hasil

![Perbandingan semua setting](../outputs/05b_fl_convergence_ep10/figures/all_settings_incl_04_05.png)

Urutan rata-rata macro-F1 per site:

**single-site (±0.52) < FedAvg/FedProx 30 round (±0.76) < FedAvg konvergen 2 epoch lokal (0.79) < FedAvg konvergen 10 epoch lokal (0.80) < pooled (0.89)**

Pesan utama untuk report:
1. Model yang dilatih di satu sumber data **nggak bisa dipercaya** di sumber lain (zero-shot ±0.3).
2. Menggabungkan data (pooled) menyelesaikan masalah itu, tapi di dunia nyata sering nggak boleh.
3. FL memberi sebagian besar manfaat pooled (±64–76% gap tertutup, tergantung lama training) **tanpa memindahkan data pasien**, dengan harga: site kecil (B) dan kelas yang cuma ada di satu site (cataract) dirugikan.

---

## 6. Keterbatasan yang wajib ditulis di report

- **Shortcut risk di dataset A**: resolusi dan format file berkorelasi dengan kelas, jadi skor A mungkin optimis.
- **Leakage A ≥ 1,6%**: A diduga berisi salinan hasil augmentasi yang belum semuanya terdeteksi.
- **Glaucoma di B pakai proxy ODC**, dan test glaucoma B cuma ±13 gambar, jadi metriknya nggak stabil.
- **3 seed** cukup untuk mean ± std, tapi kurang untuk uji statistik yang kuat.
- **FL disimulasikan di satu mesin**, tanpa differential privacy atau secure aggregation. Privasinya cuma dari arsitektur (data nggak dikirim), bukan jaminan formal.
- **Notebook 05 dan 05b** mengubah lebih dari satu variabel dan dipilih setelah melihat hasil sebelumnya, jadi statusnya eksplorasi.
- **Kurva training (notebook 06) cuma 1 seed** dan run ulang, jadi angka test-nya bisa sedikit beda dari run lama (selisih ≤ 0,02).
- **Di FL, sekitar 2% step training terlewat** karena AMP GradScaler dibuat ulang tiap round per client (±4,5% untuk site B). Berlaku juga untuk hasil utama notebook 04.
- **Gerbang non-fundus nggak sempurna**: 8% fundus site B ikut tertolak, dan data non-fundus untuk uji terbatas (CIFAR-10 di-upscale, gambar sintetis, 15 foto Kaggle).
- **Indikasi shortcut di A masih terlihat di model app**: glaucoma dari sumber 512×512 salah 47% (hampir semua jadi normal), dari sumber 256×256 cuma 5% (notebook 07c).
- **Bukan alat diagnosis medis.**

---

## 7. Lokasi file penting

| Butuh apa | Lokasi |
|---|---|
| Notebook | `notebooks/01_…` s.d. `notebooks/07c_…` |
| Tabel hasil (CSV) | `outputs/<notebook>/results/` (paling lengkap: `outputs/05b_fl_convergence_ep10/results/summary_all_settings_incl_04_05.csv`) |
| Figure untuk report | `outputs/<notebook>/figures/` (confusion matrix, Grad-CAM, heatmap lintas site, kurva konvergensi) |
| Model untuk app | `app/models/01` (E3, dataset A), `app/models/03` (**pooled, rekomendasi untuk app**), `app/models/04` (FL terbaik) |
| Detail dataset & lisensi | `data/README.md` |
| Detail protokol eksperimen 03–05 | `docs/experiments_03_04.md` |
| Log kontribusi (wajib di appendix report) | `docs/contribution_log.md` |
| Kode app | `app/app.py` (UI), `app/inference.py` (preprocessing, prediksi, Grad-CAM) |
| Contoh gambar di app | `app/samples/` (sumber dan lisensi di `samples.csv`, dibuat dengan `app/make_samples.py`) |
| Panduan app dan deploy | `app/README.md` |
| Tema app (light dan dark) | `.streamlit/config.toml` |

Dataset **nggak** ada di git (lihat `data/README.md` untuk link download).

---

## 8. Application (Streamlit)

Status: **app selesai, sudah dites di lokal, dan sudah online di Streamlit Community Cloud.** Link app: `[isi link app]`. Setelah push yang mengubah `inference.py`, app perlu di-**Reboot** lewat Manage app, karena modul lama bisa tertinggal di memori server (sempat muncul ImportError karena ini).

### Kenapa Streamlit
- Form minta aplikasi yang berjalan (working application) dengan UI. Streamlit cukup satu file Python, nggak perlu bikin API backend terpisah seperti FastAPI.
- Bisa di-hosting gratis lewat Streamlit Community Cloud langsung dari repo GitHub (repo kita public). Hugging Face Spaces sempat dipertimbangkan, tapi waktu dicek (Desember 2026) Streamlit di sana harus lewat Docker SDK dan opsi gratisnya terbatas.
- Model yang dipakai: **pooled** (`app/models/03/best_model_for_app.pt`), karena paling bagus secara rata-rata per site (0.891) dan satu-satunya yang bagus di ketiga site sekaligus. Di data masing-masing, model single-site sedikit lebih tinggi untuk A (0.929 vs 0.912) dan C (0.925 vs 0.914), tapi jauh lebih jelek di site lain. Di B pooled jauh unggul (0.847 vs 0.751).

### Fitur

| Tab | Isi |
|---|---|
| **Prediksi** | Upload gambar (JPG, PNG, TIF, BMP, maks. 15 MB) atau pilih dari **20 contoh test set** A, B, C (nggak pernah dipakai training). Hasil: kelas, confidence, label asli (kalau pakai contoh), penjelasan singkat kelas, probabilitas 4 kelas, dan **Grad-CAM** yang bisa dipilih per kelas plus persentase atensi di luar retina. |
| **Hasil eksperimen** | Ringkasan tiga angka (single-site 0.52, FL 0.76 sampai 0.80, pooled 0.89), tabel notebook 01, zero-shot notebook 02, perbandingan semua setting notebook 03–05, dan figure. |
| **Tentang model** | Model, dataset dan lisensi, keterbatasan. |

Pengaman yang ada di app:
- Disclaimer bahwa ini bukan alat diagnosis medis.
- Peringatan kalau model kurang yakin (confidence < 60% atau selisih kelas pertama dan kedua < 20 poin).
- **Gerbang non-fundus**: prediksi nggak ditampilkan kalau sudut gambar nggak gelap (citra fundus berbentuk lingkaran dengan latar hitam) atau fitur gambar terlalu jauh dari fitur fundus training (jarak Mahalanobis, file `app/models/03/ood_stats.npz` dari notebook 07). Pengguna bisa tetap melihat prediksi lewat centang "Tetap tampilkan prediksi", dengan peringatan.
- Peringatan tambahan kalau gambar lolos gerbang tapi warnanya nggak khas fundus (hampir seluruhnya gelap, nggak dominan merah/oranye, atau hampir grayscale).
- Panel "Detail pemeriksaan input": skor sudut gelap, jarak Mahalanobis, threshold, dan waktu proses.
- Error yang jelas untuk file terlalu besar atau file yang bukan gambar.
- Catatan otomatis kalau atensi Grad-CAM di luar retina > 30% (indikasi shortcut learning).

Tampilan: default **dark mode**. Bisa ganti ke Light atau System lewat menu titik tiga di kanan atas, lalu **Settings**. Pilihannya tersimpan di browser.

### Preprocessing sama persis dengan training
Crop border hitam (threshold 10) → pad jadi persegi → resize 256 → JPEG q95 → resize 224 → normalisasi ImageNet. Kodenya di `app/inference.py`. Ini penting: kalau beda sedikit saja, hasil app bisa nggak cocok dengan angka di notebook.

### Dokumentasi kode app

**Struktur folder**

```
app/
├── app.py            # UI Streamlit (3 tab). Entry point untuk deploy.
├── inference.py      # Logika model: load checkpoint, preprocessing, prediksi, Grad-CAM, cek fundus.
├── make_samples.py   # Script sekali jalan untuk mengambil contoh gambar dari test split.
├── requirements.txt  # Dependency app (torch versi CPU supaya ringan).
├── README.md         # Panduan app dan deploy.
├── models/
│   ├── 01/best_model_for_app.pt   # E3, dilatih di dataset A saja (notebook 01)
│   ├── 03/best_model_for_app.pt   # Pooled A+B+C (notebook 03), DIPAKAI di app
│   ├── 03/ood_stats.npz           # Statistik gerbang non-fundus (notebook 07)
│   └── 04/best_model_for_app.pt   # FL terbaik (notebook 04)
└── samples/          # 20 gambar contoh + samples.csv (site, label, file asli, sumber, lisensi)
.streamlit/config.toml  # Batas upload 15 MB, tema light dan dark.
```

**Alur satu prediksi**

```
gambar (upload / contoh)
  → preprocess()             crop_fundus() → jpeg_roundtrip() → resize 224 → normalisasi ImageNet
  → predict_with_gradcam()   softmax 4 kelas + Grad-CAM untuk kelas terpilih + fitur 1280 dimensi
  → input_gate()             sudut gelap + jarak Mahalanobis; kalau gagal, prediksi disembunyikan
  → fundus_check()           peringatan warna tambahan (hanya kalau lolos gerbang)
  → overlay_cam()            heatmap ditimpa ke gambar 224×224
  → cam_outside_ratio()      persentase atensi di luar area retina
```

**`app/inference.py`** (bisa di-import tanpa Streamlit, misalnya untuk testing atau notebook)

| Fungsi | Input → Output | Keterangan |
|---|---|---|
| `load_model(path)` | path `.pt` → `(model, meta)` | Bangun EfficientNet-B0 (torchvision, tanpa weight ImageNet), ganti `classifier[1]` jadi `Linear(…, 4)`, load `state_dict`, set `eval()`. `meta` = isi checkpoint selain weight. |
| `crop_fundus(img, thr=10, size=256)` | PIL → PIL 256×256 | Buang border hitam (piksel dengan nilai maks ≤ 10), pad jadi persegi, resize. |
| `jpeg_roundtrip(img, quality=95)` | PIL → PIL | Simpan dan buka ulang sebagai JPEG q95, meniru cache gambar waktu training. |
| `preprocess(img, meta)` | PIL → `(tensor 1×3×224×224, PIL 224)` | Gabungan langkah di atas + normalisasi pakai mean/std dari checkpoint. Gambar 224 dipakai untuk tampilan Grad-CAM. |
| `fundus_check(img)` | PIL → list pesan | Heuristik warna: porsi piksel gelap, dominasi warna merah, saturasi HSV. Hanya peringatan tambahan. |
| `dark_corner_frac(img)` | PIL → float 0–1 | Porsi piksel gelap (maks channel ≤ 20) di 4 sudut 16×16 dari gambar 128×128. |
| `load_ood(path)` | path `.npz` → dict atau `None` | Rata-rata fitur per kelas, matriks presisi, threshold Mahalanobis dan sudut gelap dari notebook 07. |
| `mahalanobis_score(feat, ood)` | fitur 1280 → float | Jarak Mahalanobis (kuadrat) minimum ke rata-rata kelas. |
| `input_gate(img, feat, ood)` | → dict | Skor, threshold, alasan penolakan, dan `accepted`. Tanpa `ood_stats.npz`, hanya cek sudut gelap (threshold default 0,10). |
| `predict_with_gradcam(model, x, target=None)` | tensor → `(probs, cam 7×7, idx kelas, fitur 1280)` | Hook di `model.features[-1]` (conv terakhir). Bobot channel = rata-rata gradien, CAM = ReLU(Σ bobot × aktivasi), dinormalisasi 0–1. Fitur = rata-rata spasial aktivasi layer yang sama. `target=None` berarti kelas dengan probabilitas tertinggi. |
| `overlay_cam(img224, cam, alpha=0.45)` | → PIL | Resize CAM ke 224, colormap JET, blend dengan OpenCV. |
| `cam_outside_ratio(img224, cam)` | → float 0–1 | Porsi total atensi yang jatuh di piksel background (bukan retina). |
| `list_samples(sample_dir)` | → list dict | Baca `samples/samples.csv`. |
| `CLASS_INFO` | dict | Nama tampilan + penjelasan singkat tiap kelas (bahasa Indonesia). |

**Format checkpoint** (`best_model_for_app.pt`, dibuat di notebook): dict dengan `state_dict`, `classes` (urutan 4 kelas), `mean`/`std` ImageNet, `cache_size` 256, `img_size` 224, `crop_threshold` 10, plus info `arch`, `mode`, `exp`, `tag` (`pooled_s123`, seed 123), `val_score` (0.908), `test_mean_per_site_f1` (0.901), dan `test_macro_f1` (0.925). Karena semua parameter preprocessing ikut tersimpan, app nggak perlu hard-code angka itu.

**`app/app.py`**
- Konstanta di atas file: `MODEL_PATH`, `LOW_CONF = 0.60`, `LOW_MARGIN = 0.20`, `HIGH_OUTSIDE = 0.30`, `MAX_UPLOAD_MB = 15`. Ubah di sini kalau mau ganti model atau ambang peringatan.
- `get_model()` pakai `@st.cache_resource`, jadi model cuma di-load sekali per server, bukan tiap klik.
- `get_samples()` dan `thumbnail()` pakai `@st.cache_data`.
- Contoh yang dipilih disimpan di `st.session_state['sample_file']` supaya nggak hilang saat app rerun.
- Kalau user pilih kelas lain di dropdown Grad-CAM, `predict_with_gradcam()` dipanggil ulang dengan `target` kelas itu.
- Tab hasil membaca CSV dan PNG langsung dari folder `outputs/`, jadi angka di app selalu sama dengan hasil notebook. Kalau file-nya nggak ada, app menampilkan keterangan, bukan error.
- Default dark mode diatur lewat skrip kecil (`st.iframe`, fallback ke `components.html` di Streamlit lama) yang menyimpan pilihan "Dark" di localStorage browser pada kunjungan pertama, karena Streamlit sendiri nggak punya opsi "default dark" (bawaannya ikut setelan sistem).

**`app/make_samples.py`**: ambil 2 gambar per kelas per site dari **test split** (`splits_ABC.csv`), perkecil (sisi terpanjang ≤ 1024 px), simpan sebagai JPG + `samples.csv`. Argumen: `--a-dir`, `--b-dir`/`--b-zip`, `--c-dir`, `--n`, `--seed`. Site tanpa path dilewati. B dan C nggak punya cataract, jadi totalnya 20 gambar.

### Hasil pengujian
- Semua 20 contoh, ketiga tab, ganti kelas Grad-CAM, dan mode upload sudah diklik: **jalan tanpa error**.
- **19 dari 20 contoh diprediksi benar.** Yang salah: `C_glaucoma_1`, diprediksi normal dengan confidence 96.6%. Contoh ini sengaja tetap ditampilkan supaya kelihatan model bisa salah walaupun yakin.
- Waktu proses: ±0,1–0,2 detik per gambar di CPU (pipeline lengkap 219 ms di CPU 2 thread menurut notebook 07).
- Gerbang non-fundus: 20/20 contoh lolos. Dua meme yang dulu diprediksi DR 100% dan glaucoma 86% sekarang ditolak.
- **Temuan untuk report:** satu contoh cataract dari dataset A punya atensi Grad-CAM di luar retina sampai **54%**, contoh A lain 4–22%, sedangkan contoh B dan C cuma 1–6%. Ini mendukung dugaan shortcut learning di dataset A (lihat temuan di notebook 01).

### Cara jalanin di lokal
Dari root repo:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

### Cara deploy (Streamlit Community Cloud)
1. Buka share.streamlit.io, pilih **Create app**.
2. Repo `Akira006/CNN-Eye-Diseases`, branch `main`, **Main file path** `app/app.py`.
3. **Advanced settings**: Python 3.12.
4. Kalau build gagal karena instalasi torch, ganti tiga baris torch di `app/requirements.txt` jadi `torch` dan `torchvision` biasa (detail di `app/README.md`).

---

## 9. Yang masih harus dikerjakan

Acuan sekarang adalah **form submit final project terbaru** (menggantikan brief awal). Deliverable: aplikasi dan technical report, **tanpa video**. Rubric: Data Preparation & Experimental Workflow 20%, Model Construction 20%, Model Behavior & Performance Analysis 20%, Real-World Suitability & Limitations 15%, Working Application 15%, AI Usage, Verification & Reflection 10%.

- **Application**: selesai, termasuk gerbang non-fundus. Sisa: cek app online setelah push, lalu taruh link app di `README.md`.
- **User testing** (form bagian 17): uji dengan pengguna nyata (usability, interpretasi hasil, kepuasan). Kalau nggak memungkinkan, metode pengganti harus disetujui dosen. Hasilnya harus asli.
- **AI Usage Log dan refleksi** (form bagian 20–22): tabel tool, tujuan, komponen, cara verifikasi, plus kesalahan AI yang ditemukan.
- **Error analysis** (form bagian 14): **selesai** lewat notebook 07 (pasangan tertukar, arah kesalahan, kualitas gambar dan Grad-CAM bukan penyebab) dan 07c (pola per sumber gambar). Untuk report, pakai `outputs/07c_error_patterns/figures/error_rate_by_source_group.png`. Review manual per gambar (07b) tidak wajib. Kolom `analysis` di `errors_for_review.csv` sengaja dibiarkan kosong.
- **Technical report** (struktur 10 bagian di form, termasuk AI Usage Declaration): semua bahan ada di dokumen ini. Angka dan tabel di bagian 3–5, keterbatasan di bagian 6, figure di `outputs/<notebook>/figures/`, detail app di bagian 8.
- **Contribution log**: tiap anggota isi kontribusinya di `docs/contribution_log.md`.

Deadline: Minggu, minggu ke-14, 23:59 WIB (telat −10%/hari). Kode dari luar wajib dicantumkan sumbernya.
