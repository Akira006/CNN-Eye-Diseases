# Progress Final Project — Eye Disease Classification (sampai tahap perbandingan training)

**COMP6826001 Deep Learning — BINUS University**
Status per 15 Desember 2026: **semua eksperimen training selesai (notebook 01–05)**. Yang tersisa: app, report, video.

Dokumen ini buat teman kelompok yang belum ikut dari awal: apa yang sudah dikerjakan, kenapa diputuskan begitu, hasilnya apa, dan apa artinya. Detail teknis lengkap ada di [`README.md`](../README.md), [`data/README.md`](../data/README.md), dan [`docs/experiments_03_04.md`](experiments_03_04.md).

---

## 1. Ringkasan satu paragraf

Kita membangun CNN untuk mengklasifikasi citra fundus retina ke 4 kelas (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`). Di tahap 1, dengan satu dataset (A), **EfficientNet-B0 fine-tune** jauh lebih bagus dari CNN scratch (macro-F1 0.930 vs 0.839). Tapi waktu model itu dites ke dataset dari sumber lain (B dan C), skornya **anjlok ke ±0.3**. Artinya model yang dilatih di satu sumber data nggak bisa dipakai di tempat lain. Di tahap 2 kita bandingkan tiga cara training dengan 3 dataset: **single-site** (tiap site latih sendiri), **pooled** (semua data digabung), dan **Federated Learning** (site kolaborasi tanpa berbagi data). Hasilnya: pooled paling bagus (0.891), FL ada di tengah (0.760–0.788, menutup ±64–72% gap), dan single-site paling jelek (±0.52).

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

### Notebook 01 — Dataset A saja (`01_datasetA_centralized.ipynb`)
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

### Notebook 02 — Siapkan data A + B + C (`02_prepare_ABC_dedup_split.ipynb`)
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

### Notebook 03 — Single-site vs Pooled (`03_singlesite_vs_pooled.ipynb`)
**Tujuan:** ukur batas bawah dan batas atas. Setting training = E3, 3 seed, dan setiap model dites di **ketiga** test set.

| Model dilatih di | Test A | Test B | Test C | **Rata-rata per site** |
|---|---|---|---|---|
| single_A | **0.929** | 0.308 | 0.330 | 0.522 |
| single_B | 0.229 | **0.751** | 0.581 | 0.520 |
| single_C | 0.196 | 0.486 | **0.925** | 0.536 |
| **pooled** | 0.912 | 0.847 | 0.914 | **0.891** |

**Kesimpulan:** tiap model single-site cuma jago di site-nya sendiri. Pooled bagus di semua site dan hampir nggak kehilangan performa di A (0.912 vs 0.929). Recall cataract di A tetap tinggi (0.954), padahal B dan C nggak punya cataract.

### Notebook 04 — Federated Learning (`04_federated_fedavg.ipynb`)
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
- **Site B dirugikan:** di FL B dapat 0.62–0.64, lebih rendah dari single_B (0.751). B cuma ±8% dari total data, jadi bobotnya kecil saat agregasi.
- Recall cataract di A turun dari 0.95 (pooled) ke ±0.87. Dua dari tiga client nggak punya cataract.
- Biaya komunikasi ±2,9 GB per run.

*Catatan:* gap closed sempat dihitung per site dan angkanya aneh (+591%, −132%) karena di A dan C pooled ≈ single (penyebutnya hampir nol). Sudah dikoreksi jadi gap closed pada **rata-rata per site** (`gap_closed_corrected.csv`).

### Notebook 05 — FL sampai konvergen (`05_fl_convergence.ipynb`, eksperimen tambahan)
**Pertanyaan:** di notebook 04, sebagian run mencapai val terbaik di round 22–27. Jangan-jangan FL cuma belum konvergen?

- FedAvg dengan maksimal 100 round, berhenti otomatis kalau val nggak naik 10 round berturut-turut. Setting lain sama persis dengan 04, termasuk local epoch tetap 1 supaya cuma satu variabel yang berubah.

| | Rata-rata per site | Gap closed |
|---|---|---|
| FedAvg 30 round (04) | 0.760 ± 0.006 | 64.1 % |
| FedAvg sampai konvergen (05) | 0.788 ± 0.020 | 71.7 % |
| pooled | 0.891 ± 0.009 | 100 % |

**Kesimpulan (hati-hati menafsirkan):**
- Semua run berhenti sendiri di round 28–45. Val sudah plateau di ±0.80–0.82 sejak ±round 20, dan cuma 1 dari 3 seed yang val-nya naik setelah round 30.
- Kenaikan +0.028 **nggak signifikan** (paired t-test, n = 3, p = 0.19). Sebagian kenaikan datang dari seed 123 yang di notebook 04 kebetulan berhenti terlalu dini.
- Jadi **sisa gap FL vs pooled (±0.10) terutama disebabkan heterogenitas data antar site (non-IID), bukan karena training kurang lama.** Site B tetap yang paling jelek: recall normal B cuma 0.51, banyak normal yang diprediksi DR atau glaucoma.
- Budget training di 05 lebih besar dari pooled, jadi hasil 05 dilaporkan sebagai eksperimen tambahan. **Hasil utama tetap notebook 04.**

---

## 5. Gambaran besar hasil

![Perbandingan semua setting](../outputs/05_fl_convergence/figures/all_settings_incl_04.png)

Urutan rata-rata macro-F1 per site:

**single-site (±0.52) < FedAvg/FedProx 30 round (±0.76) < FedAvg konvergen (0.79) < pooled (0.89)**

Pesan utama untuk report dan video:
1. Model yang dilatih di satu sumber data **nggak bisa dipercaya** di sumber lain (zero-shot ±0.3).
2. Menggabungkan data (pooled) menyelesaikan masalah itu, tapi di dunia nyata sering nggak boleh.
3. FL memberi sebagian besar manfaat pooled (±65–72% gap tertutup) **tanpa memindahkan data pasien**, dengan harga: site kecil (B) dan kelas yang cuma ada di satu site (cataract) dirugikan.

---

## 6. Keterbatasan yang wajib ditulis di report

- **Shortcut risk di dataset A**: resolusi dan format file berkorelasi dengan kelas, jadi skor A mungkin optimis.
- **Leakage A ≥ 1,6%**: A diduga berisi salinan hasil augmentasi yang belum semuanya terdeteksi.
- **Glaucoma di B pakai proxy ODC**, dan test glaucoma B cuma ±13 gambar, jadi metriknya nggak stabil.
- **3 seed** cukup untuk mean ± std, tapi kurang untuk uji statistik yang kuat.
- **FL disimulasikan di satu mesin**, tanpa differential privacy atau secure aggregation. Privasinya cuma dari arsitektur (data nggak dikirim), bukan jaminan formal.
- **Bukan alat diagnosis medis.**

---

## 7. Lokasi file penting

| Butuh apa | Lokasi |
|---|---|
| Notebook | `notebooks/01_…` s.d. `notebooks/05_…` |
| Tabel hasil (CSV) | `outputs/<notebook>/results/` (paling lengkap: `outputs/05_fl_convergence/results/summary_all_settings_incl_04.csv`) |
| Figure untuk report | `outputs/<notebook>/figures/` (confusion matrix, Grad-CAM, heatmap lintas site, kurva konvergensi) |
| Model untuk app | `app/models/01` (E3, dataset A), `app/models/03` (**pooled, rekomendasi untuk app**), `app/models/04` (FL terbaik) |
| Detail dataset & lisensi | `data/README.md` |
| Detail protokol eksperimen 03–05 | `docs/experiments_03_04.md` |
| Brief tugas | `docs/brief_COMP6826001_Final_Project.docx` |
| Log kontribusi (wajib di appendix report) | `docs/contribution_log.md` |

Dataset **nggak** ada di git (lihat `data/README.md` untuk link download).

---

## 8. Yang masih harus dikerjakan

Bobot dari brief: **Application 40% · Report 40% · Video 20%**.

1. **Application (Streamlit)**
   - Upload gambar fundus → preprocessing yang **identik** dengan training (crop border hitam → pad persegi → resize 256 → 224, normalisasi ImageNet) → prediksi 4 kelas + probabilitas + Grad-CAM.
   - Model default: pooled (`app/models/03`). Opsional: pilihan model untuk membandingkan model A / pooled / FL.
   - Validasi input (bukan gambar fundus, file rusak), disclaimer medis.
2. **Report (10–15 halaman, IEEE/APA)**: pendahuluan, dataset, metodologi (dedup, split, E1–E5, FL), hasil (tabel di atas), analisis (shortcut, non-IID, site B, cataract), keterbatasan, kesimpulan, appendix kontribusi.
3. **Video (< 5 menit)**: masalah → data → hasil utama (grafik bagian 5) → demo app.
4. **Contribution log**: tiap anggota isi kontribusinya di `docs/contribution_log.md`.

Deadline: Minggu, minggu ke-14, 23:59 WIB (telat −10%/hari). Kode dari luar wajib dicantumkan sumbernya.
