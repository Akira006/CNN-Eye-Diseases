# Eksperimen 03 & 04 — Single-site, Pooled, dan Federated Learning

## Pertanyaan riset
> Kalau tiga rumah sakit (site A, B, C) tidak boleh saling berbagi data pasien, apakah **Federated Learning (FL)** bisa mendekati performa model yang dilatih dengan **semua data digabung**?

## Site & kelas
| Site | Dataset | Kelas yang dimiliki |
|---|---|---|
| A | Eye Diseases Classification (Kaggle) | cataract, DR, glaucoma, normal |
| B | MuReD (single-label) | DR, glaucoma (ODC, proxy), normal |
| C | Eye Disease Image Dataset Faridpur | DR, glaucoma, normal |

Label space mengikuti A (4 kelas). Cataract **hanya ada di A** → *label skew* (non-IID) yang realistis.

## Notebook 03 — dua batas pembanding
| Setting | Data training | Peran |
|---|---|---|
| `single_A`, `single_B`, `single_C` | hanya data site itu sendiri | **Lower bound**: kondisi tanpa kolaborasi |
| `pooled` | A + B + C digabung di satu tempat | **Upper bound**: kondisi ideal, tapi melanggar privasi |

## Notebook 04 — Federated Learning
| Setting | Cara kerja |
|---|---|
| `fedavg` | Tiap round: server kirim model global → tiap site training 1 epoch di datanya sendiri → server merata-rata weight (bobot = jumlah data site). Data tidak pernah keluar dari site. |
| `fedprox` | Sama seperti FedAvg + penalti μ/2·‖w − w_global‖² saat training lokal, supaya model lokal tidak "melenceng" terlalu jauh ketika data antar site sangat berbeda (non-IID). |

Budget dibuat setara: pooled 30 epoch ≈ FL 30 round × 1 epoch lokal (tiap gambar dilihat jumlah kali yang sama).

## Protokol evaluasi (sama untuk 03 & 04)
- Data & split: `splits_ABC.csv` (notebook 02). Test set **tidak pernah** dipakai memilih model.
- Model: EfficientNet-B0 ImageNet, full fine-tune (= E3 notebook 01), head 4 kelas di semua setting.
- 3 seed → mean ± std. Selisih yang masih di dalam std = "setara".
- Seleksi checkpoint: single-site → val site sendiri; pooled & FL → **rata-rata val macro-F1 per site**.
- **Matriks lintas site**: setiap model dites di test A, B, dan C.
- **Metrik utama: rata-rata macro-F1 per site** (macro-F1 atas kelas yang ada di site itu; A: 4, B & C: 3). Pelengkap: macro-F1 test gabungan, ROC-AUC, recall/specificity per kelas.
- **Analisis cataract**: recall cataract di test A + porsi prediksi "cataract" yang salah di B/C.
- **Gap closed** (metrik utama): (FL − rata-rata single-site) / (pooled − rata-rata single-site), dihitung pada rata-rata macro-F1 per site. 100% = FL menyamai pooled; 0% = FL tidak lebih baik dari training sendiri. Versi per site hanya dihitung kalau pooled − single_X > 0.02 (di A & C pooled ≈ single sehingga rasio per site meledak).

## Ekspektasi
single-site < FL ≤ pooled. FL bisa jatuh di bawah single-site kalau non-IID-nya parah (mis. B & C menarik model global menjauh dari cataract) — itu temuan, bukan kegagalan.

## Keterbatasan yang perlu ditulis
- Test glaucoma site B kecil (±13 gambar) → metrik glaucoma B tidak stabil.
- ODC (optic disc cupping) dipakai sebagai proxy glaucoma.
- Dataset A diduga berisi augmentasi (flip/noise); audit kebocoran split A (1,6%) adalah batas bawah → skor absolut test A mungkin optimistis. Perbandingan antar setting tetap adil karena test set sama.
- FL disimulasikan di satu mesin; FedAvg tanpa differential privacy/secure aggregation = *privacy-preserving secara arsitektur*, bukan jaminan privasi.

## Eksperimen tambahan — notebook 05 (FL sampai konvergen)
- Motivasi: di notebook 04, 4 dari 6 run mencapai val terbaik di round 22–27 dari 30 → FL mungkin belum konvergen.
- Setting `fedavg_long`: identik FedAvg notebook 04, kecuali maks 100 round, cosine LR sepanjang 100 round, early stopping patience 10 round, dan **2 epoch lokal per round**.
- Local epoch: Run pertama dengan 1 epoch lokal (cuma jumlah round yang berubah) sudah berhenti sendiri lewat early stopping, lalu notebook dijalankan ulang dengan 2 epoch lokal untuk mencari konvergensi. Yang disimpan dan dilaporkan adalah run 2 epoch lokal; hasil run 1 epoch lokal tidak disimpan. Akibatnya dua variabel berubah sekaligus (jumlah round dan epoch lokal), dan epoch lokal lebih besar bisa menambah client drift di data non-IID.
- Budget training > pooled → dilaporkan sebagai *upper estimate* FedAvg / ablation, bukan pengganti hasil utama notebook 04.
- Output: `convergence_summary.csv` (round terbaik, kenaikan val setelah round 30), `convergence_val_curves.png`, tabel gabungan semua setting + gap closed.
- Interpretasi: naik jelas → sebagian gap FL vs pooled karena kecepatan konvergensi; hampir sama → gap karena heterogenitas data antar site.

## Eksperimen tambahan: notebook 05b (10 epoch lokal)
- Motivasi: notebook 05 (2 epoch lokal) berhenti lewat early stopping paling lambat di round 45. Pertanyaannya, apakah skor FedAvg masih bisa naik kalau tiap client training lebih lama per round.
- Setting: identik notebook 05, kecuali `LOCAL_EPOCHS = 10` dan `ROUNDS = 75` (cosine LR sepanjang 75 round). Patience tetap 10 round.
- Output disimpan di `outputs/05b_fl_convergence_ep10/` (zip asli bernama `05_fl_convergence_20261220_1507.zip`), hasil notebook 05 tidak ditimpa. Tabel gabungan semua setting: `summary_all_settings_incl_04_05.csv`.
- Dibanding notebook 05 yang berubah epoch lokal dan batas round; dibanding notebook 04 yang berubah epoch lokal, jumlah round, dan patience. Budget jauh di atas pooled, jadi hasilnya eksplorasi, bukan pengganti hasil utama notebook 04.
