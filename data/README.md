# Dataset

Dataset **tidak** disimpan di repo. Semua training berjalan di Kaggle dengan dataset di-attach ke notebook.

| Site | Dataset | Sumber | Kelas yang dipakai | Lisensi |
|---|---|---|---|---|
| **A** | Eye Diseases Classification (EDC) | Kaggle: https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification | cataract, diabetic_retinopathy, glaucoma, normal | ODbL (cek ulang di halaman Kaggle) |
| **B** | Multi-Label Retinal Diseases (MuReD) — Rodriguez, Al-Marzouqi, Liatsis (Khalifa Univ.), arXiv 2207.02335 | Mendeley Data: https://data.mendeley.com/datasets/pc4mb3h8hz/2 — DOI 10.17632/pc4mb3h8hz.2 | gambar **single-label** DR, ODC (→ `glaucoma`, proxy), NORMAL. **Tidak ada cataract.** | CC BY 4.0 |
| **C** | Eye Disease Image Dataset (Faridpur, Bangladesh — Sharmin et al., *Data in Brief* 57, 2024, 110979) | Mendeley Data: https://data.mendeley.com/datasets/s9bfhswzjb/1 — DOI 10.17632/s9bfhswzjb.1 | Diabetic Retinopathy, Glaucoma, Healthy (→ `normal`). **Tidak ada cataract.** | CC BY 4.0 |
| cadangan | Bajwa Hospital (Multi Eye Disease Dataset), India | Mendeley Data: https://data.mendeley.com/datasets/rgwpd4m785/3 | normal, cataract, glaucoma (±100/kelas) | CC BY 4.0 |

## Catatan per dataset

**A — EDC**
- 4.217 gambar, gabungan beberapa sumber publik (IDRiD, "Ocular Recognition"/ODIR, HRF, retinal_dataset, DRIVE).
- Karena sudah berisi ODIR, **ODIR-5K tidak dipakai** sebagai site lain (overlap).
- Diketahui ada duplikat → dedup (MD5 + pHash) wajib sebelum split.

**B — MuReD** (menggantikan dataset Sylhet `mahin661/...`)
- Gabungan ARIA, STARE, dan split training RFMiD; 2.208 gambar setelah gambar paling buram dibuang; 20 label **multi-label**.
- Label ada di `train_data.csv` & `val_data.csv` (bukan nama folder) → kedua CSV **wajib** ikut di-upload ke Kaggle bersama folder gambar.
- Tidak ada split test resmi (hanya train/val) — notebook 02 mengabaikan split bawaan dan membuat split 70/15/15 sendiri.
- Hanya gambar dengan **tepat satu** label dari DR / ODC / NORMAL yang dipakai. ODC (*optic disc cupping*) = tanda glaucoma, bukan diagnosis pasti → ditulis sebagai proxy.
- Alasan Sylhet tidak dipakai: kelas cataract berisi foto mata luar (bukan fundus), ada gambar augmentasi ber-noise, 250 gambar identik dengan label berbeda, semua sudah di-resize 224×224, asal-usul hanya dari deskripsi uploader.

**C — Faridpur**
- Pakai folder **Original** saja (abaikan folder augmented ±16k gambar).
- Tidak ada di Kaggle sebagai dataset resmi → download **Original Dataset.zip** dari Mendeley.
- Zip asli **tidak bisa langsung di-upload ke Kaggle**: folder `Central Serous Chorioretinopathy [Color Fundus]` memakai karakter `[ ]` yang ditolak Kaggle.
  Solusi: buat zip berisi 3 folder yang dipakai saja → `eye-disease-faridpur-original_3class.zip` (Diabetic Retinopathy 1.509, Glaucoma 1.349, Healthy 1.024 = 3.882 gambar), upload sebagai **private Kaggle dataset** dengan nama yang mengandung `faridpur` (mis. `eye-disease-faridpur-original`).
- Studi lain menemukan grup duplikat dengan label berbeda → dedup wajib.
- Tidak punya kelas cataract → menghasilkan *label skew* alami di skenario FL.

## Checklist sebelum eksperimen multi-site (notebook 02)
- [ ] Dedup lintas A+B+C sekaligus (exact + near-duplicate)
- [ ] Harmonisasi nama kelas (`Healthy` → `normal`, dst.)
- [ ] Preprocessing seragam (crop border, pad, resize)
- [ ] Test set per site di-hold out, sama untuk single-site / pooled / FL

## Sitasi
Cantumkan sitasi setiap dataset di bagian References report (IEEE/APA) sesuai syarat lisensi atribusi.
