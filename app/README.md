# App Streamlit: klasifikasi penyakit mata

Prototipe aplikasi untuk Final Project COMP6826001. Upload citra fundus retina (atau pilih contoh) lalu lihat prediksi 4 kelas
(cataract, diabetic retinopathy, glaucoma, normal) + probabilitas + Grad-CAM.

> ⚠️ Bukan alat diagnosis medis.

## Fitur
- **Prediksi**: kelas, confidence, probabilitas tiap kelas, dan deskripsi singkat kelas.
- **Peringatan**: confidence rendah atau ambigu (< 60%, atau selisih dengan kelas kedua < 20 poin), dan input yang
  kemungkinan bukan citra fundus (cek heuristik warna/kecerahan).
- **Grad-CAM** untuk kelas mana pun, plus persentase atensi di luar area retina (indikator *shortcut learning*).
- **Contoh gambar** dari test set tiap dataset. Label aslinya ditampilkan supaya prediksi bisa dicek.
- **Hasil eksperimen**: ringkasan angka, tabel, dan grafik notebook 01–05 (dibaca dari `outputs/`).

## Struktur
```
app/
├── app.py              UI Streamlit
├── inference.py        load model, preprocessing (identik training), prediksi, Grad-CAM, cek input
├── make_samples.py     ambil contoh gambar dari test split -> app/samples/
├── requirements.txt    dependency untuk deploy (PyTorch CPU)
├── models/03/          model pooled (dipakai app)
└── samples/            contoh gambar + samples.csv (sumber & lisensi)
```

## Jalan di lokal
Dari root repo:
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Deploy ke Streamlit Community Cloud (gratis)
1. Push repo ke GitHub (pastikan `app/models/03/best_model_for_app.pt` ikut ter-commit, ±16 MB).
2. Buka https://share.streamlit.io → **Create app** → pilih repo, branch `main`, **Main file path** `app/app.py`.
3. **Advanced settings** → Python **3.12**.
4. Deploy. Dependency diambil dari `app/requirements.txt` (PyTorch versi CPU).

Kalau install PyTorch gagal di Community Cloud, hapus baris `--extra-index-url` dan ubah `torch==2.6.0+cpu` /
`torchvision==0.21.0+cpu` menjadi `torch` / `torchvision` biasa. Install-nya lebih besar dan lambat, tapi tetap
jalan.

## Menambah contoh gambar
Contoh diambil acak (seed tetap) dari **test split** (`outputs/02_prepare_ABC_dedup_split/splits_ABC.csv`).
Contoh dataset A (satu-satunya sumber **cataract**) perlu dataset A di lokal:
```bash
# download & extract Kaggle "gunavenkatdoddi/eye-diseases-classification" ke datasets/eye-diseases-classification/
python app/make_samples.py --a-dir "datasets/eye-diseases-classification/dataset"
```
Opsi lain: `--b-zip datasets/Mured-images.zip`, `--c-dir "datasets/Original Dataset/Original Dataset"`, `--n 2`.
Site yang tidak diberikan tidak diubah.

## Pemeriksaan input (gerbang non-fundus)
Model selalu memilih salah satu dari 4 kelas, termasuk untuk foto yang bukan fundus, sering dengan confidence tinggi. Karena itu prediksi baru ditampilkan kalau gambar lolos dua pemeriksaan (`input_gate` di `inference.py`):
1. **Sudut gelap.** Citra fundus punya bidang pandang bulat dengan sudut hitam.
2. **Jarak Mahalanobis** fitur 1280 dimensi (global average pooling layer terakhir) ke rata-rata fitur tiap kelas di data training. Aktif kalau `app/models/03/ood_stats.npz` ada. File ini dibuat oleh notebook 07.

Gambar yang tidak lolos tetap bisa diprediksi lewat centang "Tetap tampilkan prediksi", dengan peringatan. Tanpa `ood_stats.npz`, hanya pemeriksaan sudut gelap yang aktif (threshold default 0.10).

## Konsistensi preprocessing
`inference.preprocess` mengikuti pipeline training: crop border hitam (threshold 10) → pad persegi → resize 256
(bilinear) → JPG q95 → resize 224 → normalisasi ImageNet. Sudah dicek: probabilitas app untuk contoh B/C hampir sama
dengan probabilitas test yang disimpan notebook 03 (selisih kecil karena gambar contoh di-resize ke ≤1024 px).
