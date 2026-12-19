"""
Ambil contoh gambar dari TEST split (splits_ABC.csv) untuk app/samples/.

Gambar test tidak pernah dipakai training atau pemilihan model, jadi aman dipakai sebagai contoh demo.
Gambar diperkecil (sisi terpanjang <= 1024 px) dan disimpan sebagai JPG supaya repo tetap ringan.

Contoh pemakaian (dari root repo):
    python app/make_samples.py \
        --a-dir "datasets/eye-diseases-classification/dataset" \
        --b-zip "datasets/Mured-images.zip" \
        --c-dir "datasets/Original Dataset/Original Dataset"

Site yang path-nya tidak diberikan akan dilewati. Hasil: app/samples/<site>_<label>_<n>.jpg + app/samples/samples.csv
"""
import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / 'outputs' / '02_prepare_ABC_dedup_split' / 'splits_ABC.csv'
OUT = ROOT / 'app' / 'samples'
MAX_SIDE = 1024

SOURCE = {
    'A': ('Eye Diseases Classification (Kaggle: gunavenkatdoddi/eye-diseases-classification)', 'ODbL 1.0'),
    'B': ('MuReD (Mendeley Data, DOI 10.17632/pc4mb3h8hz.2)', 'CC BY 4.0'),
    'C': ('Eye Disease Image Dataset, Faridpur (Mendeley Data, DOI 10.17632/s9bfhswzjb.1)', 'CC BY 4.0'),
}


def rel_after(path, marker):
    """Bagian path setelah `marker` (mis. '/dataset/' -> 'cataract/0_left.jpg')."""
    i = path.find(marker)
    return path[i + len(marker):] if i >= 0 else Path(path).name


def open_image(site, kaggle_path, args, zf):
    if site == 'A':
        return Image.open(Path(args.a_dir) / rel_after(kaggle_path, '/dataset/'))
    if site == 'B':
        name = Path(kaggle_path).name
        if zf is not None:
            member = next(n for n in zf.namelist() if n.endswith('/' + name) or n == name)
            return Image.open(io.BytesIO(zf.read(member)))
        return Image.open(Path(args.b_dir) / name)
    if site == 'C':
        return Image.open(Path(args.c_dir) / rel_after(kaggle_path, 'Original Dataset/'))
    raise ValueError(site)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a-dir', help='folder dataset A yang berisi subfolder per kelas (cataract/, ...)')
    ap.add_argument('--b-dir', help='folder gambar MuReD (images/)')
    ap.add_argument('--b-zip', help='atau: zip gambar MuReD')
    ap.add_argument('--c-dir', help='folder "Original Dataset" Faridpur yang berisi subfolder per kelas')
    ap.add_argument('--n', type=int, default=2, help='jumlah gambar per (site, kelas)')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    df = pd.read_csv(SPLITS)
    df = df[df['split'] == 'test']
    use = {'A': bool(args.a_dir), 'B': bool(args.b_dir or args.b_zip), 'C': bool(args.c_dir)}
    zf = zipfile.ZipFile(args.b_zip) if args.b_zip else None

    OUT.mkdir(parents=True, exist_ok=True)
    meta_path = OUT / 'samples.csv'
    old = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame()
    if len(old):
        old = old[~old['site'].isin([s for s, u in use.items() if u])]   # site yang dibuat ulang diganti
    rows = []
    for (site, label), g in df.groupby(['site', 'label']):
        if not use.get(site):
            continue
        pick = g.sample(n=min(args.n, len(g)), random_state=args.seed)
        for k, (_, r) in enumerate(pick.iterrows(), 1):
            with open_image(site, r['path'], args, zf) as im:
                im = im.convert('RGB')
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
                fname = f'{site}_{label}_{k}.jpg'
                im.save(OUT / fname, quality=95)
            rows.append({'file': fname, 'site': site, 'label': label, 'original_file': Path(r['path']).name,
                         'source': SOURCE[site][0], 'license': SOURCE[site][1]})
            print('saved', fname, '<-', Path(r['path']).name)
    meta = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values('file')
    meta.to_csv(meta_path, index=False)
    print(f'{len(rows)} gambar baru, total {len(meta)} contoh -> {OUT}')


if __name__ == '__main__':
    main()
