# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean, sharp training photos for the v2 networks (2026-12-20; user: "a dataset like Zurich, more paper-accurate").

The 2021 paper synthesises raw bursts from Zurich's Canon DSLR sRGB images (Bhat et al. pipeline: inverse ISP, noise, Bayer); its
licence (non-commercial) rules it out for shipped weights. Same recipe here on photos whose licence allows it:
  oi    Open Images (CC BY 2.0) validation + test splits: the full-resolution Flickr originals (OriginalURL), not the 1024 px copies.
  wm    Wikimedia Commons "Quality images", CC0 / public domain / CC BY only (no ShareAlike, no NC): Commons' own 2000 px renditions.
Each photo: min side >= --min-side, JPEG quality >= 85 (quantisation tables), then box-downscaled by an integer factor to ~--target px
(averaging removes JPEG blocks, demosaic and noise like the paper's downscaled sources), kept only if its fine-detail energy and its
noise estimate pass. Originals are never kept. Writes OUT/<src>_<id>.jpg (q 97) and OUT/manifest.tsv (source, id, author, licence,
page URL: the attribution CC BY needs).

  python -I build_hq_set.py OUT --src oi --n 8000      (downloaded files are untrusted data: run with -I, OUT outside this folder)
"""
import argparse, csv, io, itertools, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

UA = 'RawLens-dataset-builder/1.0 (training-photo collection; contact via project repository)'
OI_META = {'validation': 'https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv',
           'test': 'https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv'}
WM_API = 'https://commons.wikimedia.org/w/api.php'
WM_OK = ('cc0', 'public domain', 'pd', 'cc by 2.0', 'cc by 2.5', 'cc by 3.0', 'cc by 4.0', 'cc-by-2.0', 'cc-by-3.0', 'cc-by-4.0')


def get(url, timeout=60, tries=5):
    """GET with back-off on 429 / 503 (Retry-After when the server sends one)."""
    for i in range(tries):
        req = urllib.request.Request(url, headers={'User-Agent': UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or i == tries - 1:
                raise
            ra = e.headers.get('Retry-After', '')
            time.sleep(int(ra) if ra.isdigit() else 60 * (i + 1))


def jpeg_quality(im):
    """Rough IJG quality from the luma quantisation table (100 = none)."""
    q = getattr(im, 'quantization', None)
    if not q or 0 not in q:
        return 100
    t = np.array(q[0], np.float64)
    base = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87,
                     80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92,
                     95, 98, 112, 100, 103, 99], np.float64)
    s = float(np.mean(t[:64] * 100.0 / base)) if t.size >= 64 else 100.0   # IJG scale factor in %
    return 100 - s / 2 if s <= 100 else 5000 / s


def judge_and_shrink(data, min_side, target, min_q=85):
    im = Image.open(io.BytesIO(data))
    if im.format != 'JPEG' and im.format != 'PNG':
        return None, 'format'
    if im.format == 'JPEG' and jpeg_quality(im) < min_q:
        return None, 'jpeg quality'
    im = im.convert('RGB')
    w, h = im.size
    if min(w, h) < min_side:
        return None, 'small'
    f = max(1, int(round(min(w, h) / target)))   # integer box factor: the short side lands near target
    a = np.asarray(im, np.float32)[: h // f * f, : w // f * f]
    a = a.reshape(h // f, f, w // f, f, 3).mean((1, 3))
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
    hp = lum[1:-1, 1:-1] * 4 - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:]
    detail = float(np.percentile(np.abs(hp), 90))                      # textured share must exist (not a blurry / flat photo)
    d = (lum[:-1:2, :-1:2] - lum[1::2, :-1:2] - lum[:-1:2, 1::2] + lum[1::2, 1::2]) / 2   # 2x2 diagonal difference: noise floor
    noise = float(np.median(np.abs(d)) * 1.4826)
    if detail < 0.02:
        return None, 'soft'
    if noise > 0.006:
        return None, 'noisy'
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)), f'f{f} detail {detail:.3f} noise {noise:.4f}'


def oi_rows(meta_dir):
    os.makedirs(meta_dir, exist_ok=True)
    rows = []
    for split, url in OI_META.items():
        p = os.path.join(meta_dir, f'oi_{split}.csv')
        if not os.path.exists(p):
            open(p, 'wb').write(get(url, 300))
        with open(p, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                try:
                    size = int(r.get('OriginalSize') or 0)
                except ValueError:
                    size = 0
                rot = r.get('Rotation') or '0'
                if size >= 2_500_000 and rot in ('0', '0.0', '') and 'creativecommons.org/licenses/by/2.0' in (r.get('License') or ''):
                    rows.append(dict(src='oi', id=r['ImageID'], url=r['OriginalURL'], author=r.get('Author', ''),
                                     licence='CC BY 2.0', page=r.get('OriginalLandingURL', '')))
    rng = np.random.default_rng(20261220)
    rng.shuffle(rows)
    return rows


def wm_rows(n_max):
    """Yields candidates page by page (downloads start at once)."""
    cont = {}
    while True:
        rows = []
        q = dict(action='query', format='json', generator='categorymembers', gcmtitle='Category:Quality images', gcmtype='file',
                 gcmlimit='50', prop='imageinfo', iiprop='url|extmetadata|size|mime', iiurlwidth='1920', **cont)
        js = json.loads(get(WM_API + '?' + urllib.parse.urlencode(q)))
        for pg in js.get('query', {}).get('pages', {}).values():
            ii = (pg.get('imageinfo') or [{}])[0]
            em = ii.get('extmetadata', {})
            lic = (em.get('LicenseShortName', {}).get('value') or '').strip()
            low = lic.lower()
            tok = set(re.split(r'[\s\-_/]+', low))
            if ii.get('mime') != 'image/jpeg' or 'sa' in tok or 'nc' in tok or 'nd' in tok:   # ShareAlike / NonCommercial / NoDerivs out
                continue
            if not any(low.startswith(k) for k in WM_OK):
                continue
            if min(ii.get('width', 0), ii.get('height', 0)) < 2000:
                continue
            author = em.get('Artist', {}).get('value', '')
            rows.append(dict(src='wm', id=str(pg['pageid']), url=ii.get('thumburl') or ii['url'], author=author[:200].replace('\t', ' '),
                             licence=lic, page=ii.get('descriptionurl', '')))
        yield from rows
        if 'continue' not in js:
            break
        cont = {k: v for k, v in js['continue'].items()}
        time.sleep(2.0)   # polite to the API


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--src', choices=['oi', 'wm'], required=True)
    ap.add_argument('--n', type=int, default=8000, help='photos to keep')
    ap.add_argument('--min-side', type=int, default=0, help='minimum short side of the source (default oi 2400, wm 1300)')
    ap.add_argument('--target', type=int, default=0, help='short side after the integer downscale (default oi 1000, wm 1000)')
    ap.add_argument('--min-q', type=float, default=0, help='lowest JPEG quality kept (default oi 85, wm 75: Commons thumbnails)')
    ap.add_argument('--workers', type=int, default=1, help='parallel downloads (Flickr rate-limits: keep 1)')
    ap.add_argument('--delay', type=float, default=1.0, help='seconds between downloads per worker')
    a = ap.parse_args()
    min_side = a.min_side or (2400 if a.src == 'oi' else 1200)
    target = a.target or (1000 if a.src == 'oi' else 1280)   # wm: Commons' 1920 px rendition kept as is (training halves it)
    a.min_q = a.min_q or (85 if a.src == 'oi' else 75)
    os.makedirs(a.out, exist_ok=True)
    man = os.path.join(a.out, 'manifest.tsv')
    done = set()
    if os.path.exists(man):
        done = {l.split('\t')[1] for l in open(man, encoding='utf-8') if l.strip()}
    have = sum(1 for l in open(man, encoding='utf-8')) if os.path.exists(man) else 0
    rows = oi_rows(os.path.join(a.out, 'meta')) if a.src == 'oi' else wm_rows(4 * a.n)
    rows = (r for r in rows if r['id'] not in done)
    print(f'{have} kept already', flush=True)
    stats = {}

    def one(r):
        for attempt in range(4):
            try:
                time.sleep(a.delay)
                img, why = judge_and_shrink(get(r['url']), min_side, target, a.min_q)
                return r, img, why
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    return r, None, f'HTTP{e.code}'
                time.sleep(120 * (attempt + 1))   # rate limited: back off, then retry
            except Exception as e:   # dead links, bad files
                return r, None, type(e).__name__
        return r, None, 'HTTP429'

    with open(man, 'a', encoding='utf-8') as mf, ThreadPoolExecutor(a.workers) as ex:
        i = 0
        while have < a.n:
            chunk = list(itertools.islice(rows, 64))
            if not chunk:
                break
            for r, img, why in ex.map(one, chunk):
                key = why.split()[0] if img is None else 'kept'
                stats[key] = stats.get(key, 0) + 1
                if img is None or have >= a.n:
                    continue
                img.save(os.path.join(a.out, f"{r['src']}_{r['id']}.jpg"), quality=97, subsampling=0)
                mf.write('\t'.join([r['src'], r['id'], r['author'], r['licence'], r['page'] or r['url']]) + '\n')
                have += 1
            mf.flush()
            i += len(chunk)
            print(f'{i} tried, {have} kept, {stats}', flush=True)


if __name__ == '__main__':
    main()
