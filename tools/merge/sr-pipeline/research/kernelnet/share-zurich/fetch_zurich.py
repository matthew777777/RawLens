# SPDX-License-Identifier: GPL-3.0-or-later
"""Get the Zurich RAW-to-RGB Canon images needed by zurich_sample.py.

Unlike OpenImages (public S3 bucket, per-ID downloads), this dataset has no stable
direct-download URL: the authors distribute it via a request form (mirrors below).
So this helper either
  * prints the request/mirror links (--print-links, the default), or
  * downloads + extracts a direct archive URL you obtained there (--url).

Only `full_resolution/canon/*.jpg` (168 Canon frames, ~2 GB) is needed here.
"""
import argparse, glob, os, shutil, sys, tarfile, urllib.request, zipfile

LINKS = """\
Zurich RAW-to-RGB dataset (Ignatov et al., CVPRW 2019) -- request/mirror links:
  Request form (authors): https://docs.google.com/forms/d/e/1FAIpQLSdH6Pqdlu0pk2vGZlazqoRYwWsxN3nsLFwYY6Zc5-RUjw3SdQ/viewform
  Baidu Netdisk mirror:   https://pan.baidu.com/s/1NpJacIOowSsfsIgJZrmjKg?pwd=8sq1
  TeraBox mirror:         https://1024terabox.com/s/1_rYqk83J2RTFcva5KqgTVg
Download the archive, then either point zurich_sample.py at the extracted
full_resolution/canon folder, or re-run:  fetch_zurich.py --url <direct-archive-url> --out zurich_data
(Mirror links as listed in Zhang et al. ICCV2021 RAW-to-sRGB repo; unofficial.)
"""


def download(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f'downloading {url} -> {dst}')
    with urllib.request.urlopen(url) as r, open(dst, 'wb') as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    print(f'done: {os.path.getsize(dst)} bytes')


def extract(path, out):
    os.makedirs(out, exist_ok=True)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            try:
                t.extractall(out, filter='data')
            except TypeError:
                t.extractall(out)
    else:
        sys.exit(f'{path}: not a zip/tar archive; extract it manually and point the sampler at full_resolution/canon')
    print(f'extracted -> {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--url', default=None, help='direct archive URL (zip/tar) from the dataset page/mirror')
    ap.add_argument('--out', default='zurich_data', help='download/extract root')
    ap.add_argument('--print-links', action='store_true')
    a = ap.parse_args()
    if a.print_links or not a.url:
        print(LINKS)
        if not a.url:
            return
    name = os.path.basename(a.url.split('?')[0]) or 'zurich_archive'
    dst = os.path.join(a.out, 'downloads', name)
    if not os.path.exists(dst):
        download(a.url, dst)
    extract(dst, a.out)
    canon = sorted(glob.glob(os.path.join(a.out, '**', 'canon', '*.jpg'), recursive=True))
    if canon:
        print(f'found {len(canon)} Canon images; sampler folder: {os.path.dirname(canon[0])}')
    else:
        print('no canon/*.jpg found under --out; check the archive layout '
              '(expected .../full_resolution/canon/*.jpg)')


if __name__ == '__main__':
    main()
