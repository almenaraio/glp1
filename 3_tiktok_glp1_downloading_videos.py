# -*- coding: utf-8 -*-
"""
The communication of risks associated with GLP-1 receptor agonists: An LLM-powered content analysis of TikTok videos
Carlos A. Almenara et al.
"""

!pip install -U yt-dlp > /dev/null

import os, re, glob, time, json
import pandas as pd
import yt_dlp
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

# Load CSV files
csv_path    = '/content/drive/My Drive/GLP-1/tiktok_glp1_clean_df.csv'
failed_log  = '/content/drive/My Drive/GLP-1/failed_tiktok_urls.csv' # URLs of failed video downloads
output_dir  = '/content/drive/My Drive/GLP-1/VIDEOS/'
df = pd.read_csv(csv_path)
df.info()

# Clean URLs
urls_raw = df['postPage'].dropna().astype(str).tolist()
print(f"Found {len(urls_raw)} video URLs")
print("First 10 URLs:")
print(urls_raw[:10])

def clean_tiktok_url(u: str) -> str:
    u = u.strip()
    if not u:
        return ""
    # Ensure scheme
    if u.startswith('//'):
        u = 'https:' + u
    elif not u.startswith('http'):
        u = 'https://' + u
    # Normalize desktop domain and drop query params/fragments
    u = u.replace('m.tiktok.com', 'www.tiktok.com').replace('vm.tiktok.com', 'www.tiktok.com')
    u = u.split('?')[0].split('#')[0]
    # Keep only standard post URLs
    if '/video/' not in u:
        return ""
    return u

video_urls = [clean_tiktok_url(u) for u in urls_raw]
video_urls = [u for u in video_urls if u]                   # remove blanks
video_urls = list(dict.fromkeys(video_urls))                # de-duplicate (preserve order)
print(f"Found {len(video_urls)} unique TikTok post URLs after cleaning.")
print("Example URLs:", video_urls[:5])

# yt-dlp Options (make errors raise)
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

ydl_opts = {
    "outtmpl": os.path.join(output_dir, "%(uploader)s_%(id)s.%(ext)s"),
    "format": "bv*+ba/b[ext=mp4]/b",
    "merge_output_format": "mp4",
    "noplaylist": True,
    "ignoreerrors": False,                    # <-- IMPORTANT: let exceptions bubble
    "retries": 10,
    "fragment_retries": 10,
    "retry_sleep": {"http": 2, "fragment": 2, "extractor": 2},
    "concurrent_fragment_downloads": 1,
    "http_headers": {
        "User-Agent": UA,
        "Referer": "https://www.tiktok.com/",
        "Origin":  "https://www.tiktok.com",
    },
    "extractor_args": {
        "tiktok": {
            # Try one device first, then the other (order matters)
            "app_info": ["iphone", "android"],
            "use_safari_hls_formats": ["True"],
        }
    },
    "progress_with_newline": True,
    "quiet": False,
    "no_warnings": False,
}

# Batch + robust per-URL retry
# subset = video_urls[:3500] # in case you need to download in batches
failed, succeeded = [], []

def download_one(ydl, url, attempts=3):
    last_err = None
    for k in range(1, attempts + 1):
        try:
            # Use extract_info so exceptions are catchable (ignoreerrors=False)
            info = ydl.extract_info(url, download=True)
            if info:  # got something
                return True
        except Exception as e:
            last_err = str(e)
            print(f"  Attempt {k}/{attempts} failed: {last_err}")
            time.sleep(2 * k)
    failed.append({"url": url, "error": last_err})
    return False

print(f"Starting downloads: {len(video_urls)} URLs")

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    for i, url in enumerate(video_urls, start=1):
        print(f"\n[{i}/{len(video_urls)}] {url}")
        ok = download_one(ydl, url, attempts=3)
        if ok:
            succeeded.append(url)

# Report
print(f"\nCompleted. Successes: {len(succeeded)}  |  Failures: {len(failed)}")

if failed:
    pd.DataFrame(failed).to_csv(failed_log, index=False)
    print(f"Saved {len(failed)} failed URLs to: {failed_log}")
else:
    print("No failures recorded.")

# Count resulting MP4 files
mp4_files = glob.glob(os.path.join(output_dir, '*.mp4')) + glob.glob(os.path.join(output_dir, '*.MP4'))
print(f"Number of .mp4 files in the folder: {len(mp4_files)}")
