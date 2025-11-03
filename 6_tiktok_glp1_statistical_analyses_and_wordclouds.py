# -*- coding: utf-8 -*-
"""
The communication of risks associated with GLP-1 receptor agonists: An LLM-powered content analysis of TikTok videos
Carlos A. Almenara et al.
"""

import os
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import re
import string
import random
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud, STOPWORDS
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

path_dir = '/content/drive/My Drive/GLP-1/FINAL_DATASET/'
output_dir = '/content/drive/My Drive/GLP-1/RESULTS/'
file_path = os.path.join(path_dir, 'tiktok_glp1_final_dataset.parquet')

# --- Load dataset ---
df = pd.read_parquet(file_path)
df.info()

"""**DESCRIPTIVE STATISTICS**"""

# Count unique usernames
users_count = df['username'].nunique(dropna=True)
print(users_count)

# Printing minimum and maximum dates
s = pd.to_datetime(df['uploadedAtFormatted'], errors='coerce', utc=True)

min_dt = s.min()
max_dt = s.max()

print("Min date:", None if pd.isna(min_dt) else min_dt.date())
print("Max date:", None if pd.isna(max_dt) else max_dt.date())

# --- Columns to summarize ---
cols = ['views', 'likes', 'comments', 'shares', 'bookmarks', 'duration', 'video_age_days']

# Coerce to numeric (handles strings like "1,234" or non-numeric → NaN)
for c in cols:
    if df[c].dtype.kind not in "biufc":  # not already numeric
        df[c] = (
            df[c].astype(str)
                 .str.replace(",", "", regex=False)
        )
    df[c] = pd.to_numeric(df[c], errors='coerce')

# --- Build summary table ---
summary = pd.DataFrame(index=cols)
summary['count']   = df[cols].count()
summary['missing'] = df[cols].isna().sum()
summary['zeros']   = (df[cols] == 0).sum()
summary['sum']     = df[cols].sum()
summary['mean']    = df[cols].mean()
summary['std']     = df[cols].std(ddof=1)
summary['min']     = df[cols].min()
summary['25%']     = df[cols].quantile(0.25)
summary['median']  = df[cols].median()
summary['75%']     = df[cols].quantile(0.75)
summary['max']     = df[cols].max()

# Derived metrics
summary['range'] = summary['max'] - summary['min']
summary['IQR']   = summary['75%'] - summary['25%']
summary['CV']    = summary['std'] / summary['mean']  # Coefficient of Variation
summary['skew']  = df[cols].skew()
summary['kurt']  = df[cols].kurt()

# Order columns nicely
summary = summary[
    ['count','missing','zeros','sum','mean','std','min','25%','median','75%','max','range','IQR','CV','skew','kurt']
]

# Optional: round for display
summary_rounded = summary.round(2)

# Display
print("Descriptive statistics for engagement metrics:")
display(summary_rounded)

summary_rounded.to_csv(os.path.join(output_dir, 'summary_statistics_whole_dataset.csv'), index=True)
print(f"Descriptive statistics exported to: {os.path.join(output_dir, 'summary_statistics_whole_dataset.csv')}")

"""**Followers/Following counts**"""

# Parse dates and sanitize inputs ---
# Ensure date column is datetime
df['uploadedAtFormatted'] = pd.to_datetime(df['uploadedAtFormatted'], errors='coerce')

# Keep rows with a valid username
df = df.dropna(subset=['username'])

# Coerce followers/following to numeric (handle None, "None", commas, spaces)
for col in ['followers', 'following']:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(r'[,\s]', '', regex=True)  # remove commas/spaces
        .replace({'None': np.nan, 'nan': np.nan})  # treat string "None"/"nan" as NaN
    )
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype('int64')

# Keep the latest info per user ---
# Sort so the last row per user is the most recent
df_sorted = df.sort_values(['username', 'uploadedAtFormatted'], ascending=[True, True])

# Take the latest row for each username
latest = df_sorted.drop_duplicates(subset='username', keep='last').copy()

# Check unique users
print("Unique users in latest snapshot:", latest['username'].nunique())

# Define function
def summarize(col):
    s = latest[col]
    return {
        'count_users': int(latest.shape[0]),
        'total': int(s.sum()),
        'mean': float(s.mean()),
        'std': float(s.std(ddof=1)) if len(s) > 1 else float('nan')  # sample SD
    }

followers_stats = summarize('followers')
following_stats = summarize('following')

# Combine neatly
follow_stats = pd.DataFrame([followers_stats, following_stats], index=['followers', 'following'])

print(follow_stats.round(2))

"""**COMPARISONS (RISK INFORMATION vs NO RISK INFORMATION)**"""

metrics = ['views', 'likes', 'comments', 'shares', 'bookmarks', 'followers', 'following', 'duration', 'video_age_days']
df = df[df['risk'].isin([0,1])].copy()

# Descriptives
def geom_mean_log1p(x): return np.expm1(np.mean(np.log1p(x)))
rows = []
for m in metrics:
    for g in [0,1]:
        x = df.loc[df['risk']==g, m].dropna()
        rows.append({
          'metric': m, 'risk': g, 'n': x.size,
          'median': np.median(x), 'IQR': np.subtract(*np.percentile(x, [75,25])),
          'pct_zero': (x==0).mean(),
          'geom_mean': geom_mean_log1p(x)
        })
desc = pd.DataFrame(rows)
print(desc)

desc.to_csv(os.path.join(output_dir, 'descriptives_for_comparison_tests.csv'), index=True)
print(f"Comparison tests exported to: {os.path.join(output_dir, 'descriptives_for_comparison_tests.csv')}")

# Mann–Whitney U + Hodges–Lehmann + CLES
def hodges_lehmann(x,y):
    # Fast approximation via pairwise medians on subsample if huge; here full:
    diffs = x.values[:,None] - y.values[None,:]
    return np.median(diffs)

def cles_from_u(u, nx, ny):  # AUC = U/(nx*ny)
    return u / (nx*ny)

tests = []
for m in metrics:
    x = df.loc[df['risk']==1, m].dropna()
    y = df.loc[df['risk']==0, m].dropna()
    U, p = stats.mannwhitneyu(x, y, alternative='two-sided')
    hl = hodges_lehmann(x, y)
    cles = cles_from_u(U, x.size, y.size)
    tests.append({'metric': m, 'U': U, 'p_raw': p, 'HL_median_diff': hl, 'CLES': cles})
tests = pd.DataFrame(tests)
tests['p_FDR'] = multipletests(tests['p_raw'], method='fdr_bh')[1]

# Format p-values to 4 decimals for display
tests['p_raw'] = tests['p_raw'].round(4)
tests['p_FDR'] = tests['p_FDR'].round(4)
print(tests)

tests.to_csv(os.path.join(output_dir, 'comparison_tests.csv'), index=True)
print(f"Comparison tests exported to: {os.path.join(output_dir, 'comparison_tests.csv')}")

"""**WORDCLOUDS**"""

# --- Output image params (edit these) ---
IMG_WIDTH  = 2400   # pixels
IMG_HEIGHT = 1600   # pixels
IMG_DPI    = 600    # dots per inch when saving
IMG_FORMAT = 'png'  # 'png', 'jpg', 'pdf', 'svg'

# --- Pastel palette ---
PASTEL_COLORS = [
    "#FFB3BA","#FFDFBA","#FFFFBA","#BAFFC9","#BAE1FF",
    "#EAD5E6","#D7F9F1","#F1E3FF","#CDEAC0","#B5EAEA",
    "#FFD1DC","#E2F0CB","#C7CEEA","#FFF1BA","#FFDAC1"
]
def pastel_color_func(word, font_size, position, orientation, random_state=None, **kwargs):
    return random.choice(PASTEL_COLORS)

# --- Cleaning helper ---
def clean_text(s: str, for_title: bool = False) -> str:
    if not isinstance(s, str):
        s = str(s) if s is not None else ""
    s = s.lower()
    if for_title:
        # Normalize GLP-1 variants
        s = re.sub(r'glp[\s\-]*1', 'glp1', s)
    # remove URLs, mentions, hashtags
    s = re.sub(r'http\S+|www\.\S+', ' ', s)
    s = re.sub(r'[@#]\w+', ' ', s)
    # remove punctuation
    s = s.translate(str.maketrans('', '', string.punctuation))
    # collapse whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# Add domain-specific stopwords (let's keep them empty by now)
extra_stops_common = set([
    # 'tiktok','video','http','https','www','com'
])
extra_stops_title = set([
    # 'glp','glp1','wegovy','ozempic','semaglutide'
])

# --- Core function: build WC + CSV for a column ---
def build_wc_and_csv_for_column(
    df: pd.DataFrame,
    column: str,
    for_title: bool,
    out_dir: str,
    img_w: int,
    img_h: int,
    img_dpi: int,
    img_fmt: str,
    extra_stopwords: set = None
):
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in the dataset.")

    text_series = df[column].dropna().map(lambda s: clean_text(s, for_title=for_title))
    full_text = " ".join(text_series.tolist())

    # Stopwords
    stopwords = set(STOPWORDS)
    if extra_stopwords:
        stopwords.update(extra_stopwords)

    # Generate word cloud (Top-50)
    wc = WordCloud(
        width=img_w,
        height=img_h,
        background_color="white",
        max_words=50,
        stopwords=stopwords,
        collocations=False,
        prefer_horizontal=0.9,
        random_state=42
    ).generate(full_text)

    # Recolor with pastels & save image
    wc.recolor(color_func=pastel_color_func, random_state=42)
    img_name = f'wordcloud_{column}_top50.{img_fmt}'
    img_path = os.path.join(out_dir, img_name)
    plt.figure(figsize=(img_w/img_dpi, img_h/img_dpi), dpi=img_dpi)
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0.1)
    plt.savefig(img_path, dpi=img_dpi, format=img_fmt, bbox_inches='tight', pad_inches=0.1)
    plt.show()
    print(f"[{column}] Saved word cloud to: {img_path}")

    # --- Get exact counts using WordCloud's own parser to avoid tokenization mismatches ---
    wc_counter = WordCloud(
        stopwords=stopwords,
        collocations=False,
        random_state=42
        # Note: default regexp r"\w[\w']+" includes digits, matching WC behavior (so 'glp1' counts correctly)
    )
    freqs = wc_counter.process_text(full_text)  # dict: word -> absolute count

    # Extract Top-50 (same set/order as the cloud)
    wc_ranked = sorted(wc.words_.items(), key=lambda x: x[1], reverse=True)
    wc_words_ordered = [w for w, _ in wc_ranked]

    total_tokens = sum(freqs.values()) if freqs else 1
    rows = []
    for rank, word in enumerate(wc_words_ordered, start=1):
        cnt = freqs.get(word, 0)
        rel = cnt / total_tokens
        wc_weight = wc.words_.get(word, 0.0)  # normalized WC importance (0–1)
        rows.append({
            'rank': rank,
            'word': word,
            'count': cnt,
            'relative_frequency': rel,
            'wc_weight': wc_weight
        })

    top50_df = pd.DataFrame(rows, columns=['rank','word','count','relative_frequency','wc_weight'])
    csv_path = os.path.join(out_dir, f'{column}_top50_words.csv')
    top50_df.to_csv(csv_path, index=False)
    print(f"[{column}] Saved Top-50 words CSV to: {csv_path}")

# Filter the DataFrame to include only rows where 'risk' is equal to 1.
filtered_df = df[df['risk'] == 1]

# Run with selected columns in filtered df

build_wc_and_csv_for_column(
    filtered_df, 'video_transcription', for_title=True, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_title.union(extra_stops_common)
)

build_wc_and_csv_for_column(
    filtered_df, 'video_description', for_title=True, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_title.union(extra_stops_common)
)

build_wc_and_csv_for_column(
    filtered_df, 'risk_description', for_title=False, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_common
)

build_wc_and_csv_for_column(
    filtered_df, 'title', for_title=True, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_title.union(extra_stops_common)
)

build_wc_and_csv_for_column(
    filtered_df, 'video_description', for_title=True, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_title.union(extra_stops_common)
)

build_wc_and_csv_for_column(
    filtered_df, 'risk_description', for_title=False, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_common
)

build_wc_and_csv_for_column(
    filtered_df, 'title', for_title=True, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_title.union(extra_stops_common)
)

# Hashtags wordcloud
build_wc_and_csv_for_column(
    df, 'hashtags', for_title=True, out_dir=output_dir,
    img_w=IMG_WIDTH, img_h=IMG_HEIGHT, img_dpi=IMG_DPI, img_fmt=IMG_FORMAT,
    extra_stopwords=extra_stops_title.union(extra_stops_common)
)

"""**ANALYSIS OF RISK COMMUNICATION**"""

print(f"There were " + str(int(df['risk'].sum())) + " videos flagged by Gemini as containing risk information")

# --- Filter rows where risk == 1 ---
filtered_df.info()

def export_value_counts(df: pd.DataFrame, cols_list: list, output_dir: str):
    """
    For each column in cols_list, compute counts + percentages of each value
    (including NaN), display them, and export to CSV in output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    for col in cols_list:
        if col not in df.columns:
            print(f"Column '{col}' not found in DataFrame. Skipping.")
            continue

        # --- Counts (include NaN) ---
        counts = df[col].value_counts(dropna=False).sort_values(ascending=False)

        # To DataFrame with percentages
        counts_df = counts.rename_axis(col).reset_index(name='count')
        total = counts_df['count'].sum()
        counts_df['percentage'] = counts_df['count'] / total

        # Make NaN label explicit
        counts_df[col] = counts_df[col].astype(object)
        counts_df.loc[counts_df[col].isna(), col] = 'NaN'

        # Display preview
        print(f"\n=== Value counts for '{col}' ===")
        display(counts_df.head(10))

        # --- Export ---
        out_csv = os.path.join(output_dir, f"{col}_value_counts.csv")
        counts_df.to_csv(out_csv, index=False)
        print(f"Saved to: {out_csv}")

cols_list = [
    'risks_benefits', 'specific_frames', 'gain_loss', 'risk_information',
    'threat_forewarning', 'identity', 'narrative_type', 'call_to_action'
]

# Run and export as CSV
output_dir = os.path.join(output_dir, "value_counts")
export_value_counts(filtered_df, cols_list, output_dir)
