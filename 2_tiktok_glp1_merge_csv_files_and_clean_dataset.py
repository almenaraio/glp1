# -*- coding: utf-8 -*-
"""
The communication of risks associated with GLP-1 receptor agonists: An LLM-powered content analysis of TikTok videos
Carlos A. Almenara et al.
"""

import os
import re
import pandas as pd
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

path_dir = '/content/drive/My Drive/GLP-1/'

# Get a list of all CSV files in the current directory
csv_files = [f for f in os.listdir(path_dir) if f.endswith('.csv')] # f.endswith('.csv')]

# Initialize an empty list to hold the DataFrames
dfs = []

# Loop through each file, construct its full path, and read it into a DataFrame
for file in csv_files:
    file_path = os.path.join(path_dir, file)
    df = pd.read_csv(file_path)
    dfs.append(df)

# Concatenate all DataFrames into a single one
merged_df = pd.concat(dfs, ignore_index=True)

# Define the output path
output_file = os.path.join(path_dir, 'glp1_merged_output.csv')

# Save the merged DataFrame to the output path
merged_df.to_csv(output_file, index=False)
print("CSV files successfully merged")

# Filter the DataFrame to keep only rows where 'textLanguage' is 'en' or 'un'
filtered_df = merged_df[merged_df['textLanguage'].isin(['en', 'un'])]
filtered_df.head()

# Convert the column to datetime objects
filtered_df['uploadedAtFormatted'] = pd.to_datetime(filtered_df['uploadedAtFormatted'])

# Find the minimum and maximum date values
min_date = filtered_df['uploadedAtFormatted'].min()
max_date = filtered_df['uploadedAtFormatted'].max()
print(f"Minimum date: {min_date}")
print(f"Maximum date: {max_date}")

# Extract the year and count the rows for each year
yearly_counts = filtered_df['uploadedAtFormatted'].dt.year.value_counts()
print(yearly_counts)

def filter_tiktok_dataframe(df, keywords):
    """
    Filter TikTok dataframe to keep only rows containing specified keywords
    in 'title', 'hashtags', or 'channel' columns.

    Parameters:
    df (pd.DataFrame): The TikTok dataframe to filter
    keywords (list): List of keywords to search for

    Returns:
    pd.DataFrame: Filtered dataframe
    """

    # Create a pattern for case-insensitive matching
    pattern = '|'.join(keywords)
    regex = re.compile(pattern, re.IGNORECASE)

    def contains_keyword(row):
        # Check title column
        if pd.notna(row['title']) and regex.search(str(row['title'])):
            return True

        # Check hashtags column (list of hashtags)
        if pd.notna(row['hashtags']) and isinstance(row['hashtags'], list):
            hashtags_text = ' '.join(row['hashtags'])
            if regex.search(hashtags_text):
                return True

        # Check channel column (dictionary)
        if pd.notna(row['channel']) and isinstance(row['channel'], dict):
            # Convert dictionary values to string and search
            channel_text = ' '.join(str(v) for v in row['channel'].values() if pd.notna(v))
            if regex.search(channel_text):
                return True

        return False

    # Apply the filter
    mask = df.apply(contains_keyword, axis=1)
    clean_df = df[mask].copy()

    return clean_df

keywords = ["mounjaro", "ozempic", "wegovy", "zepbound", "victoza", "saxenda", "glp1", "semaglutide", "tirzepatide", "liraglutide"]

# Running function
clean_df = filter_tiktok_dataframe(filtered_df, keywords)
clean_df.info()

# Define the output path
export_clean_df = os.path.join(path_dir, 'tiktok_glp1_clean_df.csv')

# Save the merged DataFrame to the output path
clean_df.to_csv(export_clean_df, index=False)

# Extract the year and count the rows for each year
yearly_counts_clean = clean_df['uploadedAtFormatted'].dt.year.value_counts()
print(yearly_counts_clean)
