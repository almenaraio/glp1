# -*- coding: utf-8 -*-
"""
The communication of risks associated with GLP-1 receptor agonists: An LLM-powered content analysis of TikTok videos
Carlos A. Almenara et al.
"""

! pip install apify-client

import os
import pandas as pd
from apify_client import ApifyClient
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

# Define the path to the CSV file in Google Drive and load
output_filename = '/content/drive/GLP-1/glp1_results_1000_CA_all_time_relevance.csv'

# Initialize the ApifyClient with your Apify API token
client = ApifyClient("YOUR_APIFY_KEY_HERE")

# Define the keywords to search for
keywords = ["mounjaro", "ozempic", "wegovy", "zepbound", "victoza", "saxenda", "glp1", "semaglutide", "tirzepatide", "liraglutide"]

# Store all results
results = []

# Iterate over keywords only
for keyword in keywords:
    print(f"\nRunning search for: '{keyword}'")

    # IN THIS EXAMPLE WE CHOOSE 'ALL_TIME', 'CA', 'RELEVANCE'
    run_input = {
        "maxItems": 1000,
        "keywords": [keyword],
        "dateRange": "ALL_TIME", # "DEFAULT", "ALL_TIME", "YESTERDAY", "THIS_WEEK", "THIS_MONTH", "LAST_THREE_MONTHS", "LAST_SIX_MONTHS"
        "location": "CA", # "US", "GB", "AU"
        "sortType": "RELEVANCE", # "RELEVANCE" (Default), "MOST_LIKED", "DATE_POSTED"
        "Memory": 512 # Min. 256, Max. 512
    }

    run = client.actor("apidojo/tiktok-scraper").call(run_input=run_input)

    for item in client.dataset(run["defaultDatasetId"]).iterate_items():
        results.append(item)

# Convert results to pandas DataFrame
df = pd.DataFrame(results)
df.head()

df.info()

# Save DataFrame
df.to_csv(output_filename, index=False)
print(f"File saved to: {output_filename}")
