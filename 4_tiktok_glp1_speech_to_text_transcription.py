# -*- coding: utf-8 -*-
"""
The communication of risks associated with GLP-1 receptor agonists: An LLM-powered content analysis of TikTok videos
Carlos A. Almenara et al.
"""

# Install PyTorch with CUDA support
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install ffmpeg and Whisper
!pip install ffmpeg-python openai-whisper

import os
import re
import pandas as pd
import ffmpeg
import whisper
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

# Create path directory
path_dir = '/content/drive/My Drive/GLP-1/VIDEOS/'
output_dir = '/content/drive/My Drive/GLP-1/TRANSCRIPTIONS/'

# Extract audio from video
def extract_audio(video_path, audio_path):
    (
        ffmpeg
        .input(video_path)
        .output(audio_path, format='wav', acodec='pcm_s16le', ac=1, ar='16000')  # whisper prefers mono 16kHz wav
        .run(overwrite_output=True, quiet=True)
    )

# Transcribe audio with Whisper
def transcribe_audio(audio_path, model):
    result = model.transcribe(audio_path) # Let Whisper auto-detect language
    return result['text'], result['language']

# Load Whisper model once (you can choose: tiny, base, small, medium, large)
model = whisper.load_model("large").to("cuda") # Force CUDA
print(next(model.parameters()).device) # Check CUDA

# Store results
results = []

# Loop through all MP4 files in directory
for filename in os.listdir(path_dir):
    if filename.endswith('.mp4'):
        print(f"Processing {filename}...")

        # Parse username and id from filename
        match = re.match(r'(.*?)_(\d+)\.mp4', filename)
        if match:
            username = match.group(1)
            video_id = match.group(2)
        else:
            print(f"Filename pattern not recognized for: {filename}")
            continue

        # Paths for video and temporary audio
        video_path = os.path.join(path_dir, filename)
        audio_path = os.path.join(path_dir, f"{username}_{video_id}.wav")

        # Extract audio
        extract_audio(video_path, audio_path)

        # Transcribe audio
        try:
            text, language = transcribe_audio(audio_path, model)
        except Exception as e:
            print(f"Error transcribing {filename}: {e}")
            text = ""
            language = "unknown"

        # Store results
        results.append({
            'username': username,
            'id': video_id,
            'text': text,
            'language': language
        })

        # Remove temporary audio file
        os.remove(audio_path)

# Convert to DataFrame
df = pd.DataFrame(results)
df.info()

# Save to CSV
output_csv = os.path.join(path_dir, 'tiktok_glp1_speech_to_text_transcription_en.csv')
df.to_csv(output_csv, index=False, encoding='utf-8-sig')
print(f"\nTranscriptions saved to {output_csv}")
