# -*- coding: utf-8 -*-
"""
The communication of risks associated with GLP-1 receptor agonists: An LLM-powered content analysis of TikTok videos
Carlos A. Almenara et al.
"""

import os
import time
import json
import glob
from datetime import datetime
from google.colab import drive
import requests
import google.generativeai as genai

# Mount Google Drive
drive.mount('/content/drive')

# Output directory to save the resulting JSON files
output_dir = '/content/drive/My Drive/GLP-1/json/'
# Videos path
video_source_dir = '/content/drive/My Drive/GLP-1/VIDEOS/'

# Get a list of all MP4 files in the source directory
mp4_files = glob.glob(os.path.join(video_source_dir, '*.mp4'))
print(f"Found {len(mp4_files)} MP4 files in {video_source_dir}")

genai.configure(api_key="YOUR_API_KEY_HERE")

def upload_and_wait_for_active(file_path, display_name="Uploaded Media", max_retries=3):
    """
    Uploads a file to the Gemini Files API and waits until it's in an ACTIVE state.

    Args:
        file_path (str): The local path to the file to upload.
        display_name (str): A name for the uploaded file in the API.
        max_retries (int): Maximum number of retry attempts.

    Returns:
        google.generativeai.types.File: The File object once it's ACTIVE, or None if an error occurs.
    """
    for attempt in range(max_retries):
        try:
            # 1. Upload the file
            print(f"Uploading file (attempt {attempt + 1}/{max_retries}): {file_path}...")
            uploaded_file = genai.upload_file(path=file_path, display_name=display_name)
            print(f"Uploaded file '{uploaded_file.display_name}' as: {uploaded_file.uri}")

            # 2. Wait for the file to become ACTIVE
            print("Waiting for file to become ACTIVE (this may take a few moments for videos)...")
            max_wait_time = 300  # 5 minutes maximum wait time
            wait_time = 0

            while uploaded_file.state.name != 'ACTIVE' and wait_time < max_wait_time:
                time.sleep(10)  # Wait for 10 seconds before checking again
                wait_time += 10
                uploaded_file = genai.get_file(uploaded_file.name) # Get updated file status
                print(f"File '{uploaded_file.display_name}' state: {uploaded_file.state.name}")

            if uploaded_file.state.name == 'ACTIVE':
                print(f"File '{uploaded_file.display_name}' is now ACTIVE and ready for use.")
                return uploaded_file
            else:
                print(f"File did not become ACTIVE within {max_wait_time} seconds.")
                return None

        except Exception as e:
            print(f"Error during file upload or state check (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in 15 seconds...")
                time.sleep(15)
            else:
                print(f"Failed after {max_retries} attempts.")
                return None

def analyze_video_with_prompt(video_file, user_prompt, max_retries=3):
    """
    Analyzes a video file using Gemini with the provided prompt.

    Args:
        video_file: The active video file object from Gemini Files API
        user_prompt (str): The analysis prompt
        max_retries (int): Maximum number of retry attempts

    Returns:
        str: The analysis response text or None if failed
    """
    for attempt in range(max_retries):
        try:
            model = genai.GenerativeModel(
            model_name='gemini-2.5-pro',
            generation_config={
                    "temperature": 0.3,
                    "top_p": 0.8
                }
            )
            print(f"Analyzing video '{video_file.display_name}' (attempt {attempt + 1}/{max_retries})...")

            response = model.generate_content([
                {"text": user_prompt},
                video_file  # Pass the File object directly
            ])

            if response and response.text and response.text.strip():
                return response.text.strip()
            else:
                print(f"Empty response received (attempt {attempt + 1})")
                if attempt < max_retries - 1:
                    time.sleep(10)
                    continue

        except Exception as e:
            print(f"Error during video analysis (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in 10 seconds...")
                time.sleep(10)
            else:
                print(f"Failed after {max_retries} attempts.")

    return None

def clean_json_response(response_text):
    """
    Cleans the response text to extract valid JSON by removing markdown code blocks
    and other formatting that might interfere with JSON parsing.

    Args:
        response_text (str): The raw response from the API

    Returns:
        str: Cleaned JSON string
    """
    if not response_text:
        return ""

    # Remove markdown code block markers
    text = response_text.strip()

    # Remove ```json at the start
    if text.startswith('```json'):
        text = text[7:]  # Remove '```json'
    elif text.startswith('```'):
        text = text[3:]  # Remove '```'

    # Remove ``` at the end
    if text.endswith('```'):
        text = text[:-3]

    # Find the JSON object by looking for the first { and last }
    start_idx = text.find('{')
    end_idx = text.rfind('}')

    if start_idx != -1 and end_idx != -1 and start_idx <= end_idx:
        text = text[start_idx:end_idx + 1]

    return text.strip()

def create_fallback_json(filename, error_message):
    """
    Creates a fallback JSON structure for failed analyses.

    Args:
        filename (str): The video filename
        error_message (str): The error that occurred

    Returns:
        dict: A JSON structure with all required keys set to default values
    """
    return {
        "video_filename": filename,
        "analysis_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "video_description": f"Failed analysis due to error: {error_message}",
        "video_content": f"Failed analysis due to error: {error_message}",
        "risk": {
            "answer": 0,
            "explanation": f"Unable to analyze the video due to technical error: {error_message}"
        },
        "analysis_status": "FAILED",
        "error_details": error_message
    }

# Define the analysis prompt
user_prompt = """
## System Prompt

You are an expert quantitative content analyst assisting in a high-level academic research project.

The research is aimed at determining the presence of visuals and/or messages regarding **the risks of taking glp-1 drugs (e.g., side effects of ozempic, mounjaro, wegovy, zepbound, victoza, saxenda)**

Your task is to analyze **visual and textual content from a TikTok video**.

You will be shown **a TikTok video**, possibly with **visible captions, text overlays, gestures, objects**.

You must examine the whole video to detect **explicit references** to **risks associated with taking glp-1 drugs**. Examples include: new or worsening depression, suicidal behaviors or thoughts, severe pain in the upper stomach, severe stomach problems, etc. **Note that this is not a complete list of risks or side effects, and others may occur**.

Act as a professional analyst preparing content for a **peer-reviewed publication**.

Your response must be **detailed**, **critical**, and **context-aware**.

---
For each video:
### **Visual Description:**
- Provide a detailed description of key visible elements in the video:
_(e.g., a person talking about the benefits of ozempic while walking on the street in a sunny day)_
And answer the following:
## Does the video discusses the risks of glp-1 drugs? (1 = Yes, 0 = No; describe)

**Only if your answer is YES, use the following codebook** to further explain your answer.

## Codebook:

Risks vs. Benefits Emphasis
◦ 1 = Risks
◦ 2 = Benefits
◦ 3 = Balance both
• Definition: Does the video primarily focus on the benefits of GLP-1 drugs, or the risks, or does it attempt to balance both?

Specific Frames
◦ 1 = Medical/Scientific (i.e., frame emphasizing scientific evidence or data)
◦ 2 = Personal experience (i.e., frame focusing on lived reality)
◦ 3 = Lifestyle (i.e., frame linking risks to daily habits)
◦ 4 = Cautionary (i.e., frame highlighting negative outcomes)
• Definition: Are there specific "angles" through which the risks are presented?

Gain-Framed vs. Loss-Framed
◦ 0 = No
◦ 1 = Yes (explain which frame)
• Definition: If the video suggests actions to manage risks, does it emphasize the positive outcomes of taking action (gain-framed: e.g., stress the positive outcomes of being informed, cautious, or following medical advice) or the negative outcomes of not taking action (loss-framed: e.g., highlights what could go wrong if someone ignores the risks or uses the drug improperly)?

Completeness of Risk Information
◦ 0 = No
◦ 1 = Yes (explain)
• Definition: Does the message provide sufficient detail about the nature, likelihood, and implications of potential side effects? Does it address common questions (FAQs) or misconceptions about the risks?

Threat Forewarning
◦ 0 = No
◦ 1 = Yes (explain)
• Definition: Does the video explicitly or implicitly warn about potential counter-arguments or misinformation regarding GLP-1 risks? (e.g., "don't believe everything you hear online")

Identity
◦ 1 = General User
◦ 2 = Patient
◦ 3 = Healthcare professional
◦ 4 = Celebrity
◦ 5 = Brand representative
◦ 6 = Other
• Definition: Who is the person presenting the information?.

Narrative Type
• Is the video:
◦ 1 = Personal testimony
◦ 2 = Expert story
◦ 3 = Fictionalized account (i.e., a story based on real events or people, but with changes and additions of fictional elements).
◦ 4 = Composite story (i.e., a narrative constructed from multiple individual narratives, often anonymized, to present a broader picture or shared experience).
◦ 5 = None of the above
• Definition: Narratives are powerful persuasive tools that can promote identification, engagement, and influence health behaviors by presenting experiences, characters, and plotlines.

Call to Action
◦ 0 = No
◦ 1 = Yes
• Definition: The story explicitly encourage specific actions related to risk management.



Return your responses as a structured JSON object (see template below) for each video file.

---
Output template:
**CRITICAL: You MUST respond with a valid JSON object that follows this exact structure:**

**When your answer is "No"**, use this JSON structure:

{
    "video_filename": "filename.mp4",
    "analysis_timestamp": "YYYY-MM-DD HH:MM:SS",
    "video_description": "Detailed description of visual elements",
    "video_content": {
    "risk": {
    "answer": 0 or 1,
    "description": "Description"
    }
    }
}

**When your answer is "Yes"**, use this JSON structure:

{
    "video_filename": "filename.mp4",
    "analysis_timestamp": "YYYY-MM-DD HH:MM:SS",
    "video_description": "Detailed description of visual elements",
    "video_content": {
    "risk": {
    "answer": 0 or 1,
    "description": "Description"
    },
"risks_benefits": {
"answer": 1 or 2 or 3,
"explanation": "Detailed explanation"
   },
"specific_frames": {
"answer": 1 or 2 or 3 or 4,
"explanation": "Detailed explanation"
   },
"gain_loss": {
"answer": 0 or 1,
"explanation": "Detailed explanation"
   },
"risk_information": {
"answer": 0 or 1,
"explanation": "Detailed explanation"
   },
"threat_forewarning": {
"answer": 0 or 1,
"explanation": "Detailed explanation"
   },
"identity": {
"answer": 1 or 2 or 3 or 4 or 5 or 6,
"explanation": "Detailed explanation"
   },
"narrative_type": {
"answer": 1 or 2 or 3 or 4 or 5,
"explanation": "Detailed explanation"
   },
"call_to_action": {
"answer": 0 or 1,
"explanation": "Detailed explanation"
   }
}
}

## Special Instructions:
- All descriptive text output must be in English.
- If the video contains **text**, read and interpret it.
- Do **not make assumptions** without visual/textual evidence.
- Base all interpretations on what can be **reasonably inferred** from the video.
- Maintain an **academic tone** — your output may be quoted in a peer-reviewed paper.
- RESPOND ONLY with the JSON object, no additional text before or after.
"""

# Get all MP4 files from the specified directory
videos_path = os.path.join(video_source_dir, "*.mp4")
video_files = glob.glob(videos_path)
print(f"Found {len(video_files)} MP4 files in {video_source_dir}")
print(f"JSON results will be saved to: {output_dir}")

# Identify already processed files
processed_files = set()
for json_file in glob.glob(os.path.join(output_dir, "content_analysis_*.json")):
    # Extract original video filename from the JSON filename
    # e.g., 'content_analysis_video1.json' -> 'video1.mp4'
    base_json_name = os.path.basename(json_file)
    original_video_name = base_json_name.replace("content_analysis_", "").replace(".json", ".mp4")
    processed_files.add(original_video_name)

print(f"Found {len(processed_files)} already processed video files in {output_dir}")

# Initialize results storage
analysis_results = []
failed_analyses = []
skipped_count = 0

# Process each video file
for i, video_file_path in enumerate(video_files, 1):
    filename = os.path.basename(video_file_path)

    if filename in processed_files:
        print(f"\n{'='*60}")
        print(f"Skipping video {i}/{len(video_files)}: {filename} (already processed)")
        print(f"{'='*60}")
        skipped_count += 1
        continue # Skip to the next file

    print(f"\n{'='*60}")
    print(f"Processing video {i}/{len(video_files)}: {filename}")
    print(f"{'='*60}")

    result_json = None
    analysis_successful = False

    if not os.path.exists(video_file_path):
        print(f"Error: File not found at {video_file_path}")
        error_msg = "File not found"
        result_json = create_fallback_json(filename, error_msg)
        failed_analyses.append({
            "filename": filename,
            "error": error_msg
        })
    else:
        # Upload and wait for the video to be active
        display_name = f"content_analysis_{filename}"
        active_video_file = upload_and_wait_for_active(video_file_path, display_name)

        if active_video_file:
            try:
                # Analyze the video with the prompt
                analysis_result = analyze_video_with_prompt(active_video_file, user_prompt)

                if analysis_result:
                    try:
                        # Clean the response to remove markdown formatting
                        cleaned_response = clean_json_response(analysis_result)
                        print(f"Cleaned response (first 100 chars): {cleaned_response[:100] if cleaned_response else 'Empty after cleaning'}")

                        # Try to parse as JSON to validate format
                        result_json = json.loads(cleaned_response)
                        result_json["video_filename"] = filename
                        result_json["analysis_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        result_json["analysis_status"] = "SUCCESS"

                        analysis_results.append(result_json)
                        analysis_successful = True
                        print(f"Successfully analyzed: {filename}")

                    except json.JSONDecodeError as e:
                        print(f"Failed to parse JSON response for {filename}")
                        print(f"Raw response (first 200 chars): {analysis_result[:200] if analysis_result else 'Empty response'}")
                        print(f"Cleaned response (first 200 chars): {cleaned_response[:200] if 'cleaned_response' in locals() else 'No cleaned response'}")
                        error_msg = f"JSON parse error: {str(e)}"
                        result_json = create_fallback_json(filename, error_msg)
                        failed_analyses.append({
                            "filename": filename,
                            "error": error_msg,
                            "raw_response": analysis_result[:500] if analysis_result else "Empty response"
                        })
                else:
                    print(f"No analysis result returned for {filename}")
                    error_msg = "Empty response from API"
                    result_json = create_fallback_json(filename, error_msg)
                    failed_analyses.append({
                        "filename": filename,
                        "error": error_msg
                    })

                # Clean up: Delete the uploaded file to free up storage
                try:
                    print(f"Deleting uploaded file: {active_video_file.display_name}")
                    genai.delete_file(active_video_file.name)
                except Exception as cleanup_error:
                    print(f"Warning: Could not delete uploaded file: {cleanup_error}")

            except Exception as e:
                print(f"An error occurred during analysis of {filename}: {e}")
                error_msg = f"Analysis error: {str(e)}"
                result_json = create_fallback_json(filename, error_msg)
                failed_analyses.append({
                    "filename": filename,
                    "error": error_msg
                })

                # Still try to clean up the uploaded file
                try:
                    genai.delete_file(active_video_file.name)
                except:
                    pass
        else:
            print(f"Failed to get an active video file for {filename}")
            error_msg = "Failed to upload or activate file"
            result_json = create_fallback_json(filename, error_msg)
            failed_analyses.append({
                "filename": filename,
                "error": error_msg
            })

    # ALWAYS save a JSON file for each video (successful or failed)
    if result_json:
        output_filename = f"content_analysis_{os.path.splitext(filename)[0]}.json"
        output_path = os.path.join(output_dir, output_filename)

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)

            status_str = "Ok" if analysis_successful else "Error"
            print(f"{status_str} Saved JSON file to: {output_path}")
        except Exception as save_error:
            print(f"Failed to save JSON file for {filename}: {save_error}")

# Comprehensive results
print(f"\n{'='*60}")
print("PROCESSING COMPLETE")
print(f"{'='*60}")
print(f"Source directory: {video_source_dir}")
print(f"Output directory: {output_dir}")
print(f"Skipped {skipped_count} already processed videos.")
print(f"Successfully analyzed new videos: {len(analysis_results)} videos")
print(f"Failed new analyses: {len(failed_analyses)} videos")
print(f"Total JSON files created (including previously processed): {len(glob.glob(os.path.join(output_dir, 'content_analysis_*.json')))}")

# Display summary
if analysis_results: # Only display summary for newly processed successful videos
    print(f"\n NEWLY PROCESSED SUCCESSFUL ANALYSES:")
    for result in analysis_results:
        risk_discussion = result.get("risk", {}).get("answer", 0)
        print(f"  • {result['video_filename']}: {'Discusses' if risk_discussion == 1 else 'No discusses risk'}")

if failed_analyses: # Only display summary for newly failed videos
    print(f"\n NEWLY FAILED ANALYSES (with fallback JSON created):")
    for failure in failed_analyses:
        print(f"  • {failure['filename']}: {failure['error']}")

print(f"\n Analysis complete!")
print(f" Individual JSON files saved to: {output_dir}")
print(f" Each video has a corresponding JSON file with consistent structure")
print(f" Failed analyses have fallback JSON with error details and default values")

# List all created JSON files
json_files = glob.glob(os.path.join(output_dir, "content_analysis_*.json"))
print(f"\n Created JSON files ({len(json_files)} in total):")
for json_file in sorted(json_files):
    print(f"  • {os.path.basename(json_file)}")
