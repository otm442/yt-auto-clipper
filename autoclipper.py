import os
import sys
import json
import subprocess
import cv2
import numpy as np
from faster_whisper import WhisperModel
from google import genai
from pydantic import BaseModel

YOUTUBE_URL = sys.argv[1]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
os.makedirs("output_clips", exist_ok=True)

# 1. DOWNLOAD VIDEO (With Deno JS solver & Cookies)
yt_dlp_cmd = [
    "yt-dlp",
    "--remote-components", "ejs:github",
    "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
    "-o", "source_video.mp4",
]

if os.environ.get("YT_COOKIES"):
    with open("cookies.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(os.environ["YT_COOKIES"])
    yt_dlp_cmd.extend(["--cookies", "cookies.txt"])

yt_dlp_cmd.append(YOUTUBE_URL)

print("1. Downloading video...")
subprocess.run(yt_dlp_cmd, check=True)

# Get video duration for dynamic clip scaling
probe = subprocess.run(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", "source_video.mp4"],
    capture_output=True, text=True, check=True
)
video_duration_sec = float(probe.stdout.strip())
video_duration_min = video_duration_sec / 60.0

# Scale clip count: ~10 clips for 10-20m, up to 30 for longer videos
target_clips = max(5, min(30, int(round(video_duration_min * 0.75))))
if 10 <= video_duration_min <= 20:
    target_clips = 10

# 2. TRANSCRIBE AUDIO WITH WHISPER
print("2. Transcribing audio with Whisper...")
model = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = model.transcribe("source_video.mp4", word_timestamps=True)

transcript_lines = []
all_words = []
prev_end = 0.0

for seg in segments:
    pause_before = max(0.0, seg.start - prev_end)
    pause_tag = f" [PAUSE: {pause_before:.1f}s]" if pause_before >= 0.6 else ""
    transcript_lines.append(f"{pause_tag}\n[{seg.start:.2f}s - {seg.end:.2f}s]: {seg.text}")
    for w in seg.words:
        all_words.append({"word": w.word.strip(), "start": w.start, "end": w.end})
    prev_end = seg.end

full_transcript = "\n".join(transcript_lines)

# 3. FIND VIRAL HOOKS WITH GEMINI 2.5 FLASH
print(f"3. Finding {target_clips} viral hooks...")
client = genai.Client(api_key=GEMINI_API_KEY)

class ViralClip(BaseModel):
    title: str
    start_seconds: float
    end_seconds: float

prompt = f"""
Analyze this video transcript (total length: {video_duration_min:.1f} minutes) and extract {target_clips} engaging, self-contained clips for Shorts/TikTok/Reels.

STRICT RULES:
1. DURATION: Each clip MUST be between 60 and 120 seconds (1 to 2 minutes) long.
2. NATURAL PAUSES: Always start at a [PAUSE] or natural breath before a new thought, and end at a [PAUSE] after a complete thought. Never cut mid-sentence.
3. COMPLETE Q&A: If a question is asked inside the clip, you MUST include the full answer before ending the clip.
4. OVERLAPS ALLOWED: Clips can overlap in time (e.g., Clip 1 can be 60s-150s and Clip 2 can be 110s-190s) if two different strong hooks share context.
5. ORDER: Return the clips in chronological order of their start_seconds.

Transcript:
{full_transcript}
"""

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt,
    config={
        "response_mime_type": "application/json",
        "response_schema": list[ViralClip],
    },
)

clips = json.loads(response.text)

def format_srt_time(seconds):
    hrs, rem = divmod(max(0, seconds), 3600)
    mins, secs = divmod(rem, 60)
    ms = int((secs - int(secs)) * 1000)
    return f"{int(hrs):02}:{int(mins):02}:{int(secs):02},{ms:03}"

def snap_to_pause(timestamp, words, is_start=True, window=2.5):
    """Nudges Gemini's timestamp to the nearest actual silence gap between words."""
    best_t = timestamp
    max_gap = 0.0
    for i in range(1, len(words)):
        gap = words[i]["start"] - words[i - 1]["end"]
        gap_point = words[i]["start"] if is_start else words[i - 1]["end"]
        if abs(gap_point - timestamp) <= window and gap > max_gap:
            max_gap = gap
            best_t = gap_point
    return best_t

def analyze_faces_and_crop(video_path, start, end):
    """Detects 1 vs 2+ speakers and returns either a tracked vertical crop or 16:9 letterbox mode."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    start_frame = int(start * fps)
    end_frame = int(end * fps)
    step = max(1, int(fps * 0.5))  # Sample 2 frames per second for fast CPU execution
    
    face_counts = []
    x_centers = []
    
    for f_idx in range(start_frame, end_frame, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(int(h * 0.08), int(h * 0.08)))
        
        face_counts.append(len(faces))
        if len(faces) == 1:
            fx, fy, fw, fh = faces[0]
            x_centers.append(fx + fw / 2.0)
            
    cap.release()
    
    # If 2 or more speakers appear in >20% of sampled frames, use 16:9 portrait letterbox
    two_person_ratio = sum(1 for c in face_counts if c >= 2) / max(1, len(face_counts))
    if two_person_ratio > 0.20:
        return "two_speaker", w // 2
    
    # Otherwise, center the 9:16 crop on the median X position of the single speaker
    crop_w = int(h * 9 / 16)
    if x_centers:
        target_x = int(np.median(x_centers) - crop_w / 2)
        target_x = max(0, min(w - crop_w, target_x))
    else:
        target_x = (w - crop_w) // 2  # Fallback to center if no face is visible
        
    return "single_speaker", target_x

# 4. CUT, SMART-FRAME & BURN SUBTITLES WITH FFMPEG
print("4. Rendering smart-framed clips with FFmpeg...")
for idx, clip in enumerate(clips, 1):
    raw_start = clip["start_seconds"]
    raw_end = clip["end_seconds"]
    
    # Snap start and end to real silence gaps so words/sentences are never clipped
    start = snap_to_pause(raw_start, all_words, is_start=True)
    end = snap_to_pause(raw_end, all_words, is_start=False)
    duration = end - start
    if duration < 30:
        continue

    srt_file = f"clip_{idx}.srt"
    out_file = f"output_clips/short_{idx}.mp4"

    clip_words = [w for w in all_words if w["start"] >= start and w["end"] <= end]
    with open(srt_file, "w", encoding="utf-8") as f:
        sub_idx = 1
        for i in range(0, len(clip_words), 3):
            chunk = clip_words[i:i+3]
            c_start = format_srt_time(chunk[0]["start"] - start)
            c_end = format_srt_time(chunk[-1]["end"] - start)
            text = " ".join(w["word"] for w in chunk).upper()
            f.write(f"{sub_idx}\n{c_start} --> {c_end}\n{text}\n\n")
            sub_idx += 1

    mode, crop_x = analyze_faces_and_crop("source_video.mp4", start, end)

    if mode == "two_speaker":
        # 16:9 video centered inside 1080x1920 portrait frame with black canvas
        vf_filter = (
            f"scale=1080:-2,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,"
            f"subtitles={srt_file}:force_style='Alignment=2,MarginV=280,FontSize=20,PrimaryColour=&H0000FFFF,Bold=1,Outline=2'"
        )
    else:
        # 9:16 vertical crop locked onto the active speaker's face X-coordinate
        vf_filter = (
            f"crop=ih*9/16:ih:{crop_x}:0,scale=1080:1920,"
            f"subtitles={srt_file}:force_style='Alignment=2,MarginV=65,FontSize=20,PrimaryColour=&H0000FFFF,Bold=1,Outline=2'"
        )

    subprocess.run([
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", "source_video.mp4",
        "-t", str(duration),
        "-vf", vf_filter,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        out_file
    ], check=True)

    print(f"Saved [{mode}]: {out_file} ({clip['title']}) [{start:.1f}s - {end:.1f}s]")
