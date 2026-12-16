import os
import sys
import json
import subprocess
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

# 2. TRANSCRIBE AUDIO WITH WHISPER
print("2. Transcribing audio with Whisper...")
model = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = model.transcribe("source_video.mp4", word_timestamps=True)

transcript_lines = []
all_words = []

for seg in segments:
    transcript_lines.append(f"[{seg.start:.2f}s - {seg.end:.2f}s]: {seg.text}")
    for w in seg.words:
        all_words.append({"word": w.word.strip(), "start": w.start, "end": w.end})

full_transcript = "\n".join(transcript_lines)

# 3. FIND VIRAL HOOKS WITH GEMINI 3.5 FLASH-LITE
print("3. Finding viral hooks...")
client = genai.Client(api_key=GEMINI_API_KEY)

class ViralClip(BaseModel):
    title: str
    start_seconds: float
    end_seconds: float

prompt = f"""
Analyze this video transcript and pick the top 3 most engaging, self-contained moments 
for YouTube Shorts/TikTok. Each clip must be between 30 and 60 seconds long.
Return exact start and end times in seconds.

Transcript:
{full_transcript}
"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config={
        "response_mime_type": "application/json",
        "response_schema": list[ViralClip],
    },
)

clips = json.loads(response.text)

def format_srt_time(seconds):
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    ms = int((secs - int(secs)) * 1000)
    return f"{int(hrs):02}:{int(mins):02}:{int(secs):02},{ms:03}"

# 4. CUT, CROP TO 9:16 & BURN SUBTITLES WITH FFMPEG
print("4. Rendering vertical clips with FFmpeg...")
for idx, clip in enumerate(clips, 1):
    start = clip["start_seconds"]
    end = clip["end_seconds"]
    duration = end - start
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

    vf_filter = (
        f"crop=ih*9/16:ih,scale=1080:1920,"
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

    print(f"Saved: {out_file} ({clip['title']})")
