import os
import sys
import json
import time
import subprocess
import cv2
from faster_whisper import WhisperModel
from google import genai
from pydantic import BaseModel

YOUTUBE_URL = sys.argv[1]
CUSTOM_INSTRUCTIONS = sys.argv[2] if len(sys.argv) > 2 else "Extract all major debates, hot takes, and complete Q&A discussions."
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
os.makedirs("output_clips", exist_ok=True)

# 1. DOWNLOAD VIDEO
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

# Get total video duration to calculate dynamic clip count (10 to 30 clips)
cap_info = cv2.VideoCapture("source_video.mp4")
total_fps = cap_info.get(cv2.CAP_PROP_FPS) or 30.0
total_frames = cap_info.get(cv2.CAP_PROP_FRAME_COUNT)
total_duration_sec = total_frames / total_fps
total_minutes = total_duration_sec / 60.0
cap_info.release()

# Scale clip count: ~10 clips for 10-20 mins, up to 30 clips for 60+ mins
target_clips = max(5, min(30, int(round(total_minutes * 0.65))))
if 10 <= total_minutes <= 22:
    target_clips = 10

print(f"Video length: {total_minutes:.1f} mins -> Targeting {target_clips} chronological clips (1+ min each).")

# 2. TRANSCRIBE WITH EXACT PAUSE & WORD TIMESTAMPS
print("2. Transcribing audio with Whisper...")
model = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = model.transcribe("source_video.mp4", word_timestamps=True)

transcript_lines = []
all_words = []
segment_list = []

for seg in segments:
    text_clean = seg.text.strip()
    transcript_lines.append(f"[{seg.start:.2f}s - {seg.end:.2f}s]: {text_clean}")
    segment_list.append({"start": seg.start, "end": seg.end, "text": text_clean})
    for w in seg.words:
        all_words.append({"word": w.word.strip(), "start": w.start, "end": w.end})

full_transcript = "\n".join(transcript_lines)

# Helper: Snap start/end to real speech pauses (gaps between segments)
def snap_to_natural_pause(target_start, target_end):
    best_start_idx = min(range(len(segment_list)), key=lambda i: abs(segment_list[i]["start"] - target_start))
    best_end_idx = min(range(len(segment_list)), key=lambda i: abs(segment_list[i]["end"] - target_end))

    # Ensure clip doesn't end on a question mark—extend forward until a statement/answer finishes
    while best_end_idx < len(segment_list) - 1 and segment_list[best_end_idx]["text"].endswith("?"):
        best_end_idx += 1

    # Calculate true pause midpoint before start and after end
    seg_start = segment_list[best_start_idx]["start"]
    if best_start_idx > 0:
        prev_end = segment_list[best_start_idx - 1]["end"]
        gap = seg_start - prev_end
        clean_start = prev_end + (gap * 0.5) if gap > 0.2 else max(0.0, seg_start - 0.15)
    else:
        clean_start = max(0.0, seg_start - 0.15)

    seg_end = segment_list[best_end_idx]["end"]
    if best_end_idx < len(segment_list) - 1:
        next_start = segment_list[best_end_idx + 1]["start"]
        gap = next_start - seg_end
        clean_end = seg_end + min(0.6, gap * 0.5) if gap > 0.2 else seg_end + 0.35
    else:
        clean_end = seg_end + 0.4

    return clean_start, clean_end

# 3. SELECT CHRONOLOGICAL 1+ MINUTE CLIPS WITH GEMINI (WITH FAILOVER RETRY)
print("3. Finding chronological 1+ minute segments...")
client = genai.Client(api_key=GEMINI_API_KEY)

class ViralClip(BaseModel):
    clip_number: int
    title: str
    start_seconds: float
    end_seconds: float

prompt = f"""
You are an expert long-form podcast & debate editor creating 1+ minute vertical clips for TikTok, Reels, and YouTube Shorts.
User Instructions: {CUSTOM_INSTRUCTIONS}

Analyze the full transcript below and extract {target_clips} clips in STRICT CHRONOLOGICAL ORDER (from the beginning of the video to the end).

CRITICAL EDITING RULES:
1. DURATION: Every single clip MUST be 60 to 110 seconds long (1 minute+). Do NOT make short 30-second clips.
2. CHRONOLOGICAL ORDER: Order clips sequentially from early in the video to late in the video.
3. OVERLAPS ALLOWED: Clips CAN overlap in timestamps! If a key point at 01:05 is needed to finish Clip 1 AND is also needed as context to start Clip 2, overlap the timestamps so both clips make complete sense on their own.
4. PAUSE-TO-PAUSE: Start each clip at a natural pause before a speaker begins a new thought, and end at a natural pause after they finish.
5. QUESTION + ANSWER RULE: If a speaker asks a question inside a clip, you MUST include the full answer before ending the clip. Never cut right after a question.
6. Skip sponsor ads and "like and subscribe" intros.

Transcript:
{full_transcript}
"""

models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"]
response = None

for attempt in range(6):
    current_model = models_to_try[attempt % len(models_to_try)]
    try:
        print(f"Trying AI model: {current_model} (attempt {attempt + 1})...")
        response = client.models.generate_content(
            model=current_model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": list[ViralClip],
            },
        )
        break
    except Exception as e:
        print(f"Model {current_model} busy ({e}). Waiting 10s and trying backup...")
        time.sleep(10)

if response is None:
    raise RuntimeError("All Gemini models are temporarily overloaded. Please re-run in a few minutes.")

clips = json.loads(response.text)
clips.sort(key=lambda c: c["start_seconds"])

# Helper: Detect if 1 person (Portrait Face-Crop) or 2+ people (16:9 Letterbox in 9:16 Portrait)
def analyze_framing(video_path, start_sec, end_sec):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    single_face_xs = []
    two_person_frames = 0
    sampled_frames = 0

    for sec in range(int(start_sec), int(end_sec), 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ret, frame = cap.read()
        if not ret:
            continue
        sampled_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(70, 70))

        if len(faces) > 0:
            max_area = max(f[2] * f[3] for f in faces)
            valid_faces = [f for f in faces if (f[2] * f[3]) >= max_area * 0.4]
        else:
            valid_faces = []

        if len(valid_faces) >= 2:
            two_person_frames += 1
        elif len(valid_faces) == 1:
            x, y, w, h = valid_faces[0]
            single_face_xs.append(x + w // 2)

    cap.release()

    if sampled_frames > 0 and (two_person_frames / sampled_frames) >= 0.25:
        return "dual_16x9", width, height, 0

    crop_w = int(height * 9 / 16)
    if single_face_xs:
        single_face_xs.sort()
        center_x = single_face_xs[len(single_face_xs) // 2]
    else:
        center_x = width // 2

    crop_x = max(0, min(width - crop_w, center_x - (crop_w // 2)))
    return "single_9x16", crop_w, height, crop_x

def format_srt_time(seconds):
    hrs, rem = divmod(max(0, seconds), 3600)
    mins, secs = divmod(rem, 60)
    ms = int((secs - int(secs)) * 1000)
    return f"{int(hrs):02}:{int(mins):02}:{int(secs):02},{ms:03}"

# 4. RENDER CLIPS WITH SMART FRAMING & SUBTITLES
print(f"4. Rendering {len(clips)} vertical clips with FFmpeg...")
for idx, clip in enumerate(clips, 1):
    start, end = snap_to_natural_pause(clip["start_seconds"], clip["end_seconds"])
    duration = end - start
    srt_file = f"clip_{idx}.srt"
    out_file = f"output_clips/clip_{idx:02d}.mp4"

    mode, cw, ch, cx = analyze_framing("source_video.mp4", start, end)

    clip_words = [w for w in all_words if w["start"] >= start and w["end"] <= end]
    with open(srt_file, "w", encoding="utf-8") as f:
        sub_idx = 1
        for i in range(0, len(clip_words), 4):
            chunk = clip_words[i:i+4]
            c_start = format_srt_time(chunk[0]["start"] - start)
            c_end = format_srt_time(chunk[-1]["end"] - start)
            text = " ".join(w["word"] for w in chunk).upper()
            f.write(f"{sub_idx}\n{c_start} --> {c_end}\n{text}\n\n")
            sub_idx += 1

    if mode == "single_9x16":
        vf_filter = (
            f"crop={cw}:{ch}:{cx}:0,scale=1080:1920,"
            f"subtitles={srt_file}:force_style='Alignment=2,MarginV=65,FontSize=20,PrimaryColour=&H0000FFFF,Bold=1,Outline=2'"
        )
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start), "-i", "source_video.mp4", "-t", str(duration),
            "-vf", vf_filter,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k", out_file
        ]
    else:
        filter_complex = (
            f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
            f"[0:v]scale=1080:-2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,"
            f"subtitles={srt_file}:force_style='Alignment=2,MarginV=85,FontSize=20,PrimaryColour=&H0000FFFF,Bold=1,Outline=2'"
        )
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start), "-i", "source_video.mp4", "-t", str(duration),
            "-filter_complex", filter_complex,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k", out_file
        ]

    subprocess.run(cmd, check=True)
    print(f"Saved: {out_file} | {duration:.1f}s | Mode={mode} | {clip['title']}")
