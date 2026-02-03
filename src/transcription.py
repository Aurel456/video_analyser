import os
import yt_dlp
import google.generativeai as genai
from groq import Groq
from pathlib import Path
from pydub import AudioSegment
import tempfile
import time
import json
import re
import subprocess
import imageio_ffmpeg
from dotenv import load_dotenv

load_dotenv()

# Setup ffmpeg
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
AudioSegment.converter = FFMPEG_EXE

def extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r'(?:v=|\/)([\w-]{11})(?:\?|&|$)',
        r'youtu\.be\/([\w-]{11})',
        r'embed\/([\w-]{11})',
    ]
    for pattern in patterns:
        if match := re.search(pattern, url):
            return match.group(1)
    return None

def download_youtube_audio(video_url, output_dir):
    """Downloads audio from YouTube using yt-dlp."""
    output_path = Path(output_dir) / "audio"
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': str(output_path),
        'quiet': True,
        'ffmpeg_location': FFMPEG_EXE
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    # yt-dlp might have added an extension
    downloaded_files = list(Path(output_dir).glob("audio.*"))
    if downloaded_files:
        return downloaded_files[0]
    return None

def transcribe_with_gemini(audio_path, api_key):
    """Transcribes audio using Gemini 1.5 Flash."""
    if not api_key:
        raise ValueError("Google API Key is required for Gemini transcription")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    audio_file = genai.upload_file(path=str(audio_path))

    while audio_file.state.name == "PROCESSING":
        time.sleep(2)
        audio_file = genai.get_file(audio_file.name)

    if audio_file.state.name == "FAILED":
        raise Exception("Gemini audio processing failed")

    prompt = """Please provide a verbatim transcription of this audio.
    Format the output as a JSON object with a key 'segments' containing a list of objects,
    each with 'start', 'end', and 'text' keys.
    The 'start' and 'end' should be in seconds (float).
    Include another key 'text' with the full combined text."""

    response = model.generate_content([audio_file, prompt])

    genai.delete_file(audio_file.name)

    # Try to parse JSON from response
    try:
        # Extract JSON block if present
        json_match = re.search(r'```json\n(.*?)\n```', response.text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))
        # Or search for any { ... } block
        json_match = re.search(r'(\{.*\})', response.text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))
        return json.loads(response.text)
    except:
        return {"text": response.text, "segments": []}

def transcribe_with_groq_whisper(audio_path, api_key):
    """Transcribes audio using Groq Whisper API."""
    if not api_key:
        raise ValueError("Groq API Key is required for Whisper transcription")
    client = Groq(api_key=api_key)

    audio_size_mb = os.path.getsize(audio_path) / (1024 * 1024)

    if audio_size_mb > 25:
        # Simple chunking for Groq
        audio = AudioSegment.from_file(audio_path)
        chunk_length_ms = 10 * 60 * 1000 # 10 minutes
        chunks = []
        for i in range(0, len(audio), chunk_length_ms):
            chunks.append(audio[i:i+chunk_length_ms])

        all_segments = []
        full_text = ""
        current_time = 0.0

        for i, chunk in enumerate(chunks):
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                chunk.export(tmp.name, format="mp3")
                tmp_path = tmp.name

            try:
                with open(tmp_path, "rb") as f:
                    resp = client.audio.transcriptions.create(
                        file=(f"chunk_{i}.mp3", f),
                        model="whisper-large-v3",
                        response_format="verbose_json"
                    )

                    # verbose_json returns segments
                    data = resp.model_dump()
                    for seg in data.get('segments', []):
                        seg['start'] += current_time
                        seg['end'] += current_time
                        all_segments.append(seg)
                    full_text += data.get('text', "") + " "
                    current_time += chunk.duration_seconds
            finally:
                os.unlink(tmp_path)

        return {"text": full_text.strip(), "segments": all_segments}
    else:
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), f),
                model="whisper-large-v3",
                response_format="verbose_json"
            )
            data = resp.model_dump()
            return {"text": data.get('text', ""), "segments": data.get('segments', [])}

def get_transcription(video_url, method="youtube", google_api_key=None, groq_api_key=None):
    video_id = extract_video_id(video_url)
    if not video_id:
        raise ValueError("Invalid YouTube URL")

    if method == "youtube":
        from youtube_transcript_api import YouTubeTranscriptApi
        try:
            transcript = YouTubeTranscriptApi().fetch(video_id)

            segments = []
            full_text = ""
            for t in transcript:
                segments.append({
                    "start": t.start,
                    "end": t.start + t.duration,
                    "text": t.text
                })
                full_text += t.text + " "
            return {"text": full_text.strip(), "segments": segments}
        except Exception as e:
            raise Exception(f"YouTube transcript not available: {e}. Try another method.")

    # For Gemini and Groq, we need the audio
    with tempfile.TemporaryDirectory() as tmpdir:
        downloaded_path = download_youtube_audio(video_url, tmpdir)
        if not downloaded_path:
            raise Exception("Failed to download audio")

        if method == "gemini":
            return transcribe_with_gemini(downloaded_path, google_api_key)
        elif method == "groq":
            return transcribe_with_groq_whisper(downloaded_path, groq_api_key)
