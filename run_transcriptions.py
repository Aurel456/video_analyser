import os
import subprocess
import sys

def transcribe_all_audio_in_directory():
    """
    Finds all .mp3 files in the target directory and runs the 
    parallel transcription script for each file.
    """
    audio_directory = "data/TroubleFait/audio"
    transcription_script = "src/parallel_audio_chunking_groq.py"

    if not os.path.isdir(audio_directory):
        print(f"Error: Audio directory not found at '{audio_directory}'")
        return

    if not os.path.isfile(transcription_script):
        print(f"Error: Transcription script not found at '{transcription_script}'")
        return

    audio_files = [f for f in os.listdir(audio_directory) if f.endswith(".mp3")]

    if not audio_files:
        print(f"No .mp3 files found in '{audio_directory}'")
        return

    print(f"Found {len(audio_files)} audio file(s) to transcribe.")

    for filename in audio_files:
        file_path = os.path.join(audio_directory, filename)
        print("\n" + "="*50)
        print(f"Processing: {file_path}")
        print("="*50)
        try:
            # We use sys.executable to ensure we're using the same python interpreter
            subprocess.run([sys.executable, transcription_script, file_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"An error occurred while processing {file_path}: {e}")
        except KeyboardInterrupt:
            print("\nProcess interrupted by user. Exiting.")
            break

if __name__ == "__main__":
    transcribe_all_audio_in_directory()