# https://github.com/groq/groq-api-cookbook/blob/main/tutorials/audio-chunking/audio_chunking_code.py
from groq import Groq, RateLimitError
from pydub import AudioSegment
import json
from pathlib import Path
from datetime import datetime
import time
import subprocess
import os
from dotenv import load_dotenv
import re
import sys
import concurrent.futures
from dataclasses import dataclass

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
API_KEY_COOLDOWN_SECONDS = 60
MAX_CONSECUTIVE_FAILURES = 6

# --- Directories Setup ---
base_temp_dir = Path(os.getcwd()) / "temp"
base_temp_dir.mkdir(exist_ok=True)
transcriptions_dir = Path("data/TroubleFait/transcription")
transcriptions_dir.mkdir(parents=True, exist_ok=True)

@dataclass
class APIKeyManager:
    """Manages the state of a single Groq API key."""
    name: str
    client: Groq
    status: str = "available"
    cooldown_until: float = 0.0
    consecutive_failures: int = 0

    def is_available(self) -> bool:
        if self.status == "cooling_down" and time.time() >= self.cooldown_until:
            print(f"API key '{self.name}' is now available after cooldown.")
            self.status = "available"
            self.consecutive_failures = 0
        return self.status == "available"

    def set_rate_limit(self):
        self.consecutive_failures += 1
        print(
            f"!!! RATE LIMIT HIT for API key '{self.name}'. "
            f"Consecutive failures: {self.consecutive_failures}/{MAX_CONSECUTIVE_FAILURES}."
        )
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            self.status = "disabled"
            print(f"--- API key '{self.name}' has been disabled for this run due to repeated rate limits. ---")
        else:
            self.status = "cooling_down"
            self.cooldown_until = time.time() + API_KEY_COOLDOWN_SECONDS
            print(f"    Key '{self.name}' will be on cooldown for {API_KEY_COOLDOWN_SECONDS} seconds.")

def initialize_api_keys() -> list[APIKeyManager]:
    """Scans environment variables and initializes APIKeyManager objects."""
    keys = []
    for key, value in os.environ.items():
        if key.startswith("GROQ_API_KEY_"):
            key_name = key.replace("GROQ_API_KEY_", "")
            if value:
                print(f"Found API key: {key_name}")
                client = Groq(api_key=value, max_retries=2)
                keys.append(APIKeyManager(name=key_name, client=client))
    
    if not keys:
        raise ValueError("No GROQ_API_KEY_* environment variables found. Please add at least one to your .env file.")
    return keys

def preprocess_audio(input_path: Path, output_path: Path) -> Path:
    """Converts audio to 16kHz mono FLAC using ffmpeg."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    print(f"Converting '{input_path.name}' to 16kHz mono FLAC...")
    try:
        subprocess.run([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(input_path),
            '-ar', '16000', '-ac', '1', '-c:a', 'flac', '-y', str(output_path)
        ], check=True)
        print(f"Preprocessed audio saved to: {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg conversion failed: {e}")

def prepare_chunks(audio_path: Path, chunk_dir: Path, chunk_length: int, overlap: int) -> list[tuple[int, int, Path]]:
    """Slices the master audio file into smaller chunks and saves them to disk."""
    if not chunk_dir.exists():
        print(f"Creating chunk directory: {chunk_dir}")
        chunk_dir.mkdir(parents=True)

    try:
        audio = AudioSegment.from_file(audio_path, format="flac")
    except Exception as e:
        raise RuntimeError(f"Failed to load preprocessed audio for chunking: {e}")

    chunk_ms = chunk_length * 1000
    overlap_ms = overlap * 1000
    step_ms = chunk_ms - overlap_ms
    
    chunks = []
    for i, start_ms in enumerate(range(0, len(audio), step_ms)):
        end_ms = min(start_ms + chunk_ms, len(audio))
        chunk_audio = audio[start_ms:end_ms]
        chunk_path = chunk_dir / f"chunk_{i:04d}.flac"
        
        if not chunk_path.exists():
            chunk_audio.export(chunk_path, format="flac")
        
        chunks.append((i, start_ms, chunk_path))
        
    print(f"Created/verified {len(chunks)} chunks in '{chunk_dir.name}'.")
    return chunks

def transcription_worker(key_manager: APIKeyManager, chunk_path: Path, chunk_idx: int, total_chunks: int, start_ms: int):
    """Worker function for parallel execution. Transcribes one chunk file."""
    print(f"Chunk {chunk_idx + 1}/{total_chunks}: Assigned to API key '{key_manager.name}'")
    try:
        start_time = time.time()
        with open(chunk_path, "rb") as audio_file:
            result = key_manager.client.audio.transcriptions.create(
                file=(chunk_path.name, audio_file, "audio/flac"),
                model="whisper-large-v3",
                language="fr",
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"]
            )
        api_time = time.time() - start_time
        print(f"Chunk {chunk_idx + 1}/{total_chunks}: Processed by '{key_manager.name}' in {api_time:.2f}s")
        return ("SUCCESS", chunk_idx, start_ms, result.model_dump())
    except RateLimitError:
        return ("RATE_LIMIT", chunk_idx, start_ms, None)
    except Exception as e:
        print(f"--- ERROR on chunk {chunk_idx + 1} with key '{key_manager.name}': {e} ---")
        return ("ERROR", chunk_idx, start_ms, e)

def find_longest_common_sequence(sequences: list[str], match_by_words: bool = True) -> str:
    """Finds optimal alignment between two sequences."""
    if not sequences: return ""
    if match_by_words:
        sequences = [[word for word in re.split(r'(\s+)', seq) if word] for seq in sequences]
    else:
        sequences = [list(seq) for seq in sequences]

    left_seq, total_seq = sequences[0], []
    for right_seq in sequences[1:]:
        left_len, right_len = len(left_seq), len(right_seq)
        max_matching, max_indices = 0.0, (left_len, left_len, 0, 0)
        for i in range(1, left_len + right_len + 1):
            eps = float(i) / 10000.0
            left_start, left_stop = max(0, left_len - i), min(left_len, left_len + right_len - i)
            right_start, right_stop = max(0, i - left_len), min(right_len, i)
            left, right = left_seq[left_start:left_stop], right_seq[right_start:right_stop]
            if len(left) != len(right): raise RuntimeError("Mismatched subsequences")
            matches = sum(a == b for a, b in zip(left, right))
            matching = matches / float(i) + eps
            if matches > 1 and matching > max_matching:
                max_matching, max_indices = matching, (left_start, left_stop, right_start, right_stop)
        
        l_start, l_stop, r_start, r_stop = max_indices
        l_mid, r_mid = (l_stop + l_start) // 2, (r_stop + r_start) // 2
        total_seq.extend(left_seq[:l_mid])
        left_seq = right_seq[r_mid:]
    total_seq.extend(left_seq)
    return "".join(total_seq)

def merge_transcripts(results: list[tuple[dict, int]]) -> dict:
    """Merges transcription chunks, handling overlaps intelligently."""
    print("\nMerging transcription results...")
    
    results.sort(key=lambda x: x[1])
    chunks = [res[0] for res in results]

    has_segments = any('segments' in chunk and chunk.get('segments') for chunk in chunks)
    has_words = any('words' in chunk and chunk.get('words') for chunk in chunks)
    
    all_words = []
    if has_words:
        for chunk, start_ms in results:
            chunk_start_s = start_ms / 1000
            for word in chunk.get('words', []):
                word['start'] += chunk_start_s
                word['end'] += chunk_start_s
                all_words.append(word)

    if not has_segments:
        print("No segments found. Merging full texts.")
        full_text = " ".join(chunk.get('text', '') for chunk in chunks)
        return {"text": full_text, "segments": [], "words": all_words}

    all_segments = []
    for chunk, start_ms in results:
        chunk_start_s = start_ms / 1000
        for segment in chunk.get('segments', []):
            segment['start'] += chunk_start_s
            segment['end'] += chunk_start_s
            all_segments.append(segment)
    
    if not all_segments:
        return {"text": "", "segments": [], "words": all_words}

    merged_segments = []
    current_segment = all_segments[0].copy()

    for next_segment in all_segments[1:]:
        if next_segment['start'] < current_segment['end']:
            combined_text = find_longest_common_sequence([current_segment['text'], next_segment['text']])
            current_segment['text'] = combined_text
            current_segment['end'] = max(current_segment['end'], next_segment['end'])
        else:
            merged_segments.append(current_segment)
            current_segment = next_segment.copy()
    
    merged_segments.append(current_segment)
    
    final_text = " ".join(s['text'].strip() for s in merged_segments)
    return {"text": final_text, "segments": merged_segments, "words": all_words}

def save_results(result: dict, audio_path: Path) -> Path:
    """Saves transcription results to .txt and .json files."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_path = transcriptions_dir / f"{audio_path.stem}_{timestamp}"
    
    try:
        with open(f"{base_path}.txt", 'w', encoding='utf-8') as f:
            f.write(result.get("text", ""))
        with open(f"{base_path}_full.json", 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        with open(f"{base_path}_segments.json", 'w', encoding='utf-8') as f:
            json.dump(result.get("segments", []), f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to {transcriptions_dir} with base name: {base_path.name}")
        return base_path
    except IOError as e:
        print(f"Error saving results: {e}")
        raise

def transcribe_audio_parallel(audio_path: Path, chunk_length: int = 600, overlap: int = 10):
    """
    Transcribes audio in chunks in parallel with stateful rate-limit handling,
    persistent chunking, and graceful shutdown.
    """
    api_keys = initialize_api_keys()
    base_name = audio_path.stem

    chunk_dir = base_temp_dir / f"{base_name}_chunks"
    processed_audio_path = base_temp_dir / f"{base_name}.preprocessed.flac"
    progress_path = transcriptions_dir / f"{base_name}.progress.json"

    if not processed_audio_path.exists():
        preprocess_audio(audio_path, processed_audio_path)
    else:
        print(f"Found existing preprocessed audio: {processed_audio_path}")

    all_chunks = prepare_chunks(processed_audio_path, chunk_dir, chunk_length, overlap)
    total_chunks = len(all_chunks)

    # --- FIX: Load progress and handle old list-based format ---
    completed_results = {}
    if progress_path.exists():
        print(f"\nFound existing progress file: {progress_path}")
        with open(progress_path, 'r', encoding='utf-8') as f:
            progress_data = json.load(f)

        if isinstance(progress_data, list):
            print("Old list-based progress file detected. Converting to new dictionary format...")
            start_ms_to_idx = {start_ms: idx for idx, start_ms, _ in all_chunks}
            migrated_results = {}
            for item in progress_data:
                if len(item) == 2 and isinstance(item[0], dict) and isinstance(item[1], int):
                    result_data, start_ms = item
                    if start_ms in start_ms_to_idx:
                        chunk_idx = start_ms_to_idx[start_ms]
                        migrated_results[str(chunk_idx)] = (result_data, start_ms)
            completed_results = migrated_results
            print(f"Successfully migrated {len(completed_results)} chunks.")
            # Overwrite the old file with the new format immediately
            with open(progress_path, 'w', encoding='utf-8') as f:
                json.dump(completed_results, f, indent=2)
                print("Progress file has been updated to the new format.")

        elif isinstance(progress_data, dict):
            completed_results = progress_data
        
        print(f"Resuming transcription. Loaded {len(completed_results)} completed chunks.")

    completed_indices = set(completed_results.keys())
    chunks_to_process = [(idx, start_ms, path) for idx, start_ms, path in all_chunks if str(idx) not in completed_indices]
    
    if not chunks_to_process:
        print("\nAll chunks already transcribed. Proceeding to merge.")
    else:
        print(f"\nProcessing {len(chunks_to_process)} remaining chunks using {len(api_keys)} API keys...")
        
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(api_keys)) as executor:
                unprocessed_queue = list(chunks_to_process)
                futures = {}

                while unprocessed_queue or futures:
                    usable_keys = [k for k in api_keys if k.status != 'disabled']
                    if not usable_keys and unprocessed_queue:
                        print("\nAll API keys are disabled or in cooldown with pending tasks. Stopping transcription.")
                        break

                    available_keys = [key for key in usable_keys if key.is_available()]
                    for key in available_keys:
                        if not unprocessed_queue or len(futures) >= len(api_keys): break
                        chunk_idx, start_ms, chunk_path = unprocessed_queue.pop(0)
                        future = executor.submit(transcription_worker, key, chunk_path, chunk_idx, total_chunks, start_ms)
                        futures[future] = (key, chunk_idx, start_ms, chunk_path)

                    if not available_keys and unprocessed_queue:
                        time.sleep(1)
                        continue
                    
                    if not futures: continue

                    done, _ = concurrent.futures.wait(futures.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        key, chunk_idx, start_ms, chunk_path = futures.pop(future)
                        status, _, _, result_data = future.result()

                        if status == "SUCCESS":
                            key.consecutive_failures = 0 # Reset failure count on success
                            completed_results[str(chunk_idx)] = (result_data, start_ms)
                            with open(progress_path, 'w', encoding='utf-8') as f:
                                json.dump(completed_results, f, indent=2)
                        elif status == "RATE_LIMIT":
                            key.set_rate_limit()
                            unprocessed_queue.insert(0, (chunk_idx, start_ms, chunk_path))
                        elif status == "ERROR":
                            print(f"Stopping due to unrecoverable error on chunk {chunk_idx + 1}. Progress saved.")
                            sys.exit(1)
            
            if unprocessed_queue:
                 print("\n" + "="*60)
                 print("Processing stopped before all chunks were complete.")
                 print(f"Remaining chunks to process: {len(unprocessed_queue)}")
                 print("This may be due to all API keys being disabled or on cooldown.")
                 print("Your progress has been saved. You can re-run the script later.")
                 print("="*60)
                 sys.exit(0)

        except KeyboardInterrupt:
            print("\n\n" + "="*60)
            print(">>> Ctrl+C detected. Shutting down gracefully. <<<")
            print("Your progress has been saved. You can re-run the script to resume.")
            print("="*60)
            sys.exit(130)

    print(f"\nTranscription of all {total_chunks} chunks is complete.")
    
    final_results_list = list(completed_results.values())
    final_merged_result = merge_transcripts(final_results_list)
    save_results(final_merged_result, audio_path)
    
    print("\nCleaning up temporary files...")
    try:
        if progress_path.exists(): progress_path.unlink()
        for _, _, chunk_file in all_chunks:
            if chunk_file.exists(): chunk_file.unlink()
        if chunk_dir.exists(): chunk_dir.rmdir()
        if processed_audio_path.exists(): processed_audio_path.unlink()
        print("Cleanup successful.")
    except OSError as e:
        print(f"Warning: Could not clean up all temporary files: {e}")

if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            input_file_path_str = sys.argv[1]
        else:
            input_file_path_str = input("Enter the path to your audio file: ")
            
        input_file_path = Path(input_file_path_str)
        if not input_file_path.exists():
            print(f"Error: File not found at '{input_file_path_str}'")
        else:
            transcribe_audio_parallel(input_file_path)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"\nA critical error occurred: {e}")
    except Exception as e:
        import traceback
        print(f"\nAn unexpected error occurred: {e}")
        traceback.print_exc()