# Parallel & Resumable Audio Transcription with Groq API

This Python script transcribes large audio files efficiently by breaking them into smaller, overlapping chunks and processing them in parallel using multiple Groq API keys. It is designed for robustness, speed, and graceful failure handling, allowing you to resume a transcription job even if it's interrupted by rate limits or a manual stop (Ctrl+C).

## Key Features

-   **🚀 Parallel Processing**: Leverages multiple Groq API keys simultaneously to transcribe different chunks of the audio, significantly speeding up the process.
-   **🔄 Resumable & Stateful**: If the script is stopped, it saves its progress. You can re-run it on the same file, and it will pick up exactly where it left off, without re-transcribing completed chunks.
-   **🛡️ Intelligent Rate Limit Handling**:
    -   When an API key hits a rate limit, it's put on a 60-second cooldown without stopping the entire process.
    -   Other available keys continue to work.
    -   If a key repeatedly hits rate limits (6 consecutive times), it is automatically disabled for the rest of the run to prevent further issues.
-   **🚦 Graceful Shutdown**: You can safely stop the script at any time using `Ctrl+C`. It will catch the interruption and save all current progress before exiting.
-   **🔊 Automatic Audio Pre-processing**: Uses **FFmpeg** to automatically convert any input audio format into the required 16kHz mono FLAC format for the Whisper API.
-   **🧩 Intelligent Overlap Merging**: Transcribes overlapping audio chunks and uses a longest-common-sequence algorithm to seamlessly stitch the text back together, preventing lost words or awkward cuts at chunk boundaries.
-   **🧹 Automatic Cleanup**: Creates temporary files for pre-processed audio and chunks, then automatically deletes them upon successful completion.

## Prerequisites

1.  **Python 3.8+**
2.  **FFmpeg**: The script relies on FFmpeg for audio conversion. You must have it installed and accessible in your system's PATH.
    -   To check if you have it, run: `ffmpeg -version`
3.  **Groq API Keys**: You need at least one, but preferably multiple, Groq API keys.

## Setup and Configuration

1.  **Clone or Download**: Get the Python script (`transcribe_parallel.py`) and place it in a new project folder.

2.  **Install Dependencies**: Create a `requirements.txt` file in the same folder with the following content:

    **`requirements.txt`**
    ```
    groq
    pydub
    python-dotenv
    ```

    Then, install the packages using pip:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure API Keys**: Create a file named `.env` in the same directory. This file will securely store your API keys. Add your keys, one per line, following the format `GROQ_API_KEY_NAME=your-key-here`. The `NAME` part is a custom identifier for you to track which key is being used.

    **Example `.env` file:**
    ```env
    # You can name your keys whatever you want after GROQ_API_KEY_
    GROQ_API_KEY_PRIMARY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    GROQ_API_KEY_SECONDARY=gsk_yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy
    GROQ_API_KEY_TERTIARY=gsk_zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz
    ```

## How to Run

Execute the script from your terminal, providing the path to your audio file as an argument.

**Usage:**
```bash
python transcribe_parallel.py /path/to/your/audio.mp3
```
or on Windows:
```bash
python transcribe_parallel.py C:\path\to\your\audio.wav
```

If you run the script without providing a path, it will prompt you to enter one:
```bash
python transcribe_parallel.py
Enter the path to your audio file: /path/to/your/audio.mp3
```

## The Workflow: How It Works

1.  **Initialization**: The script sets up `temp` and `transcriptions` directories.
2.  **Pre-processing**: The input audio file is converted into a single `_preprocessed.flac` file inside the `temp` directory.
3.  **Chunking**: The pre-processed audio is sliced into smaller, overlapping `.flac` files, which are stored in a dedicated sub-directory (e.g., `temp/your_audio_name_chunks/`). This ensures that chunks don't need to be recreated if the script is resumed.
4.  **Resume Check**: The script looks for a `your_audio_name.progress.json` file in the `transcriptions` directory. If found, it loads the results of already-completed chunks and skips them.
5.  **Parallel Transcription**:
    -   The script creates a queue of chunks that need to be processed.
    -   It uses a thread pool to assign chunks to available API keys.
    -   If a key hits a rate limit, the chunk is returned to the queue, and the key is placed in a timed cooldown.
    -   Progress is saved to the `.progress.json` file after *every* successful transcription.
6.  **Merging**: Once all chunks are transcribed, the results are sorted by their start time. The script then merges the segments and text, intelligently handling the overlapping portions to create a single, coherent transcript.
7.  **Saving Final Output**: The final results are saved in multiple formats inside the `transcriptions` directory.
8.  **Cleanup**: The script deletes the `temp` directory for the processed file and the `.progress.json` file, leaving only the final transcription files.

## Output Files

Upon successful completion, the script will generate the following files in the `transcriptions/` directory, prefixed with your original audio file's name and a timestamp:

-   `your_audio_timestamp.txt`: A plain text file containing only the final, merged transcription.
-   `your_audio_timestamp_full.json`: A JSON file containing the full text, a list of all word-level timestamps, and a list of all merged segment-level timestamps.
-   `your_audio_timestamp_segments.json`: A JSON file containing only the list of merged segments with their start/end times and text.

## Troubleshooting

-   **`FileNotFoundError: [WinError 2] The system cannot find the file specified` (during ffmpeg call)**: This means `ffmpeg` is not installed or not in your system's PATH. Please install it from the official website and ensure it's accessible from your command line.
-   **`ValueError: No GROQ_API_KEY_* environment variables found`**: Make sure you have created the `.env` file in the correct directory and that it is named exactly `.env` (not `env.txt`). Also, ensure your keys follow the `GROQ_API_KEY_...` format.
-   **Script stops with "All API keys are disabled"**: This happens if all your keys have hit the rate limit `MAX_CONSECUTIVE_FAILURES` (default is 6) times in a row. Your progress is saved. You can either wait for the rate limit to reset (usually an hour) and re-run the script, or add more API keys to your `.env` file.