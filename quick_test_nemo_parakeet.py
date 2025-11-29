import nemo.collections.asr as nemo_asr
from pathlib import Path

# Load the multilingual model
model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v3")

# Path to your audio file (wav or flac)
audio_file = "test_300s.mp3"

# Transcribe
result = model.transcribe([audio_file], timestamps=True)[0]
print("\n--- TRANSCRIPT ---\n")
print(result['text'])

# Optional: print timestamps
for seg in result['timestamp']['segment']:
    print(f"{seg['start']:.2f}s - {seg['end']:.2f}s: {seg['segment']}")
