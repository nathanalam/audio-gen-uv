import torch
from audiocraft.models import musicgen
from audiocraft.data.audio import audio_write

sound_description = input("Enter a sound description: ")

# Auto-detect device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

print("Loading model...")
# CHANGED: "medium" -> "small" (and used the full ID to suppress the warning)
model = musicgen.MusicGen.get_pretrained("facebook/musicgen-small", device=device)

model.set_generation_params(duration=10)

print("Generating audio...")
res = model.generate(
    [
        sound_description,
    ],
    progress=True,
)

# FIX: Use res[0] to get the first (and only) audio clip from the batch
audio_write(
    f"output",
    res[0].cpu(),
    model.sample_rate,
    strategy="loudness",
    loudness_compressor=True,
)

print("Success! Audio saved to 'output.wav'")
