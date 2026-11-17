from faster_whisper import WhisperModel
import time

model_size = "small"

# Run on GPU with FP16
#model = WhisperModel(model_size, device="cuda", compute_type="float16")

# or run on GPU with INT8
#model = WhisperModel(model_size, device="cuda", compute_type="int8_float16")
# or run on CPU with INT8
model = WhisperModel(model_size, device="cpu", compute_type="int8")

t0 = time.time()
segments, info = model.transcribe("audioTest.mp3", beam_size=1)
t1 = time.time()
print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))

print(f"Pure Inference Time: {t1 - t0:.2f} seconds")
