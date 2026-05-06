import whisper
import json
import os

# 🔥 Load model (best for CPU)
model = whisper.load_model("small")

# 📁 Folders
audio_folder = "audios"
output_folder = "jsons"

os.makedirs(output_folder, exist_ok=True)

audios = os.listdir(audio_folder)

for audio in audios:
    if audio.endswith(".mp3"):

        # Remove extension
        name = os.path.splitext(audio)[0]

        # Output file path
        output_path = os.path.join(output_folder, f"{name}.json")

        # ✅ RESUME SUPPORT (skip already processed)
        if os.path.exists(output_path):
            print(f"Skipping: {audio}")
            continue

        # Extract number + title safely
        parts = name.split("_")
        number = parts[0] if len(parts) > 0 else "unknown"
        title = "_".join(parts[1:]) if len(parts) > 1 else "no_title"

        print(f"Processing: {number} | {title}")

        # 🔥 TRANSCRIBE + TRANSLATE TO ENGLISH
        result = model.transcribe(
            os.path.join(audio_folder, audio),
            task="translate",     # 🔥 KEY FIX
            fp16=False            # CPU safe
        )

        # 📦 Create chunks
        chunks = []
        for segment in result["segments"]:
            chunks.append({
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip()
            })

        # 📄 Final JSON structure
        data = {
            "number": number,
            "title": title,
            "full_text": result["text"].strip(),
            "chunks": chunks
        }

        # 💾 Save JSON (proper encoding)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"Saved: {output_path}\n")

print("✅ All files processed successfully!")