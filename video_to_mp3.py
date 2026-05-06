import os
import subprocess

files = os.listdir("videos")

for file in files:
    input_path = os.path.join("videos", file)
    output_name = os.path.splitext(file)[0] + ".mp3"
    output_path = os.path.join("audios", output_name)

    print(f"Converting: {file}")

    subprocess.run(["ffmpeg", "-i", input_path, output_path])