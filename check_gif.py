from PIL import Image

gif = Image.open("models/fluid_comparison.gif")

print("GIF frame count:", gif.n_frames)
print("GIF duration:", gif.info.get("duration"), "ms")
print("GIF size:", gif.size)

if gif.n_frames > 1:
    print("SUCCESS: Animation detected!")
else:
    print("ERROR: GIF contains only one frame.")