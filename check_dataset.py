
import numpy as np
from pathlib import Path

files = sorted(Path("dataset/raw").glob("*.npy"))

print("Number of simulations:", len(files))

for file in files:

    data = np.load(file)

    print("\nFile:", file.name)

    print("Shape:", data.shape)

    print("Data type:", data.dtype)

    print("Minimum:", data.min())

    print("Maximum:", data.max())

    print("Contains NaN:", np.isnan(data).any())

    print("Contains infinity:", np.isinf(data).any())
