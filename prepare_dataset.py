
import numpy as np
from pathlib import Path

# ---------------------------------------
# 1. Dataset configuration
# ---------------------------------------

RAW_DIR = Path("dataset/raw")
PROCESSED_DIR = Path("dataset/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

# ---------------------------------------
# 2. Find simulation files
# ---------------------------------------

files = sorted(RAW_DIR.glob("simulation_*.npy"))

if len(files) < 3:
    raise ValueError("At least 3 simulations are required.")

print("Total simulations:", len(files))

# ---------------------------------------
# 3. Split complete simulations
# ---------------------------------------

rng.shuffle(files)

total = len(files)

train_count = int(total * 0.70)
val_count = int(total * 0.15)

train_files = files[:train_count]

val_files = files[
    train_count:train_count + val_count
]

test_files = files[
    train_count + val_count:
]

print("Training simulations:", len(train_files))
print("Validation simulations:", len(val_files))
print("Testing simulations:", len(test_files))

# ---------------------------------------
# 4. Load training states
# ---------------------------------------

training_states = []

for file in train_files:

    data = np.load(file).astype(np.float32)

    if data.ndim != 4 or data.shape[1] != 3:
        raise ValueError(f"Unexpected data shape: {file}")

    training_states.append(data)

training_states = np.concatenate(
    training_states,
    axis=0
)

# ---------------------------------------
# 5. Calculate normalization scales
# ---------------------------------------

# One scale for each channel.
# Calculated using training data only.

scales = np.max(
    np.abs(training_states),
    axis=(0, 2, 3)
)

scales = np.maximum(scales, 1e-6)

print("\nNormalization scales:")
print("Density:", scales[0])
print("Velocity X:", scales[1])
print("Velocity Y:", scales[2])

# ---------------------------------------
# 6. Create input-target pairs
# ---------------------------------------

def create_pairs(simulation_files):

    inputs = []
    targets = []

    for file in simulation_files:

        frames = np.load(file).astype(np.float32)

        # Current fluid state
        current = frames[:-1]

        # Next fluid state
        next_frame = frames[1:]

        # Predict the change
        difference = next_frame - current

        # Normalize using training scales
        current = current / scales[None, :, None, None]

        difference = (
            difference / scales[None, :, None, None]
        )

        inputs.append(current)
        targets.append(difference)

    return (
        np.concatenate(inputs, axis=0),
        np.concatenate(targets, axis=0)
    )

# ---------------------------------------
# 7. Prepare all three datasets
# ---------------------------------------

X_train, Y_train = create_pairs(train_files)

X_val, Y_val = create_pairs(val_files)

X_test, Y_test = create_pairs(test_files)

# ---------------------------------------
# 8. Save processed datasets
# ---------------------------------------

np.savez_compressed(
    PROCESSED_DIR / "train.npz",
    X=X_train,
    Y=Y_train
)

np.savez_compressed(
    PROCESSED_DIR / "validation.npz",
    X=X_val,
    Y=Y_val
)

np.savez_compressed(
    PROCESSED_DIR / "test.npz",
    X=X_test,
    Y=Y_test
)

# Save normalization parameters separately
np.save(
    PROCESSED_DIR / "scales.npy",
    scales
)

# ---------------------------------------
# 9. Display results
# ---------------------------------------

print("\nDATASET PREPARATION COMPLETE!")

print("\nTraining:")
print("X:", X_train.shape)
print("Y:", Y_train.shape)

print("\nValidation:")
print("X:", X_val.shape)
print("Y:", Y_val.shape)

print("\nTesting:")
print("X:", X_test.shape)
print("Y:", Y_test.shape)

print("\nAll values finite:",
      np.isfinite(X_train).all()
      and np.isfinite(Y_train).all()
      and np.isfinite(X_val).all()
      and np.isfinite(Y_val).all()
      and np.isfinite(X_test).all()
      and np.isfinite(Y_test).all())
