
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from training.model import FluidCNN

# Load training data
train_data = np.load("dataset/processed/train.npz")

X_train = train_data["X"]
Y_train = train_data["Y"]

# Load validation data
val_data = np.load("dataset/processed/validation.npz")

X_val = val_data["X"]
Y_val = val_data["Y"]

print("Training input:", X_train.shape)
print("Training target:", Y_train.shape)

print("Validation input:", X_val.shape)
print("Validation target:", Y_val.shape)

X_train = torch.from_numpy(X_train)
Y_train = torch.from_numpy(Y_train)

X_val = torch.from_numpy(X_val)
Y_val = torch.from_numpy(Y_val)

train_dataset = TensorDataset(
    X_train,
    Y_train
)

val_dataset = TensorDataset(
    X_val,
    Y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)

# Select computing device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Create model
model = FluidCNN().to(device)

# Loss function
criterion = nn.MSELoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


EPOCHS = 100

training_losses = []
validation_losses = []

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    # ---------------------------
    # Training
    # ---------------------------

    model.train()

    total_train_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Add small noise to training inputs
        noisy_inputs = inputs + torch.randn_like(inputs) * 0.005

        # Predict fluid change
        predictions = model(noisy_inputs)

        # Calculate error
        loss = criterion(predictions, targets)

        # Clear old gradients
        optimizer.zero_grad()

        # Calculate new gradients
        loss.backward()

        # Update network weights
        optimizer.step()

        total_train_loss += loss.item() * inputs.size(0)

    avg_train_loss = total_train_loss / len(train_dataset)

    # ---------------------------
    # Validation
    # ---------------------------

    model.eval()

    total_val_loss = 0.0

    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            total_val_loss += loss.item() * inputs.size(0)

    avg_val_loss = total_val_loss / len(val_dataset)

    # Save loss history
    training_losses.append(avg_train_loss)
    validation_losses.append(avg_val_loss)

    # Save best model
    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            "models/best_fluid_model.pth"
        )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {avg_train_loss:.8f} "
        f"Validation Loss: {avg_val_loss:.8f}"
    )

print("\nTRAINING COMPLETE!")
print("Best validation loss:", best_val_loss)

import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))

plt.plot(
    training_losses,
    label="Training Loss"
)

plt.plot(
    validation_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")

plt.title("CNN Training Progress")

plt.legend()

plt.grid(True)

plt.savefig("models/training_loss.png")

plt.show()