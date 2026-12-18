
import torch
import sys

from training.model import FluidCNN


# 1. Create the model
model = FluidCNN()

print("Model created successfully!")


# 2. Create dummy input
dummy_input = torch.randn(
    16, 3, 64, 64
)


# 3. Pass input through the model
with torch.no_grad():

    output = model(dummy_input)


# 4. Display dimensions
print("\nInput shape:")
print(dummy_input.shape)

print("\nOutput shape:")
print(output.shape)


# 5. Check output
assert output.shape == dummy_input.shape

print("\nCNN TEST PASSED!")

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Total trainable parameters:", total_parameters)

torch.save(
    model.state_dict(),
    "models/initial_fluid_model.pth"
)