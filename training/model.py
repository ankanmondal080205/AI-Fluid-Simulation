
import torch
import torch.nn as nn


class FluidCNN(nn.Module):

    def __init__(self):

        super(FluidCNN, self).__init__()

        self.network = nn.Sequential(

            # First convolution
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # Second convolution
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # Third convolution
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # Output convolution
            nn.Conv2d(
                in_channels=64,
                out_channels=3,
                kernel_size=3,
                padding=1
            )

        )


    def forward(self, x):

        return self.network(x)
