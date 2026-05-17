"""
Pytorch implementation of MLP used in NeRF (ECCV 2020).
"""

from typing import Tuple
from beartype import beartype as typechecked

from jaxtyping import Float, jaxtyped
import torch
import torch.nn as nn


class NeRF(nn.Module):
    """
    A multi-layer perceptron (MLP) used for learning neural radiance fields.

    For architecture details, please refer to 'NeRF: Representing Scenes as
    Neural Radiance Fields for View Synthesis (ECCV 2020, Best paper honorable mention)'.

    Attributes:
        pos_dim (int): Dimensionality of coordinate vectors of sample points.
        view_dir_dim (int): Dimensionality of view direction vectors.
        feat_dim (int): Dimensionality of feature vector within forward propagation.
    """

    def __init__(
        self,
        pos_dim: int,
        view_dir_dim: int,
        feat_dim: int = 256,
    ) -> None:
        """
        Constructor of class 'NeRF'.
        """
        super().__init__()

        self.pos_dim = pos_dim
        self.view_dir_dim = view_dir_dim
        self.feat_dim = feat_dim

        # Input fully-connected layer
        self.input_layer = nn.Linear(pos_dim, feat_dim)

        # Nine fully-connected layers (including skip connection)
        self.hidden_layers = nn.ModuleList([
            nn.Linear(feat_dim, feat_dim),                    # Layer 1
            nn.Linear(feat_dim, feat_dim),                    # Layer 2
            nn.Linear(feat_dim, feat_dim),                    # Layer 3
            nn.Linear(feat_dim, feat_dim),                    # Layer 4
            nn.Linear(feat_dim + pos_dim, feat_dim),          # Layer 5 (skip connection)
            nn.Linear(feat_dim, feat_dim),                    # Layer 6
            nn.Linear(feat_dim, feat_dim),                    # Layer 7
            nn.Linear(feat_dim, feat_dim),                    # Layer 8
            nn.Linear(feat_dim, feat_dim + 1),                # Layer 9 (output features + density)
        ])

        # Output layers for color prediction
        self.feature_layer = nn.Linear(feat_dim, feat_dim)
        self.color_layer = nn.Linear(feat_dim + view_dir_dim, 3)

        # Activation functions
        self.relu = nn.ReLU()

    @jaxtyped(typechecker=typechecked)
    def forward(
        self,
        pos: Float[torch.Tensor, "num_sample pos_dim"],
        view_dir: Float[torch.Tensor, "num_sample view_dir_dim"],
    ) -> Tuple[Float[torch.Tensor, "num_sample 1"], Float[torch.Tensor, "num_sample 3"]]:
        """
        Predicts color and density.

        Given sample point coordinates and view directions,
        predict the corresponding radiance (RGB) and density (sigma).

        Args:
            pos: The positional encodings of sample points coordinates on rays.
            view_dir: The positional encodings of ray directions.

        Returns:
            sigma: The density predictions evaluated at the given sample points.
            radiance: The radiance predictions evaluated at the given sample points.
        """

        # Store input position for skip connection
        input_pos = pos
        
        # Input fully-connected layer
        x = self.relu(self.input_layer(pos))

        # Process through first 4 hidden layers
        for i in range(4):
            x = self.relu(self.hidden_layers[i](x))

        # Skip connection: concatenate input position with current features
        x = torch.cat([x, input_pos], dim=-1)

        # Process through next 4 hidden layers (layers 4-7)
        for i in range(4, 8):
            x = self.relu(self.hidden_layers[i](x))

        # 9th hidden layer - outputs features + density
        output = self.hidden_layers[8](x)
        
        # Split output into features and density
        features = output[:, :-1]  # All but last dimension
        sigma = output[:, -1:]     # Last dimension is density
        
        # Apply ReLU to ensure positive density
        sigma = self.relu(sigma)

        # Process features for color prediction
        features = self.relu(self.feature_layer(features))

        # Concatenate features with view direction
        color_input = torch.cat([features, view_dir], dim=-1)

        # Output fully-connected layer for color
        radiance = self.color_layer(color_input)
        
        # Apply sigmoid to ensure RGB values are in [0, 1]
        radiance = torch.sigmoid(radiance)

        return sigma, radiance
