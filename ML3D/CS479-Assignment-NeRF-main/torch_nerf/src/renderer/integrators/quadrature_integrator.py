"""
Integrator implementing quadrature rule.
"""

from typing import Tuple
from beartype import beartype as typechecked

from jaxtyping import Float, jaxtyped
import torch
from torch_nerf.src.renderer.integrators.integrator_base import IntegratorBase


class QuadratureIntegrator(IntegratorBase):
    """
    Numerical integrator which approximates integral using quadrature.
    """

    @jaxtyped(typechecker=typechecked)
    def integrate_along_rays(
        self,
        sigma: Float[torch.Tensor, "num_ray num_sample"],
        radiance: Float[torch.Tensor, "num_ray num_sample 3"],
        delta: Float[torch.Tensor, "num_ray num_sample"],
    ) -> Tuple[Float[torch.Tensor, "num_ray 3"], Float[torch.Tensor, "num_ray num_sample"]]:
        """
        Computes quadrature rule to approximate integral involving in volume rendering.
        Pixel colors are computed as weighted sums of radiance values collected along rays.

        For details on the quadrature rule, refer to 'Optical models for
        direct volume rendering (IEEE Transactions on Visualization and Computer Graphics 1995)'.

        Args:
            sigma: Density values sampled along rays.
            radiance: Radiance values sampled along rays.
            delta: Distance between adjacent samples along rays.

        Returns:
            rgbs: Pixel colors computed by evaluating the volume rendering equation.
            weights: Weights used to determine the contribution of each sample to the final pixel color.
                A weight at a sample point is defined as a product of transmittance and opacity,
                where opacity (alpha) is defined as 1 - exp(-sigma * delta).
        """
        
        # Step 1: Compute opacity (alpha) values
        # Alpha represents the probability that a ray terminates at this sample
        # Formula: alpha = 1 - exp(-sigma * delta)
        alpha = 1.0 - torch.exp(-sigma * delta)  # [num_ray, num_sample]
        
        # Step 2: Compute transmittance values
        # Transmittance represents the probability that a ray reaches this sample
        # We need cumulative sum of (sigma * delta) up to (but not including) current sample
        
        # Compute sigma * delta for all samples
        sigma_delta = sigma * delta  # [num_ray, num_sample]
        
        # Compute cumulative sum excluding the current sample (prefix sum)
        # We want T_i = exp(-sum(sigma_delta[0:i])), so we need cumsum shifted by 1
        
        # Pad with zeros at the beginning and remove the last element
        # This gives us cumsum up to (but not including) current index
        sigma_delta_shifted = torch.cat([
            torch.zeros_like(sigma_delta[..., :1]),  # [num_ray, 1] - zeros for first sample
            sigma_delta[..., :-1]  # [num_ray, num_sample-1] - shift sigma_delta
        ], dim=-1)  # [num_ray, num_sample]
        
        # Compute cumulative sum to get total optical depth up to each sample
        cumulative_sigma_delta = torch.cumsum(sigma_delta_shifted, dim=-1)  # [num_ray, num_sample]
        
        # Compute transmittance: T = exp(-cumulative_optical_depth)
        transmittance = torch.exp(-cumulative_sigma_delta)  # [num_ray, num_sample]
        
        # Step 3: Compute weights
        # Weight = transmittance * opacity
        weights = transmittance * alpha  # [num_ray, num_sample]
        
        # Step 4: Compute final RGB colors
        # RGB = sum over samples of (weight * radiance)
        # weights: [num_ray, num_sample] -> [num_ray, num_sample, 1] for broadcasting
        # radiance: [num_ray, num_sample, 3]
        rgbs = torch.sum(weights.unsqueeze(-1) * radiance, dim=1)  # [num_ray, 3]
        
        return rgbs, weights
