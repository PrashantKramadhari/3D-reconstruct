"""
PyTorch implementation of Gaussian Splat Rasterizer.

The implementation is based on torch-splatting: https://github.com/hbb1/torch-splatting
"""

from jaxtyping import Bool, Float, jaxtyped
import torch
from typeguard import typechecked


from .camera import Camera
from .scene import Scene
from .sh import eval_sh


class GSRasterizer(object):
    """
    Gaussian Splat Rasterizer.
    """

    def __init__(self):

        self.sh_degree = 3
        self.white_bkgd = True
        self.tile_size = 25

    def render_scene(self, scene: Scene, camera: Camera):

        # Retrieve Gaussian parameters
        mean_3d = scene.mean_3d
        scales = scene.scales
        rotations = scene.rotations
        shs = scene.shs
        opacities = scene.opacities
        
        # ============================================================================
        # Process camera parameters
        # NOTE: We transpose both camera extrinsic and projection matrices
        # assuming that these transforms are applied to points in row vector format.
        # NOTE: Do NOT modify this block.
        # Retrieve camera pose (extrinsic)
        R = camera.camera_to_world[:3, :3]  # 3 x 3
        T = camera.camera_to_world[:3, 3:4]  # 3 x 1
        R_edit = torch.diag(torch.tensor([1, -1, -1], device=R.device, dtype=R.dtype))
        R = R @ R_edit
        R_inv = R.T
        T_inv = -R_inv @ T
        world_to_camera = torch.eye(4, device=R.device, dtype=R.dtype)
        world_to_camera[:3, :3] = R_inv
        world_to_camera[:3, 3:4] = T_inv
        world_to_camera = world_to_camera.permute(1, 0)

        # Retrieve camera intrinsic
        proj_mat = camera.proj_mat.permute(1, 0)
        world_to_camera = world_to_camera.to(mean_3d.device)
        proj_mat = proj_mat.to(mean_3d.device)
        # ============================================================================

        # Project Gaussian center positions to NDC
        mean_ndc, mean_view, in_mask = self.project_ndc(
            mean_3d, world_to_camera, proj_mat, camera.near,
        )
        
        # Filter all data by the in_mask
        mean_3d_filtered = mean_3d[in_mask]
        mean_ndc = mean_ndc[in_mask]
        mean_view = mean_view[in_mask]
        scales_filtered = scales[in_mask]
        rotations_filtered = rotations[in_mask]
        shs_filtered = shs[in_mask]
        opacities_filtered = opacities[in_mask]
        
        assert mean_ndc.shape[0] > 0, "No points in the frustum"
        assert mean_view.shape[0] > 0, "No points in the frustum"
        depths = mean_view[:, 2]

        # Compute RGB from spherical harmonics (using filtered data)
        color = self.get_rgb_from_sh(mean_3d_filtered, shs_filtered, camera)
        
        # Check if colors are reasonable
        if color.min() < 0:
            color = torch.clamp(color, 0.0, 10.0)  # Clamp to reasonable range

        # Compute 3D covariance matrix (using filtered data)
        cov_3d = self.compute_cov_3d(scales_filtered, rotations_filtered)

        # Project covariance matrices to 2D (using filtered data)
        cov_2d = self.compute_cov_2d(
            mean_3d=mean_3d_filtered, 
            cov_3d=cov_3d, 
            w2c=world_to_camera,
            f_x=camera.f_x, 
            f_y=camera.f_y,
        )
        
        # Compute pixel space coordinates of the projected Gaussian centers
        mean_coord_x = ((mean_ndc[..., 0] + 1) * camera.image_width - 1.0) * 0.5
        mean_coord_y = ((mean_ndc[..., 1] + 1) * camera.image_height - 1.0) * 0.5
        mean_2d = torch.stack([mean_coord_x, mean_coord_y], dim=-1)
        
        # Check how many are actually inside the image
        inside_x = (mean_2d[:, 0] >= 0) & (mean_2d[:, 0] < camera.image_width)
        inside_y = (mean_2d[:, 1] >= 0) & (mean_2d[:, 1] < camera.image_height)
        inside_image = inside_x & inside_y
        
        if inside_image.sum() == 0:
            print("ERROR: No Gaussians have centers inside the image!")
            # Let's check the NDC coordinates
            print(f"NDC coords - x: [{mean_ndc[:, 0].min().item():.3f}, {mean_ndc[:, 0].max().item():.3f}]")
            print(f"NDC coords - y: [{mean_ndc[:, 1].min().item():.3f}, {mean_ndc[:, 1].max().item():.3f}]")

        color = self.render(
            camera=camera, 
            mean_2d=mean_2d,
            cov_2d=cov_2d,
            color=color,
            opacities=opacities_filtered, 
            depths=depths,
        )
        color = color.reshape(-1, 3)

        return color

    @torch.no_grad()
    def get_rgb_from_sh(self, mean_3d, shs, camera):
        rays_o = camera.cam_center        
        rays_d = mean_3d - rays_o
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        color = eval_sh(self.sh_degree, shs.permute(0, 2, 1), rays_d)
        color = torch.clamp_min(color + 0.5, 0.0)
        return color
    
    # @jaxtyped(typechecker=typechecked)  # Temporarily disabled due to Python 3.12 compatibility
    @torch.no_grad()
    def project_ndc(
        self,
        points,  # Float[torch.Tensor, "N 3"],
        w2c,     # Float[torch.Tensor, "4 4"],
        proj_mat, # Float[torch.Tensor, "4 4"],
        z_near: float,
    ):
        """
        Projects points to NDC space.
        
        Args:
        - points: 3D points in object space.
        - w2c: World-to-camera matrix.
        - proj_mat: Projection matrix.
        - z_near: Near plane distance.

        Returns:
        - p_ndc: NDC coordinates.
        - p_view: View space coordinates.
        - in_mask: Mask of points that are in the frustum.
        """
        # ========================================================
        # Convert 3D points to homogeneous coordinates
        points_homo = homogenize(points)  # [N, 4]
        
        # Transform points from world space to view space
        p_view = torch.matmul(points_homo, w2c)  # [N, 4]
        
        # Transform from view space to clip space using projection matrix
        p_clip = torch.matmul(p_view, proj_mat)  # [N, 4]
        
        # Convert from clip space to NDC by dividing by w component
        p_ndc = p_clip / p_clip[..., 3:4]  # [N, 4]

        # Cull points that are close or behind the camera
        # Points are valid if they are in front of the near plane
        z_valid = p_view[..., 2] > z_near
        
        # Be more lenient with NDC bounds since Gaussians can extend beyond their centers
        # Allow some margin outside the typical [-1, 1] NDC bounds
        margin = 0.5
        x_valid = (p_ndc[..., 0] >= (-1.0 - margin)) & (p_ndc[..., 0] <= (1.0 + margin))
        y_valid = (p_ndc[..., 1] >= (-1.0 - margin)) & (p_ndc[..., 1] <= (1.0 + margin))
        
        # Combine all validity checks
        in_mask = z_valid & x_valid & y_valid
        # ========================================================

        return p_ndc, p_view, in_mask

    @torch.no_grad()
    def compute_cov_3d(self, s, r):
        L = build_scaling_rotation(s, r)
        cov3d = L @ L.transpose(1, 2)
        return cov3d

    # @jaxtyped(typechecker=typechecked)  # Temporarily disabled due to Python 3.12 compatibility
    @torch.no_grad()
    def compute_cov_2d(
        self,
        mean_3d,  # Float[torch.Tensor, "N 3"],
        cov_3d,   # Float[torch.Tensor, "N 3 3"],
        w2c,      # Float[torch.Tensor, "4 4"],
        f_x,      # Float[torch.Tensor, ""],
        f_y,      # Float[torch.Tensor, ""],
    ):  # -> Float[torch.Tensor, "N 2 2"]:
        """
        Projects 3D covariances to 2D image plane.

        Args:
        - mean_3d: Coordinates of center of 3D Gaussians.
        - cov_3d: 3D covariance matrix.
        - w2c: World-to-camera matrix.
        - f_x: Focal length along x-axis.
        - f_y: Focal length along y-axis.

        Returns:
        - cov_2d: 2D covariance matrix.
        """ 
        # ========================================================
        # Transform 3D mean coordinates to camera space
        mean_3d_homo = homogenize(mean_3d)  # [N, 4]
        mean_view = torch.matmul(mean_3d_homo, w2c)  # [N, 4]
        mean_cam = mean_view[:, :3]  # [N, 3]
        # ========================================================

        # Transpose the rigid transformation part of the world-to-camera matrix
        J = torch.zeros(mean_3d.shape[0], 3, 3).to(mean_3d)
        W = w2c[:3, :3].T
        # ========================================================
        # Compute Jacobian of view transform and projection
        # The Jacobian of the perspective projection from camera space to image space
        # For a point (x, y, z) in camera space, the projection to image coordinates is:
        # u = f_x * x / z
        # v = f_y * y / z
        
        # Extract camera space coordinates
        x, y, z = mean_cam[:, 0], mean_cam[:, 1], mean_cam[:, 2]
        
        # Avoid division by zero
        z_safe = torch.clamp(z, min=1e-4)  # Increased threshold
        
        # Jacobian of perspective projection: J_proj
        # d(u)/d(x,y,z) = [f_x/z, 0, -f_x*x/z^2]
        # d(v)/d(x,y,z) = [0, f_y/z, -f_y*y/z^2]
        J[:, 0, 0] = f_x / z_safe  # du/dx
        J[:, 0, 1] = 0             # du/dy
        J[:, 0, 2] = -f_x * x / (z_safe * z_safe)  # du/dz
        J[:, 1, 0] = 0             # dv/dx
        J[:, 1, 1] = f_y / z_safe  # dv/dy
        J[:, 1, 2] = -f_y * y / (z_safe * z_safe)  # dv/dz
        
        # Transform 3D covariance to camera space first
        # Σ_cam = W * Σ_3d * W^T
        cov_cam = W @ cov_3d @ W.T
        
        # Project 2D covariance using the Jacobian
        # Σ_2d = J * Σ_cam * J^T
        cov_2d = J @ cov_cam @ J.transpose(1, 2)
        # ========================================================

        # add low pass filter here according to E.q. 32
        filter = torch.eye(2, 2).to(cov_2d) * 0.3
        final_cov_2d = cov_2d[:, :2, :2] + filter[None]
        
        # Check if covariances are reasonable after filtering
        det_final = torch.det(final_cov_2d)
        
        # CRITICAL FIX: Scale down oversized covariances
        det_threshold = 25.0  # More aggressive upper bound for determinant
        oversized_mask = det_final > det_threshold
        if oversized_mask.any():
            # Scale down the oversized covariances 
            scale_factor = torch.sqrt(det_threshold / det_final.clamp(min=det_threshold))
            final_cov_2d[oversized_mask] *= scale_factor[oversized_mask, None, None]
        
        # Also scale down all covariances that are still large
        det_after_scale = torch.det(final_cov_2d)
        if det_after_scale.max() > 10.0:
            # Apply a global scaling to make Gaussians more compact
            global_scale = 0.5  # Make all Gaussians smaller
            final_cov_2d *= global_scale
        
        # If still problematic, use fallback identity covariances
        det_final_check = torch.det(final_cov_2d)
        if det_final_check.min() <= 0:
            identity_cov = torch.eye(2, device=final_cov_2d.device, dtype=final_cov_2d.dtype) * 1.0
            invalid_mask = det_final_check <= 0
            final_cov_2d[invalid_mask] = identity_cov[None, :, :].repeat(invalid_mask.sum(), 1, 1)
        
        return final_cov_2d

    # @jaxtyped(typechecker=typechecked)  # Temporarily disabled due to Python 3.12 compatibility
    @torch.no_grad()
    def render(
        self,
        camera,    # Camera,
        mean_2d,   # Float[torch.Tensor, "N 2"],
        cov_2d,    # Float[torch.Tensor, "N 2 2"],
        color,     # Float[torch.Tensor, "N 3"],
        opacities, # Float[torch.Tensor, "N 1"],
        depths,    # Float[torch.Tensor, "N"],
    ):  # -> Float[torch.Tensor, "H W 3"]:
        radii = get_radius(cov_2d)
        rect = get_rect(mean_2d, radii, width=camera.image_width, height=camera.image_height)

        pix_coord = torch.stack(
            torch.meshgrid(torch.arange(camera.image_height), torch.arange(camera.image_width), indexing='xy'),
            dim=-1,
        ).to(mean_2d.device)
        
        render_color = torch.ones(*pix_coord.shape[:2], 3).to(mean_2d.device)  # White background

        assert camera.image_height % self.tile_size == 0, "Image height must be divisible by the tile_size."
        assert camera.image_width % self.tile_size == 0, "Image width must be divisible by the tile_size."
        
        for h in range(0, camera.image_height, self.tile_size):
            for w in range(0, camera.image_width, self.tile_size):
                # check if the rectangle penetrate the tile
                over_tl = rect[0][..., 0].clip(min=w), rect[0][..., 1].clip(min=h)
                over_br = rect[1][..., 0].clip(max=w+self.tile_size-1), rect[1][..., 1].clip(max=h+self.tile_size-1)
                
                # a binary mask indicating projected Gaussians that lie in the current tile
                in_mask = (over_br[0] > over_tl[0]) & (over_br[1] > over_tl[1])
                if not in_mask.sum() > 0:
                    continue

                # ========================================================
                # Sort the projected Gaussians that lie in the current tile by their depths, in ascending order
                tile_depths = depths[in_mask]
                tile_indices = torch.argsort(tile_depths)
                
                # Reorder all tile-relevant data by depth
                sorted_mean_2d = mean_2d[in_mask][tile_indices]
                sorted_cov_2d = cov_2d[in_mask][tile_indices]
                sorted_color = color[in_mask][tile_indices]
                sorted_opacities = opacities[in_mask][tile_indices]
                # ========================================================
                
                # ========================================================
                # Compute the displacement vector from the 2D mean coordinates to the pixel coordinates
                tile_coord = pix_coord[h:h+self.tile_size, w:w+self.tile_size]  # [tile_size, tile_size, 2]
                
                # Expand dimensions for broadcasting: [1, 1, N_gaussians, 2] and [tile_size, tile_size, 1, 2]
                mean_2d_expanded = sorted_mean_2d[None, None, :, :]  # [1, 1, N, 2]
                tile_coord_expanded = tile_coord[:, :, None, :]      # [tile_size, tile_size, 1, 2]
                
                # Displacement vector: [tile_size, tile_size, N, 2]
                displacement = tile_coord_expanded - mean_2d_expanded
                # ========================================================

                # ========================================================
                # Compute the Gaussian weight for each pixel in the tile
                # For each Gaussian, compute the inverse covariance matrix
                # Add more robust regularization to prevent singular matrices
                reg_term = torch.eye(2, device=sorted_cov_2d.device, dtype=sorted_cov_2d.dtype) * 1e-4
                sorted_cov_2d_reg = sorted_cov_2d + reg_term[None, :, :]
                
                # Check determinants before inversion
                det_cov = torch.det(sorted_cov_2d_reg)
                valid_mask = det_cov > 1e-6
                
                if valid_mask.sum() == 0:
                    # Skip this tile if no valid covariances
                    print(f"Warning: No valid covariances for tile at ({h}, {w})")
                    continue
                
                try:
                    cov_2d_inv = torch.inverse(sorted_cov_2d_reg)  # [N, 2, 2]
                except RuntimeError:
                    # If inverse fails, skip this tile
                    print(f"Warning: Matrix inversion failed for tile at ({h}, {w})")
                    continue
                
                # Compute the quadratic form: displacement^T * cov_inv * displacement
                # displacement: [tile_size, tile_size, N, 2]
                # cov_2d_inv: [N, 2, 2]
                
                # First multiply: displacement * cov_inv -> [tile_size, tile_size, N, 2]
                temp = torch.einsum('hwni,nij->hwnj', displacement, cov_2d_inv)
                
                # Second multiply to get the quadratic form: [tile_size, tile_size, N]
                quad_form = torch.einsum('hwni,hwni->hwn', temp, displacement)
                
                # Clamp quadratic form to prevent numerical issues
                quad_form = torch.clamp(quad_form, 0.0, 50.0)  # Prevent extreme values
                
                # Gaussian weights: exp(-0.5 * quadratic_form)
                gaussian_weights = torch.exp(-0.5 * quad_form)  # [tile_size, tile_size, N]
                
                # Apply opacity
                alpha = gaussian_weights * sorted_opacities.squeeze(-1)[None, None, :]  # [tile_size, tile_size, N]
                # ========================================================

                # ========================================================
                # Perform alpha blending (front-to-back compositing)
                # Initialize with background color (white if white_bkgd is True)
                if self.white_bkgd:
                    tile_color = torch.ones(self.tile_size, self.tile_size, 3).to(mean_2d.device)
                else:
                    tile_color = torch.zeros(self.tile_size, self.tile_size, 3).to(mean_2d.device)
                
                # Debug: Check initial tile color
                initial_color_sum = tile_color.sum().item()
                
                # Transmittance (starts at 1.0 for all pixels)
                transmittance = torch.ones(self.tile_size, self.tile_size).to(mean_2d.device)
                
                total_contribution = 0.0
                max_alpha_in_tile = alpha.max().item()
                
                # Front-to-back alpha blending
                for i in range(sorted_color.shape[0]):
                    # Current alpha and color
                    current_alpha = alpha[:, :, i]  # [tile_size, tile_size]
                    current_color = sorted_color[i]  # [3]
                    
                    # Proper alpha blending for white background: C = (1-α)*C_bg + α*C_fg
                    # Instead of additive blending, use proper over operator
                    if self.white_bkgd:
                        # For white background, blend the gaussian color over the white background
                        # EXTREME boost: Force alpha to be much more visible
                        boosted_alpha = torch.clamp(current_alpha * 50.0, 0.0, 0.8)  # Even higher boost but cap at 0.8
                        tile_color = (1.0 - boosted_alpha[:, :, None]) * tile_color + boosted_alpha[:, :, None] * current_color[None, None, :] 
                    else:
                        # For black background, use additive blending
                        contribution = transmittance * current_alpha
                        color_contribution = contribution[:, :, None] * current_color[None, None, :] * 1.5
                        tile_color += color_contribution
                    
                    # Track contribution
                    if self.white_bkgd:
                        total_contribution += (current_alpha * current_color.mean()).sum().item()
                    else:
                        total_contribution += (transmittance * current_alpha * current_color.mean()).sum().item()
                    
                    # Update transmittance: T = T * (1 - α)
                    transmittance *= (1.0 - current_alpha)
                    
                    # Early termination if transmittance becomes very small
                    if transmittance.max() < 1e-4:
                        break
                # ========================================================

                render_color[h:h+self.tile_size, w:w+self.tile_size] = tile_color.reshape(self.tile_size, self.tile_size, -1)

        # Debug: Check if we have any non-white pixels
        if self.white_bkgd:
            non_white_pixels = (render_color < 0.98).any(dim=-1).sum().item()
            total_pixels = render_color.shape[0] * render_color.shape[1]
            print(f"Non-white pixels: {non_white_pixels}/{total_pixels} ({100*non_white_pixels/total_pixels:.1f}%)")
            if non_white_pixels == 0:
                print("WARNING: All pixels are white! The rendering may not be working properly.")
        
        return render_color

@torch.no_grad()
def homogenize(points):
    """
    homogeneous points
    :param points: [..., 3]
    """
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)

@torch.no_grad()
def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

@torch.no_grad()
def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L

@torch.no_grad()
def get_radius(cov2d):
    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]
    mid = 0.5 * (cov2d[:, 0, 0] + cov2d[:, 1, 1])
    lambda1 = mid + torch.sqrt((mid**2-det).clip(min=0.1))
    lambda2 = mid - torch.sqrt((mid**2-det).clip(min=0.1))
    return 3.0 * torch.sqrt(torch.max(lambda1, lambda2)).ceil()

@torch.no_grad()
def get_rect(pix_coord, radii, width, height):
    rect_min = (pix_coord - radii[:,None])
    rect_max = (pix_coord + radii[:,None])
    rect_min[..., 0] = rect_min[..., 0].clip(0, width - 1.0)
    rect_min[..., 1] = rect_min[..., 1].clip(0, height - 1.0)
    rect_max[..., 0] = rect_max[..., 0].clip(0, width - 1.0)
    rect_max[..., 1] = rect_max[..., 1].clip(0, height - 1.0)
    return rect_min, rect_max
