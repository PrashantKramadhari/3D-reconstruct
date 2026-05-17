# Codebase Overview: 3D Gaussian Splatting Renderer

KAIST CS479 Assignment 3 — PyTorch implementation of a Gaussian Splat rasterizer for novel view synthesis.

---

## What it does

Given a pre-trained set of **3D Gaussian Splats** (stored as `.ply` files) and a sequence of camera poses, the renderer produces RGB images from those viewpoints. The pipeline is:

```
.ply file  →  Scene  →  GSRasterizer  →  rendered image (PNG / MP4)
```

No training happens here — only inference/rendering.

---

## File map

```
render.py           Entry point. Loads scene + cameras, runs renderer, saves images/video.
evaluate.py         Computes LPIPS / PSNR / SSIM against ground-truth test images.
render_all.sh       Loops render.py over all four scenes (chair, lego, materials, drums).

src/
  scene.py          Dataclass holding per-splat tensors (N splats).
  camera.py         Dataclass holding intrinsic + extrinsic camera parameters.
  renderer.py       Core rasterizer (GSRasterizer class + helper functions).
  sh.py             Spherical Harmonic evaluation (hardcoded up to degree 4).
  constants.py      USE_HALF flag — halves image resolution when True.

data/
  *.ply             Pre-trained splat files (one per scene).
  nerf_synthetic/   Ground-truth test images + camera transforms JSON files.
```

---

## Key data structures

### `Scene` (`src/scene.py`)
Holds N Gaussian splats as tensors:

| Field | Shape | Meaning |
|---|---|---|
| `mean_3d` | `[N, 3]` | 3D center position of each splat |
| `shs` | `[N, K, 3]` | Spherical Harmonic coefficients (K = 16 for degree 3) |
| `opacities` | `[N, 1]` | Opacity ∈ [0,1], after sigmoid activation |
| `scales` | `[N, 3]` | Axis scales (x,y,z), after exp activation |
| `rotations` | `[N, 4]` | Quaternion (w,x,y,z), unit-normalized |

### `Camera` (`src/camera.py`)
Holds all intrinsic + extrinsic parameters for one viewpoint:
- `camera_to_world` — 4×4 pose matrix (c2w)
- `proj_mat` — 4×4 OpenGL-style projection matrix
- `f_x`, `f_y` — focal lengths in pixels
- `image_width`, `image_height`, `near`, `far`

---

## Rendering pipeline (`GSRasterizer.render_scene`)

```
1. project_ndc()       World-space centers → NDC; cull splats behind near plane
2. get_rgb_from_sh()   SH coefficients + view direction → RGB color per splat
3. compute_cov_3d()    Scale + rotation quaternion → 3×3 world-space covariance
4. compute_cov_2d()    3D covariance → 2×2 image-space covariance via Jacobian
5. render()            Tile-based alpha blending → final H×W×3 image
```

---

## Step-by-step breakdown

### Step 1 — `project_ndc`
Transforms each splat center:
- World → Camera (view) space: `p_view = p_homo @ w2c`
- Camera → Clip space: `p_clip = p_view @ proj_mat`
- Clip → NDC: `p_ndc = p_clip / p_clip[..., 3]`
- Builds `in_mask`: keeps only splats in front of near plane and within NDC bounds (+0.5 margin).

### Step 2 — `get_rgb_from_sh`
Computes view-dependent color. For each splat:
- Ray direction = `(splat_center - camera_center).normalized()`
- Evaluates SH polynomial up to degree 3 along that direction
- Adds 0.5 offset (SH convention), clamps to ≥ 0

### Step 3 — `compute_cov_3d`
Builds `L = R @ diag(scales)` where `R` comes from the quaternion.  
Then `Σ_3D = L @ Lᵀ` — a symmetric positive-definite 3×3 matrix.

### Step 4 — `compute_cov_2d`
Projects 3D covariance to image plane using the EWA approximation:
- Compute Jacobian J of the perspective projection at each splat's camera-space position:
  ```
  J = [[fx/tz,    0,  -fx*tx/tz²],
       [0,     fy/tz, -fy*ty/tz²],
       [0,        0,           0]]
  ```
- `Σ_2D = J @ W @ Σ_3D @ Wᵀ @ Jᵀ`  (W = rotation part of w2c)
- Adds a 0.3 low-pass filter on the diagonal to prevent aliasing
- Takes the top-left 2×2 block

### Step 5 — `render` (tile-based)
Divides the image into `tile_size × tile_size` (default 25 px) tiles. For each tile:
1. **Cull** — find splats whose bounding box overlaps this tile
2. **Sort** — order culled splats by depth (front to back)
3. **Displacement** — `d[h,w,n] = pixel_coord[h,w] - mean_2d[n]`
4. **Gaussian weight** — `w = exp(-0.5 * dᵀ Σ⁻¹ d)`
5. **Alpha blend** — `α̃ = w * opacity`; accumulate front-to-back:
   ```
   C_pixel += transmittance * α̃ * color
   transmittance *= (1 - α̃)
   ```

---

## Entry points

**Render one scene:**
```bash
export PYTHONPATH=.
python render.py --scene_type lego   # or chair, drums, materials
# outputs saved to outputs/lego/
```

**Render all scenes:**
```bash
./render_all.sh
```

**Evaluate:**
```bash
python evaluate.py
# writes metrics.csv with LPIPS / PSNR / SSIM per scene
```

**Resolution:** `USE_HALF = True` in `src/constants.py` halves the image resolution for speed. Set to `False` for full resolution.

---

## Helper functions (`renderer.py`)

| Function | Purpose |
|---|---|
| `homogenize(pts)` | Appends a 1 to make [N,3] → [N,4] |
| `build_rotation(q)` | Quaternion [N,4] → rotation matrix [N,3,3] |
| `build_scaling_rotation(s, r)` | Builds `L = R @ diag(s)` |
| `get_radius(cov2d)` | Bounding radius = 3σ from largest eigenvalue |
| `get_rect(mean, radii, W, H)` | Axis-aligned bounding box per splat |

## `sh.py`

Hardcoded SH polynomial evaluation (degrees 0–4). Called as `eval_sh(degree=3, sh, dirs)`. Returns RGB colors shaped `[N, 3]`.

---

## Data flow summary

```
.ply  ──load_ply()──►  Scene(mean_3d, shs, opacities, scales, rotations)
                              │
                              ▼
JSON  ──load_camera_params()──► Camera (one per test view)
                              │
                              ▼
                       GSRasterizer.render_scene()
                              │
                    ┌─────────┼──────────┐
                    ▼         ▼          ▼
               project    get_rgb    cov_3d → cov_2d
               _ndc()     _from_sh()
                    └─────────┼──────────┘
                              ▼
                          render()   ← tile-based alpha blend
                              │
                              ▼
                       H×W×3 tensor  → PNG + MP4
```


## This is NOT in your codebase!
class GaussianSplattingTrainer:
    def __init__(self, images, camera_poses):
        self.images = images  # Training images
        self.cameras = camera_poses
        self.scene = initialize_random_splats()  # Start with random points
        
    def train(self, num_iterations=30000):
        optimizer = Adam(self.scene.parameters(), lr=0.001)
        
        for iteration in range(num_iterations):
            # 1. Sample random camera
            camera_idx = np.random.randint(len(self.cameras))
            camera = self.cameras[camera_idx]
            gt_image = self.images[camera_idx]
            
            # 2. Render from this camera
            rendered = self.renderer.render_scene(self.scene, camera)
            
            # 3. Compute loss
            loss = mse_loss(rendered, gt_image)
            
            # 4. Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # 5. Density control (every 100 iterations)
            if iteration % 100 == 0:
                self.density_control()
                
            # 6. Save checkpoint
            if iteration % 1000 == 0:
                save_ply(self.scene, f"checkpoint_{iteration}.ply")
    
    def density_control(self):
        # Adaptive Gaussian density control
        # - Clone splats in high-variance regions
        # - Split large splats
        # - Prune low-opacity splats
        pass


## This is NOT in your codebase!
Images → SfM → 3D point cloud
  ┌───┐        ●  ● ●
  │IMG1│        ●   ●  ●
  └───┘       ●  ●
  ┌───┐      ●    ●  ●
  │IMG2│     ●  ●   ●
  └───┘    
  ┌───┐       ← SfM points [M, 3]
  │IMG3│
  └───┘