"""
Image Pixel Assignment Morph Tool

Design
------
- Load source & target images.
- Resize both to a common working resolution with equal pixel counts.
- Build a cost matrix between source pixels and target pixels.
- Solve assignment via Hungarian algorithm (linear_sum_assignment).
- Generate intermediate frames by interpolating pixel positions.
- Render frames to MP4 or GIF.

Notes
-----
- Complexity: Hungarian is O(n^3), where n = num pixels. Use downsampling via --size.
- For color cost, use L2 in Lab color space (perceptual). For speed, RGB can also work.
- For color+spatial, blend color distance and spatial distance (scaled, controlled by alpha).
- To visualize motion, draw small circles at interpolated positions with their source color.
- For a cleaner final frame, also composite target colors at the final positions.

"""
from __future__ import annotations
import argparse
import os
import math
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import cv2

# -------------------------
# Helpers
# -------------------------

def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def resize_to_working(img: np.ndarray, target_pixels: int | None, size: int | None) -> np.ndarray:
    """Resize image for processing.

    If size is provided: scale the smaller side to `size`, keeping aspect.
    If target_pixels is provided (int): downsample by area to approximately that many pixels.
    If both None: return original.
    """
    h, w = img.shape[:2]
    if size is not None:
        # scale smaller side to size
        if h < w:
            new_h = size
            new_w = int(round(w * (size / h)))
        else:
            new_w = size
            new_h = int(round(h * (size / w)))
        img = np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS))
        return img

    if target_pixels is not None and h * w > target_pixels:
        scale = math.sqrt(target_pixels / (h * w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS))
    return img


def to_lab(img: np.ndarray) -> np.ndarray:
    """Convert RGB [0,255] to Lab (float32)."""
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def build_cost_matrix(src: np.ndarray, dst: np.ndarray, mode: str = "color_spatial", alpha: float = 0.2) -> np.ndarray:
    """Build cost matrix between source and destination pixels.

    src, dst: (H,W,3) RGB uint8 arrays with identical shape.
    mode: 'color' or 'color_spatial'
    alpha: spatial weight for color_spatial.
    """
    assert src.shape == dst.shape
    H, W, _ = src.shape
    n = H * W

    # Flatten
    src_rgb = src.reshape(-1, 3).astype(np.float32)
    dst_rgb = dst.reshape(-1, 3).astype(np.float32)

    if mode == "color" or alpha <= 0.0:
        # Perceptual LAB distance
        src_lab = to_lab(src.reshape(H, W, 3)).reshape(-1, 3)
        dst_lab = to_lab(dst.reshape(H, W, 3)).reshape(-1, 3)
        # Compute pairwise squared distances efficiently in chunks
        C = pairwise_sqdist_chunked(src_lab, dst_lab)
        return C

    # color_spatial
    src_lab = to_lab(src.reshape(H, W, 3)).reshape(-1, 3)
    dst_lab = to_lab(dst.reshape(H, W, 3)).reshape(-1, 3)

    # Coordinates normalized to [0,1]
    yy, xx = np.mgrid[0:H, 0:W]
    src_xy = np.stack([xx.flatten() / max(W - 1, 1), yy.flatten() / max(H - 1, 1)], axis=1).astype(np.float32)
    dst_xy = np.stack([xx.flatten() / max(W - 1, 1), yy.flatten() / max(H - 1, 1)], axis=1).astype(np.float32)

    color_C = pairwise_sqdist_chunked(src_lab, dst_lab)
    spatial_C = pairwise_sqdist_chunked(src_xy, dst_xy)

    # Normalize each cost matrix to similar scale
    def normalize(M: np.ndarray) -> np.ndarray:
        m = np.percentile(M, 95)
        if m <= 1e-8:
            return M
        return M / m

    color_C = normalize(color_C)
    spatial_C = normalize(spatial_C)
    C = (1 - alpha) * color_C + alpha * spatial_C
    return C


def pairwise_sqdist_chunked(A: np.ndarray, B: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Compute pairwise squared distances between rows of A and B in chunks to limit memory.
    Returns (A.shape[0], B.shape[0]) matrix.
    """
    n, d = A.shape
    m, d2 = B.shape
    assert d == d2
    out = np.empty((n, m), dtype=np.float32)
    for i in range(0, n, chunk):
        Ai = A[i : i + chunk]
        # (k, d) vs (m, d)
        # ||Ai||^2 + ||B||^2 - 2 Ai B^T
        Ai_norm = np.sum(Ai * Ai, axis=1, keepdims=True)  # (k,1)
        B_norm = np.sum(B * B, axis=1, keepdims=True).T   # (1,m)
        out[i : i + len(Ai)] = Ai_norm + B_norm - 2.0 * (Ai @ B.T)
    np.maximum(out, 0.0, out=out)
    return out


def solve_assignment(cost: np.ndarray) -> np.ndarray:
    """Solve linear assignment, returning an array perm where perm[i] = j assigned to i."""
    row_ind, col_ind = linear_sum_assignment(cost)
    # Expect row_ind = [0..n-1] in order, but be safe
    perm = np.empty_like(col_ind)
    perm[row_ind] = col_ind
    return perm


def compute_preview_perm(src: np.ndarray, dst: np.ndarray, *, downsample: int = 4, mode: str = "color_spatial", alpha: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a fast, approximate pixel mapping using a coarse (downsampled) assignment.

    Steps:
    - Crop src/dst to multiples of `downsample`.
    - Downsample by taking every k-th pixel (grid sampling) to build coarse images.
    - Solve Hungarian on coarse grid (much smaller cost matrix).
    - Expand to full resolution by mapping each fine pixel to the assigned coarse target cell + its intra-cell offset.

    Note: Expanded mapping is not one-to-one at fine level (collisions can occur),
    but it's good for preview animations. The final frame is still the true target image.
    """
    H, W, _ = src.shape
    k = max(1, int(downsample))
    Hc = (H // k) * k
    Wc = (W // k) * k
    if Hc != H or Wc != W:
        src = src[:Hc, :Wc]
        dst = dst[:Hc, :Wc]
        H, W = Hc, Wc

    # Coarse samples
    src_c = src[::k, ::k]
    dst_c = dst[::k, ::k]
    Hk, Wk = src_c.shape[:2]

    # Coarse assignment
    Cc = build_cost_matrix(src_c, dst_c, mode=mode, alpha=alpha)
    perm_c = solve_assignment(Cc)  # length Hk*Wk, mapping coarse idx -> coarse idx

    # Expand to fine mapping
    n = H * W
    perm = np.empty(n, dtype=np.int64)

    # Source coarse coords
    yy_c, xx_c = np.mgrid[0:Hk, 0:Wk]
    srcc_xy = np.stack([xx_c.flatten(), yy_c.flatten()], axis=1)

    for cidx, (cx, cy) in enumerate(srcc_xy):
        t_cidx = perm_c[cidx]
        t_cy, t_cx = divmod(t_cidx, Wk)
        # Base fine coords for these cells
        src_base_x, src_base_y = cx * k, cy * k
        tgt_base_x, tgt_base_y = t_cx * k, t_cy * k
        # Map each pixel in the kxk block with same intra-cell offset
        for oy in range(k):
            for ox in range(k):
                fx = src_base_x + ox
                fy = src_base_y + oy
                if fx >= W or fy >= H:
                    continue
                # Target fine location with same offset (clamped)
                tx = min(W - 1, tgt_base_x + ox)
                ty = min(H - 1, tgt_base_y + oy)
                src_i = fy * W + fx
                tgt_i = ty * W + tx
                perm[src_i] = tgt_i

    return src, dst, perm

def generate_frames(
    src: np.ndarray,
    dst: np.ndarray,
    perm: np.ndarray,
    frames: int,
    radius: int | None = None,
    render_stride: int = 1,
    final_mode: str = "target",
):
    """Yield RGB frames (H,W,3) uint8 showing pixels travelling to assigned targets.

    - radius: circle radius (auto if None)
    - render_stride: draw every k-th pixel to speed up rendering (visual preview). 1 = all pixels.
    """
    H, W, _ = src.shape
    n = H * W

    # Precompute coords
    yy, xx = np.mgrid[0:H, 0:W]
    src_xy = np.stack([xx.flatten(), yy.flatten()], axis=1).astype(np.float32)

    tgt_indices = perm
    tgt_y = tgt_indices // W
    tgt_x = tgt_indices % W
    dst_xy = np.stack([tgt_x, tgt_y], axis=1).astype(np.float32)

    colors = src.reshape(-1, 3)

    if radius is None:
        radius = 1 if max(H, W) <= 256 else 2

    # Determine indices to draw (stride)
    if render_stride <= 1:
        draw_idx = np.arange(n)
    else:
        draw_idx = np.arange(0, n, render_stride)

    for t in range(frames):
        alpha = t / (frames - 1) if frames > 1 else 1.0
        pos = (1 - alpha) * src_xy + alpha * dst_xy
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        for i in draw_idx:
            x, y = pos[i]
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H:
                cv2.circle(frame, (xi, yi), radius, tuple(int(c) for c in colors[i].tolist()), thickness=-1)

        if t == frames - 1 and final_mode == "target":
            # Ensure crisp final frame as the exact target image
            frame = dst.copy()

        yield frame


def render_animation(src: np.ndarray, dst: np.ndarray, perm: np.ndarray, frames: int, fps: int, out_path: str, *, radius: int | None = None, render_stride: int = 1, final_mode: str = "target") -> None:
    """Render an animation where each source pixel travels to its assigned target position.

    We draw small circles (radius ~1) at interpolated positions using the source pixel color.
    At the final frame, we composite the exact target image for a crisp end state.
    """
    H, W, _ = src.shape

    # Output writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v") if out_path.lower().endswith(".mp4") else None
    writer = None
    if out_path.lower().endswith(".mp4"):
        writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
    else:
        # We'll collect frames and save as GIF using Pillow
        gif_frames = []

    for frame in generate_frames(src, dst, perm, frames, radius=radius, render_stride=render_stride, final_mode=final_mode):
        if writer is not None:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        else:
            gif_frames.append(Image.fromarray(frame))

    if writer is not None:
        writer.release()
    else:
        # Save GIF
        duration = int(1000 / fps)  # ms per frame
        gif_frames[0].save(out_path, save_all=True, append_images=gif_frames[1:], duration=duration, loop=0)


# -------------------------
# CLI
# -------------------------

def main():
    p = argparse.ArgumentParser(description="Image Pixel Assignment Morph Tool")
    p.add_argument("--source", required=True, help="Path to source image")
    p.add_argument("--target", required=True, help="Path to target image")
    p.add_argument("--out", required=True, help="Output file path (.mp4 or .gif)")
    p.add_argument("--size", type=int, default=256, help="Working resolution: smaller side length")
    p.add_argument("--frames", type=int, default=120, help="Number of frames in the animation")
    p.add_argument("--fps", type=int, default=30, help="Frames per second")
    p.add_argument("--cost", choices=["color", "color_spatial"], default="color_spatial")
    p.add_argument("--alpha", type=float, default=0.2, help="Spatial weight for color_spatial [0,1]")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--final", choices=["target", "source_positions"], default="target", help="Final frame content: target image or source-colored pixels at target positions")
    args = p.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    # Load
    src = load_image(args.source)
    dst = load_image(args.target)

    # Resize both to a comparable working resolution
    src_r = resize_to_working(src, target_pixels=None, size=args.size)
    dst_r = resize_to_working(dst, target_pixels=None, size=args.size)

    # To have identical pixel counts, resize one to the other's area while preserving aspect by center-cropping/padding to min area
    # Simpler approach: force both to identical HxW by scaling to same short side then center-cropping longer side.
    def center_crop_to_match(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ha, Wa = a.shape[:2]
        Hb, Wb = b.shape[:2]
        # Match to min(H), min(W)
        Ht, Wt = min(Ha, Hb), min(Wa, Wb)
        def cc(img, Ht, Wt):
            h, w = img.shape[:2]
            y0 = max(0, (h - Ht) // 2)
            x0 = max(0, (w - Wt) // 2)
            return img[y0:y0+Ht, x0:x0+Wt]
        return cc(a, Ht, Wt), cc(b, Ht, Wt)

    src_w, dst_w = center_crop_to_match(src_r, dst_r)

    # Build cost and solve assignment
    C = build_cost_matrix(src_w, dst_w, mode=args.cost, alpha=args.alpha)
    perm = solve_assignment(C)

    # Render animation
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    final_mode = "target" if args.final == "target" else "source_positions"
    render_animation(src_w, dst_w, perm, frames=args.frames, fps=args.fps, out_path=args.out, final_mode=final_mode)

    print(f"Saved animation to {args.out}")


if __name__ == "__main__":
    main()
