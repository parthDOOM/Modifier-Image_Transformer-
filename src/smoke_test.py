import os
import numpy as np
from PIL import Image
from .tool import build_cost_matrix, solve_assignment, render_animation


def make_images(H=48, W=48):
    # Source: horizontal gradient + red circle
    yy, xx = np.mgrid[0:H, 0:W]
    src = np.zeros((H, W, 3), dtype=np.uint8)
    src[..., 0] = np.clip(255 * (xx / max(W - 1, 1)), 0, 255).astype(np.uint8)
    src[..., 1] = np.clip(255 * (yy / max(H - 1, 1)), 0, 255).astype(np.uint8)
    # Add a small blue square
    src[H//4:H//4+H//6, W//4:W//4+W//6, 2] = 255

    # Target: vertical gradient + green circle
    dst = np.zeros((H, W, 3), dtype=np.uint8)
    dst[..., 1] = np.clip(255 * (xx / max(W - 1, 1)), 0, 255).astype(np.uint8)
    dst[..., 2] = np.clip(255 * (yy / max(H - 1, 1)), 0, 255).astype(np.uint8)
    # Add a red diagonal band
    for i in range(min(H, W)):
        dst[i, i, 0] = 255
    return src, dst


def main():
    H, W = 48, 48
    src, dst = make_images(H, W)

    C = build_cost_matrix(src, dst, mode="color_spatial", alpha=0.2)
    perm = solve_assignment(C)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "demo.gif")

    render_animation(src, dst, perm, frames=40, fps=12, out_path=out_path)
    print(f"Smoke test complete. Output: {out_path}")


if __name__ == "__main__":
    main()
