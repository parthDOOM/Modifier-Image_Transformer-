# Image Pixel Assignment Morph

A Python tool that converts an input image into a closest match of a target image using optimal assignment of pixels. It animates pixels "travelling" from their positions in the source to their assigned positions in the target, producing a video or GIF.

## Key ideas
- Formulate a cost matrix between source pixels and target pixels (e.g., L2 in RGB + spatial regularization).
- Solve an assignment problem (Hungarian algorithm) to map each source pixel to a unique target pixel.
- Interpolate pixel positions over time to generate an animation of the transformation.

## Features
- Automatic resizing so source and target have the same total pixel count (with optional downsampling for speed).
- Multiple cost modes: color-only or color+spatial trade-off.
- Output as MP4 (default) or GIF.
- CLI usage for quick runs.

## Install

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```powershell
python -m src.tool --source path\to\source.jpg --target path\to\target.jpg --out out.mp4 --size 256 --frames 120 --fps 30 --cost color_spatial --alpha 0.2 --seed 0
```

Arguments:
- `--source`, `--target`: Input images
- `--out`: Output file (mp4 or gif based on extension)
- `--size`: Resize smaller side to this size and keep aspect; final match uses min(total pixels) of both
- `--frames`: Number of frames in animation
- `--fps`: Frames per second for video
- `--cost`: `color` or `color_spatial`
- `--alpha`: Spatial weight in cost (only for `color_spatial`)
- `--seed`: Random seed for reproducibility

### Live web preview (MJPEG)

Run the Flask app to see a live stream and start jobs from the browser:

```powershell
python -m src.webapp
```

Then open http://127.0.0.1:5000, fill the form with image paths, and click Start. For faster live previews, increase "Render stride" (e.g., 4) to draw every 4th pixel.

## Notes on performance
- Exact assignment is O(n^3) in number of pixels. For large images this is slow. Use `--size` to downsample (e.g., 128-256) or implement block-wise matching.
- For resolutions above ~300x300, consider `--size 128` or 256.
 - For live preview, use "Render stride" > 1 to draw fewer pixels quickly; the final video can still render all pixels.

## Dev notes
The core pipeline lives in `src/tool.py`. See the top of that file for design notes and extension ideas.

## Example

Here's what the tool does - it takes pixels from the source image and moves them to create the best possible match to the target image:

### Source Image (image1.png)
![Source Image](assets/image.png)

### Target Image (image.png)  
![Target Image](assets/image1.png)


