import os
import shutil
import subprocess
from typing import Optional
import numpy as np
import torch
from PIL import Image, ImageFilter
from inference import VideoEnhancerService
from video_enhancer import _extract_frames, _encode_video, _resolve_input_video


def _get_video_resolution(video_path: str) -> tuple[int, int]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            video_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        w, h = map(int, res.stdout.strip().split("x"))
        return w, h

    import cv2

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def _resize_video_exact(src_path: str, dst_path: str, target_w: int, target_h: int) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            src_path,
            "-vf",
            f"scale={target_w}:{target_h}:flags=lanczos",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            dst_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return dst_path

    import cv2

    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst_path, fourcc, fps, (target_w, target_h))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4))
    cap.release()
    writer.release()
    return dst_path


def _tile_coords(length: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    if length <= tile_size:
        return [(0, length)]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    last_start = max(0, length - tile_size)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return [(s, min(length, s + tile_size)) for s in starts]


def _blend_weight_2d(h: int, w: int, overlap: int) -> np.ndarray:
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ov_y = min(overlap, h // 2)
    ov_x = min(overlap, w // 2)
    if ov_y > 0:
        ramp_y = 0.5 - 0.5 * np.cos(np.pi * np.arange(ov_y, dtype=np.float32) / ov_y)
        wy[:ov_y] = ramp_y
        wy[-ov_y:] = ramp_y[::-1]
    if ov_x > 0:
        ramp_x = 0.5 - 0.5 * np.cos(np.pi * np.arange(ov_x, dtype=np.float32) / ov_x)
        wx[:ov_x] = ramp_x
        wx[-ov_x:] = ramp_x[::-1]
    return np.outer(wy, wx)[..., None]


def _enhance_triplet_tiled(
    service: VideoEnhancerService,
    triplet: list[Image.Image],
    tile_size: int = 512,
    overlap: int = 32,
) -> Image.Image:
    w, h = triplet[1].size
    if w <= tile_size and h <= tile_size:
        out = service.enhance_pil_frames(triplet)
        return out[0] if isinstance(out, list) else out

    x_tiles = _tile_coords(w, tile_size, overlap)
    y_tiles = _tile_coords(h, tile_size, overlap)

    out_h, out_w = h * 2, w * 2
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight_sum = np.zeros((out_h, out_w, 1), dtype=np.float32)

    t_arrays = [np.asarray(im, dtype=np.uint8) for im in triplet]

    for y0, y1 in y_tiles:
        for x0, x1 in x_tiles:
            sub_triplet = [
                Image.fromarray(arr[y0:y1, x0:x1], mode="RGB") for arr in t_arrays
            ]
            pred_tile = service.enhance_pil_frames(sub_triplet)
            if isinstance(pred_tile, list):
                pred_tile = pred_tile[0]
            pred_np = np.asarray(pred_tile, dtype=np.float32)
            oy0, oy1 = y0 * 2, y1 * 2
            ox0, ox1 = x0 * 2, x1 * 2
            # Resize tile output cleanly if rounding shifted 2x tile edge by 1px
            expected_h, expected_w = oy1 - oy0, ox1 - ox0
            if pred_np.shape[0] != expected_h or pred_np.shape[1] != expected_w:
                pred_np = np.asarray(
                    pred_tile.resize((expected_w, expected_h), Image.Resampling.LANCZOS),
                    dtype=np.float32,
                )
            bw = _blend_weight_2d(expected_h, expected_w, overlap * 2)
            acc[oy0:oy1, ox0:ox1] += pred_np * bw
            weight_sum[oy0:oy1, ox0:ox1] += bw

    merged = np.clip(acc / np.maximum(weight_sum, 1e-6), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(merged, mode="RGB")


def _apply_unsharp(img: Image.Image, sharpen_amount: float) -> Image.Image:
    if sharpen_amount <= 0.0:
        return img
    percent = int(max(10, min(150, round(sharpen_amount * 300))))
    return img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=percent, threshold=3))


def enhance_stage_2x_tiled(
    input_video: str,
    output_video: str,
    service: VideoEnhancerService,
    tile_size: int = 512,
    overlap: int = 32,
    sharpen_amount: float = 0.0,
    max_frames: Optional[int] = None,
) -> str:
    src_path = _resolve_input_video(input_video)
    frames_dir = os.path.join("outputs", "_tmp_stage_frames")
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir, ignore_errors=True)

    frame_paths, fps = _extract_frames(src_path, frames_dir, max_frames=max_frames)
    if not frame_paths:
        raise RuntimeError(f"No frames extracted from {src_path}")

    pil_frames = [Image.open(p).convert("RGB") for p in frame_paths]
    n = len(pil_frames)
    out_frames = []
    for i in range(n):
        triplet = [
            pil_frames[max(0, i - 1)],
            pil_frames[i],
            pil_frames[min(n - 1, i + 1)],
        ]
        frame_out = _enhance_triplet_tiled(service, triplet, tile_size=tile_size, overlap=overlap)
        if sharpen_amount > 0.0:
            frame_out = _apply_unsharp(frame_out, sharpen_amount)
        out_frames.append(frame_out)

    result = _encode_video(out_frames, output_video, fps)
    shutil.rmtree(frames_dir, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def enhance_video_multistep(
    input_video: str,
    output_video: str,
    target_tier: str = "1080p",  # "1080p", "2k", or "4k"
    checkpoint_path: str = "checkpoints/best_model.pth",
    sharpen_amount: float = 0.0,
    tile_size: int = 512,
    overlap: int = 32,
    max_frames: Optional[int] = None,
) -> str:
    tiers = {
        "1080p": (1920, 1080),
        "2k": (2560, 1440),
        "4k": (3840, 2160),
    }
    key = target_tier.lower().strip()
    if key not in tiers:
        raise ValueError(f"Unsupported target_tier '{target_tier}'. Choose from {list(tiers.keys())}.")
    target_w, target_h = tiers[key]

    tmp_root = os.path.join("outputs", "_tmp_multistep")
    os.makedirs(tmp_root, exist_ok=True)
    service = VideoEnhancerService(checkpoint_path=checkpoint_path)

    current_path = _resolve_input_video(input_video)
    step = 0
    max_passes = 3

    while step < max_passes:
        w, h = _get_video_resolution(current_path)
        if w >= target_w and h >= target_h:
            break
        step += 1
        step_out = os.path.join(tmp_root, f"{key}_step_{step}.mp4")
        current_path = enhance_stage_2x_tiled(
            input_video=current_path,
            output_video=step_out,
            service=service,
            tile_size=tile_size,
            overlap=overlap,
            sharpen_amount=sharpen_amount,
            max_frames=max_frames if step == 1 else None,
        )

    w, h = _get_video_resolution(current_path)
    if (w, h) != (target_w, target_h):
        return _resize_video_exact(current_path, output_video, target_w, target_h)

    os.makedirs(os.path.dirname(os.path.abspath(output_video)), exist_ok=True)
    shutil.copy2(current_path, output_video)
    return output_video


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    # Step 1: 1080p check (60 frames)
    out_1080p = enhance_video_multistep(
        input_video="test_lowq",
        output_video="outputs/test_lowq_tiled_1080p_60f.mp4",
        target_tier="1080p",
        checkpoint_path="checkpoints/best_model.pth",
        sharpen_amount=0.0,
        max_frames=60,
    )
    print("Saved 1080p:", out_1080p)

    # Step 2: 2K (2560x1440) check on the 1080p output (60 frames)
    out_2k = enhance_video_multistep(
        input_video=out_1080p,
        output_video="outputs/test_lowq_tiled_2k_60f.mp4",
        target_tier="2k",
        checkpoint_path="checkpoints/best_model.pth",
        sharpen_amount=0.0,
        max_frames=60,
    )
    print("Saved 2K:", out_2k)