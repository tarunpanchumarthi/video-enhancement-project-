import os
import shutil
import subprocess
from typing import Optional
from video_enhancer import enhance_video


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


def _resize_video_to_1080p(src_path: str, dst_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            src_path,
            "-vf",
            "scale=1920:1080:flags=lanczos",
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
    writer = cv2.VideoWriter(dst_path, fourcc, fps, (1920, 1080))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LANCZOS4))
    cap.release()
    writer.release()
    return dst_path


def enhance_video_1080p(
    input_video: str,
    output_video: str,
    checkpoint_path: str = "checkpoints/best_model.pth",
    sharpen_amount: float = 0.0,
    max_steps: int = 2,
    max_frames: Optional[int] = None,
) -> str:
    tmp_dir = os.path.join("outputs", "_tmp_1080p")
    os.makedirs(tmp_dir, exist_ok=True)
    current_path = input_video
    step = 0

    while step < max_steps:
        w, h = _get_video_resolution(current_path)
        if w >= 1920 and h >= 1080:
            break
        step += 1
        step_out = os.path.join(tmp_dir, f"step_{step}_{os.path.basename(output_video)}")
        target_max_w = min(w * 2, 1920)
        current_path = enhance_video(
            input_video=current_path,
            output_video=step_out,
            checkpoint_path=checkpoint_path,
            max_width=target_max_w,
            sharpen_amount=sharpen_amount,
            max_frames=max_frames if step == 1 else None,
        )

    w, h = _get_video_resolution(current_path)
    if (w, h) != (1920, 1080):
        return _resize_video_to_1080p(current_path, output_video)

    os.makedirs(os.path.dirname(os.path.abspath(output_video)), exist_ok=True)
    shutil.copy2(current_path, output_video)
    return output_video


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    out = enhance_video_1080p(
        input_video="test_lowq",
        output_video="outputs/test_lowq_e30_1080p_60f.mp4",
        checkpoint_path="checkpoints/best_model.pth",
        sharpen_amount=0.0,
        max_frames=60,
    )
    print("Saved 1080p test:", out)