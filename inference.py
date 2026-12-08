import os
import glob
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes_h=24, modes_w=24):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 1.0 / (in_ch * out_ch)
        self.weight_pos = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes_h, modes_w, dtype=torch.cfloat)
        )
        self.weight_neg = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes_h, modes_w, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(inp, weights):
        return torch.einsum("bihw,iohw->bohw", inp, weights)

    def forward(self, x):
        orig_dtype = x.dtype
        x32 = x.float()
        B, C, H, W = x32.shape
        x_ft = torch.fft.rfft2(x32, norm="ortho")
        mh = min(self.modes_h, H // 2)
        mw = min(self.modes_w, x_ft.shape[-1])

        out_ft = torch.zeros(
            B, self.out_ch, H, x_ft.shape[-1], dtype=torch.cfloat, device=x32.device
        )
        out_ft[:, :, :mh, :mw] = self._compl_mul2d(
            x_ft[:, :, :mh, :mw], self.weight_pos[:, :, :mh, :mw].to(x32.device)
        )
        out_ft[:, :, -mh:, :mw] = self._compl_mul2d(
            x_ft[:, :, -mh:, :mw], self.weight_neg[:, :, :mh, :mw].to(x32.device)
        )
        out = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")
        return out.to(orig_dtype)


class SpaceTimeOperatorBlock(nn.Module):
    def __init__(self, ch=48, modes=24):
        super().__init__()
        self.spec = SpectralConv2d(ch, ch, modes_h=modes, modes_w=modes)
        self.local_bypass = nn.Conv2d(ch, ch, kernel_size=1)
        self.local_refine = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x_op = self.act(self.spec(x) + self.local_bypass(x))
        return x + 0.3 * (x_op + self.local_refine(x_op))


class SpaceTimeNeuralOperatorNet(nn.Module):
    """
    Space-Time Neural Operator for 2x video frame enhancement.
    Input : [B, T, 3, H, W]
    Output: [B, 3, 2H, 2W]
    """

    def __init__(self, channels=48, num_frames=3, num_blocks=4, modes=24):
        super().__init__()
        self.num_frames = num_frames
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.temporal_mixer = nn.Sequential(
            nn.Conv2d(channels * num_frames, channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.operator_blocks = nn.Sequential(
            *[SpaceTimeOperatorBlock(ch=channels, modes=modes) for _ in range(num_blocks)]
        )
        self.upsampler = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, frames):
        B, T, C, H, W = frames.shape
        feats = [self.frame_encoder(frames[:, t]) for t in range(T)]
        fused = self.temporal_mixer(torch.cat(feats, dim=1))
        refined = self.operator_blocks(fused) + fused
        return self.upsampler(refined)


class VideoEnhancerService:
    def __init__(self, checkpoint_path=os.path.join("checkpoints", "best_model.pth"), device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SpaceTimeNeuralOperatorNet(
            channels=48, num_frames=3, num_blocks=4, modes=24
        ).to(self.device)
        self.ckpt_meta = {}

        if checkpoint_path and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            self.model.load_state_dict(state_dict, strict=True)
            if isinstance(ckpt, dict):
                self.ckpt_meta = {
                    "epoch": ckpt.get("epoch"),
                    "best_psnr": ckpt.get("best_psnr"),
                }
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.model.eval()
        self.to_tensor = transforms.ToTensor()
        self.to_pil = transforms.ToPILImage()

    @torch.no_grad()
    def enhance_pil_frames(self, pil_frames):
        if len(pil_frames) != 3:
            raise ValueError(f"Expected exactly 3 PIL frames, got {len(pil_frames)}")
        inp = torch.stack([self.to_tensor(im.convert("RGB")) for im in pil_frames], dim=0).unsqueeze(0)
        inp = inp.to(self.device)
        out = self.model(inp).squeeze(0).cpu().clamp(0.0, 1.0)
        return self.to_pil(out)


def find_sample_triplet(root_dir="."):
    for r, _, files in os.walk(root_dir):
        if {"im3.png", "im4.png", "im5.png"}.issubset(set(files)):
            return [os.path.join(r, f"im{i}.png") for i in (3, 4, 5)]
    pngs = sorted(glob.glob(os.path.join(root_dir, "**", "*.png"), recursive=True))
    if len(pngs) >= 3:
        return pngs[:3]
    return None


def main():
    service = VideoEnhancerService(checkpoint_path=os.path.join("checkpoints", "best_model.pth"))
    print(f"Loaded checkpoint on {service.device} | meta={service.ckpt_meta}")

    triplet_paths = find_sample_triplet(".")
    if not triplet_paths:
        print("No 3-frame sample found; pass 3 PIL frames to VideoEnhancerService.enhance_pil_frames().")
        return

    frames = [Image.open(p).convert("RGB") for p in triplet_paths]
    w, h = frames[0].size
    cw, ch = min(w, 128) - (min(w, 128) % 8), min(h, 128) - (min(h, 128) % 8)
    cropped = [im.crop((0, 0, cw, ch)) for im in frames]

    out_img = service.enhance_pil_frames(cropped)
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "inference_2x_im4.png")
    out_img.save(out_path)
    print(f"Saved 2x output -> {out_path} (size={out_img.size})")


if __name__ == "__main__":
    main()