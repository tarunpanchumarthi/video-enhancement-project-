import torch
import torch.nn as nn


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes_h=20, modes_w=20):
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
    def __init__(self, ch=48, modes=20):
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
    def __init__(self, channels=48, num_frames=3, num_blocks=3, modes=20):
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