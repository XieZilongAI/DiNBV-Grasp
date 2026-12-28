import numpy as np
import torch
from torch import nn
from PIL import Image
from llama.llama import ModelArgs, BERTTransformer
from llama.llama_adapter import LLaMA_adapter


class LowRank(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class Vision(nn.Module):
    def __init__(self, checkpoint, clip_path):
        import clip
        super().__init__()
        if not clip_path.is_file():
            raise FileNotFoundError(clip_path)
        self.clip, self.prep = clip.load(str(clip_path), device="cpu")
        self.clip_proj = nn.Linear(768, 1024)
        self.clip_proj_norm = nn.LayerNorm(1024)
        self.visual_blocks = BERTTransformer(ModelArgs(dim=1024, n_layers=16, n_heads=8,
                                                       max_seq_len=577, vocab_size=1024))
        state = torch.load(checkpoint, map_location="cpu")["model"]
        self.load_state_dict({k: state[k] for k in self.state_dict()}, strict=True)
        del state
        self.requires_grad_(False)
        last = self.visual_blocks.layers[-1]
        last.attention.wv = LowRank(last.attention.wv)
        last.feed_forward.w2 = LowRank(last.feed_forward.w2)
        self.head = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 128), nn.GELU(),
                                  nn.Dropout(.2), nn.Linear(128, 1))
        self.cuda().eval()

    @torch.no_grad()
    def encode(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as im:
                if im.size != (336, 336):
                    raise ValueError("Unexpected RGB resolution")
                images.append(self.prep(im.convert("RGB")))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = LLaMA_adapter.clip_encode_image(self, torch.stack(images).cuda())
            z = self.clip_proj_norm(self.clip_proj(x.float()))
            for block in self.visual_blocks.layers[:-1]:
                z = block(z, 0, self.visual_blocks.freqs_cis[:577].to(z.device), None)
        return z.bfloat16(), x[:, 1:].bfloat16()

    def forward(self, z, x):
        b = self.visual_blocks
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = b.layers[-1](z.float(), 0, b.freqs_cis[:577].to(z.device), None)
            y = b.output(b.norm(z))[:, 1:]
            # Reuse the CLIP projection to retain fine local detail.
            local = self.clip_proj_norm(self.clip_proj(x.float()))
            return self.head(torch.cat((y, local), -1)).reshape(-1, 24, 24).float()

    def delta(self):
        return {k: p.detach().cpu() for k, p in self.named_parameters() if p.requires_grad}

    def restore(self, path, digest):
        cfg = torch.load(path, map_location="cpu")
        if cfg["split"] != digest or set(cfg["delta"]) != set(self.delta()):
            raise ValueError("Incorrect visual checkpoint")
        self.load_state_dict(cfg["delta"], strict=False)
        self.eval()


@torch.no_grad()
def predict(model, src, ds):
    z, x = model.encode([src/("camera_rgb_dist%.3fm.png" % d) for d in ds])
    maps = model(z, x).sigmoid().cpu().numpy()
    if not np.isfinite(maps).all():
        raise ValueError("Bad contact scores")
    return maps
