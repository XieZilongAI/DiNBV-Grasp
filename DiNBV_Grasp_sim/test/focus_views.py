import numpy as np
from PIL import Image


PROMPTS = {
    "Cart": ("wheel", "caster wheel", "tire"),
    "Faucet": ("lever", "faucet handle", "knob"),
    "Table": ("drawer handle", "knob", "drawer pull"),
    "Kettle": ("kettle handle", "handle", "lever"),
    "Lighter": ("spark wheel", "wheel", "roller", "ignition button", "lighter lid"),
}


def crop_box(depth, upper):
    y, x = np.nonzero((depth >= 0) & (depth < 1))
    if len(x) < 64:
        return None
    x0, x1, y0, y1 = x.min(), x.max()+1, y.min(), y.max()+1
    if upper:
        if y0 < 3:
            return None
        y1 = y0 + int(np.ceil(.45*(y1-y0)))
    side = min(336, int(np.ceil(max(x1-x0, y1-y0)*1.24)))
    left = int(np.clip((x0+x1-side)//2, 0, 336-side))
    top = int(np.clip((y0+y1-side)//2, 0, 336-side))
    return left, top, left+side, top+side


def extract(processor, src, category, prefix):
    import torch
    records = []
    for d in (6., 4., 2.5, 1.5):
        if d not in prefix:
            continue
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        box = crop_box(dep, category == "Lighter")
        if box is None:
            continue
        x, y, u, v = box
        with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as pic:
            if pic.size != (336, 336) or dep.shape != (336, 336):
                raise ValueError("Unexpected camera shape")
            crop = pic.convert("RGB").crop(box)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(crop)
            for q, text in enumerate(PROMPTS[category]):
                result = processor.set_text_prompt(prompt=text, state=state)
                scores = result["scores"].flatten()
                for k in scores.argsort(descending=True)[:3]:
                    m = result["masks"][k].reshape(v-y, u-x).cpu().numpy() > 0
                    if m.sum() >= 8:
                        mask = np.zeros(dep.shape, np.uint8)
                        mask[y:v, x:u] = m
                        records.append((d, float(scores[k]), q, np.packbits(mask)))
    return records
