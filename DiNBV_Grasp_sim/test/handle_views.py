"""Segment tool heads, handles and door edges in the observed approach."""

import numpy as np
from PIL import Image
from focus_views import crop_box


QUERIES = {
    "Lamp": ("lamp head", "lamp shade", "light bulb", "desk lamp arm"),
    "Refrigerator": ("door handle", "vertical metal bar", "glass door", "door frame"),
    "Kettle": ("arched handle", "metal wire handle", "black handle", "switch", "power button"),
    "Stapler": ("top arm", "stapler handle", "lid"),
}


def segment_handles(processor, src, category, prefix):
    import torch
    records = []
    for d in (6., 4., 2.5):
        if d not in prefix:
            continue
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        box = crop_box(dep, False)
        if not box:
            continue
        x, y, u, v = box
        with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as im:
            if im.size != (336, 336) or dep.shape != (336, 336):
                raise ValueError("Unexpected image dimensions")
            crop = im.convert("RGB").crop(box)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(crop)
            for q, text in enumerate(QUERIES[category]):
                out = processor.set_text_prompt(prompt=text, state=state)
                scores = out["scores"].flatten()
                for k in scores.argsort(descending=True)[:3]:
                    region = out["masks"][k].reshape(v-y, u-x).cpu().numpy() > 0
                    if region.sum() >= 6:
                        mask = np.zeros_like(dep, dtype=np.uint8)
                        mask[y:v, x:u] = region
                        records.append((d, float(scores[k]), q, np.packbits(mask)))
    return records


def save_masks(path, records):
    with path.open("xb") as f:
        np.savez_compressed(f, distance=[t[0] for t in records], score=[t[1] for t in records],
                            query=[t[2] for t in records], masks=np.array([t[3] for t in records], np.uint8))
