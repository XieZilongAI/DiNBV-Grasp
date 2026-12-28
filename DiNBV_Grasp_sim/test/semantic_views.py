import numpy as np


PROMPTS = {
    "Cart": ("wheel", "caster wheel"),
    "Dispenser": ("pump head", "push button"),
    "Door": ("door handle", "door panel"),
    "Eyeglasses": ("temple arm", "glasses arm"),
    "Faucet": ("faucet handle", "lever"),
    "Globe": ("globe", "sphere"),
    "Kettle": ("kettle lid", "lid"),
    "KitchenPot": ("pot lid", "lid handle"),
    "Lamp": ("lamp shade", "lamp head"),
    "Laptop": ("laptop lid", "laptop screen"),
    "Lighter": ("lighter lid", "top cap", "ignition wheel"),
    "Microwave": ("door handle", "microwave door"),
    "Phone": ("phone screen", "flip phone lid"),
    "Printer": ("paper tray", "printer lid"),
    "Refrigerator": ("door handle", "refrigerator door"),
    "Safe": ("safe door", "door handle"),
    "Scissors": ("scissors handle", "finger loop"),
    "Stapler": ("top of stapler", "stapler handle"),
    "Switch": ("switch button", "rocker switch"),
    "Table": ("drawer handle", "drawer"),
}


VIEWS = (6., 4., 2.5, 1.5, 1., .660, .320)


def segment(processor, image, category):
    import torch
    records = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
        for query, text in enumerate(PROMPTS[category]):
            result = processor.set_text_prompt(prompt=text, state=state)
            scores = result["scores"].flatten()
            ids = torch.argsort(scores, descending=True)[:4]
            masks = result["masks"][ids].reshape(-1, 336, 336).cpu().numpy()
            for score, mask in zip(scores[ids].float().cpu().tolist(), masks):
                if mask.sum() >= 8:
                    records.append((score, query, np.packbits(mask > 0)))
    return records
