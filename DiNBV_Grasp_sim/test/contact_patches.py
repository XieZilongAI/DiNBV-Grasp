import torch


def patch_features(model, images, rc):
    """Coordinates use pixel centers normalized to input size, in row/column order."""
    with torch.inference_mode():
        out = model.forward_features(images)
        h, w = model.patch_embed.grid_size
        patch = out[:, model.num_prefix_tokens:].transpose(1, 2).reshape(len(rc), -1, h, w)
        coords = (2 * rc.flip(1) - 1).reshape(-1, 1, 1, 2)
        local = torch.nn.functional.grid_sample(
            patch, coords, mode="bilinear", padding_mode="border", align_corners=False
        )[:, :, 0, 0]
        return local, model.forward_head(out)
