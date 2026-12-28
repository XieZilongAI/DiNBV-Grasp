VIEWS = (6., 4., 2.5, 1.5, 1.)


def tokens(model, images):
    import torch
    with torch.inference_mode():
        x = model.forward_features(images)[:, model.num_prefix_tokens:]
        if x.shape[1:] != (256, 768) or not torch.isfinite(x).all():
            raise ValueError("Expected finite 16x16 patch descriptors")
        return x.reshape(-1, 16, 16, 768).cpu().numpy()
