"""Native250 sliding-window inference with Hann probability blending."""

import numpy as np
import torch


def predict_image(model, rgb, batch_size=8):
    """Hann-blend native250 root probabilities without resizing the input RGB."""
    h, w = rgb.shape[:2]
    ph, pw = (max(h, 250), max(w, 250))
    im = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    xs = sorted(set(list(range(0, pw - 249, 188)) + [pw - 250]))
    ys = sorted(set(list(range(0, ph - 249, 188)) + [ph - 250]))
    coords = [(x, y) for y in ys for x in xs]
    win = np.maximum(np.hanning(250)[:, None] * np.hanning(250)[None, :], 0.02).astype("float32")
    sm = np.zeros((ph, pw), np.float32)
    wg = np.zeros_like(sm)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            cc = coords[i : i + batch_size]
            x = (
                torch.from_numpy(
                    np.stack([im[y : y + 250, x : x + 250] for x, y in cc])
                    .transpose(0, 3, 1, 2)
                    .copy()
                )
                .float()
                .to(memory_format=torch.channels_last)
                / 255
            )
            for (x, y), p in zip(cc, model(x).sigmoid()[:, 0].numpy()):
                sm[y : y + 250, x : x + 250] += p * win
                wg[y : y + 250, x : x + 250] += win
    assert (wg > 0).all()
    return (sm / wg)[:h, :w]
