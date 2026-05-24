"""FID computation using Inception-v3 features, adapted for CIFAR-10."""
import torch
import torch.nn as nn
import numpy as np
from scipy import linalg
from torchvision.models import inception_v3
from torchvision import transforms


class InceptionFeatureExtractor(nn.Module):
    def __init__(self, device: str = "cpu"):
        super().__init__()
        model = inception_v3(weights="DEFAULT", transform_input=False)
        model.fc = nn.Identity()
        model.aux_logits = False
        self.model = model.to(device).eval()
        self.device = device
        self.preprocess = transforms.Compose([
            transforms.Resize((299, 299), antialias=True),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def get_features(self, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """images: (N, 3, 32, 32) in [-1, 1]. Returns (N, 2048) features."""
        # Convert [-1,1] to [0,1]
        images = (images.clamp(-1, 1) + 1) / 2.0
        all_feats = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size].to(self.device)
            batch = self.preprocess(batch)
            feats = self.model(batch)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)


def compute_statistics(features: np.ndarray):
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def compute_fid(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def compute_fid_from_tensors(real: torch.Tensor, fake: torch.Tensor, device: str = "cpu") -> float:
    extractor = InceptionFeatureExtractor(device)
    real_feats = extractor.get_features(real)
    fake_feats = extractor.get_features(fake)
    mu_r, sig_r = compute_statistics(real_feats)
    mu_f, sig_f = compute_statistics(fake_feats)
    return compute_fid(mu_r, sig_r, mu_f, sig_f)
