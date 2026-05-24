"""DDIM deterministic sampler (drop-in for a trained DDPM model)."""
import torch
import numpy as np
from tqdm import tqdm


class DDIM:
    """
    DDIM sampler using a trained epsilon-prediction model.
    eta=0 → deterministic; eta=1 → recovers DDPM.
    """

    def __init__(self, ddpm, eta: float = 0.0):
        self.ddpm = ddpm
        self.eta = eta

    def _make_schedule(self, num_steps: int):
        """Select evenly-spaced timesteps spanning [0, T-1] inclusive."""
        T = self.ddpm.T
        timesteps = np.round(np.linspace(0, T - 1, num_steps)).astype(int)
        return list(reversed(timesteps.tolist()))

    def sample(self, model, shape, num_steps: int = 50, show_progress: bool = True):
        model.eval()
        device = self.ddpm.device
        timesteps = self._make_schedule(num_steps)

        x = torch.randn(shape, device=device)
        it = tqdm(timesteps, desc=f"DDIM sampling (steps={num_steps})", leave=False) if show_progress else timesteps

        with torch.no_grad():
            for i, t_idx in enumerate(it):
                t = torch.full((shape[0],), t_idx, device=device, dtype=torch.long)
                acp_t = self.ddpm.alphas_cumprod[t_idx]
                acp_prev = self.ddpm.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.tensor(1.0)

                eps = model(x, t)

                # Predicted x0 — only clamp on the final step to avoid accumulated bias
                x0_pred = (x - (1 - acp_t).sqrt() * eps) / acp_t.sqrt()
                is_last = (i + 1 == len(timesteps))
                if is_last:
                    x0_pred = x0_pred.clamp(-1, 1)

                # Direction pointing to x_t
                sigma_t = self.eta * ((1 - acp_prev) / (1 - acp_t) * (1 - acp_t / acp_prev)).sqrt()
                dir_xt = (1 - acp_prev - sigma_t ** 2).clamp(min=0).sqrt() * eps

                noise = sigma_t * torch.randn_like(x) if self.eta > 0 else 0.0
                x = acp_prev.sqrt() * x0_pred + dir_xt + noise

        return x.clamp(-1, 1)
