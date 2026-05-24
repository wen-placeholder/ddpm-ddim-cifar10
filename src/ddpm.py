"""DDPM forward process, loss, and ancestral sampler."""
import torch
import torch.nn.functional as F
from tqdm import tqdm


class DDPM:
    def __init__(self, T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device: str = "cpu"):
        self.T = T
        self.device = device

        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # ᾱ_{t-1}，在最前面填 1.0（即 ᾱ_0 = 1）
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register("betas", betas)
        self.register("alphas", alphas)
        self.register("alphas_cumprod", alphas_cumprod)
        # 
        self.register("alphas_cumprod_prev", alphas_cumprod_prev)
        # sqrt_alphas_cumprod   # √ᾱ_t  → x_t 中 x₀ 的权重
        self.register("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        # sqrt_one_minus_alphas_cumprod # √(1-ᾱ_t) → x_t 中噪声的权重
        self.register("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())
        # sqrt_recip_alphas  # 1/√α_t  → p_sample 去噪时用
        self.register("sqrt_recip_alphas", (1.0 / alphas).sqrt())
        # 反向均值公式μ_θ = (1/√α_t) · (x_t - β_t/√(1-ᾱ_t) · ε_θ)

        
        # Posterior variance for q(x_{t-1} | x_t, x_0)
        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register("posterior_variance", posterior_var)
        self.register("posterior_log_variance_clipped", posterior_var.clamp(min=1e-20).log())
        self.register("posterior_mean_coef1",
                      betas * alphas_cumprod_prev.sqrt() / (1.0 - alphas_cumprod))
        self.register("posterior_mean_coef2",
                      (1.0 - alphas_cumprod_prev) * alphas.sqrt() / (1.0 - alphas_cumprod))

    def register(self, name: str, tensor: torch.Tensor):
        setattr(self, name, tensor)

    def _gather(self, a: torch.Tensor, t: torch.Tensor, shape):
        vals = a[t]
        while vals.ndim < len(shape):
            vals = vals.unsqueeze(-1)
        return vals.expand(shape)

    # --- Forward process ---
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_acp = self._gather(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus = self._gather(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_acp * x0 + sqrt_one_minus * noise, noise

    # --- Training loss ---
    def p_losses(self, model, x0: torch.Tensor):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=self.device)
        xt, noise = self.q_sample(x0, t)
        noise_pred = model(xt, t)
        return F.mse_loss(noise_pred, noise)

    # --- Reverse step (DDPM ancestral sampler) ---
    def p_sample(self, model, xt: torch.Tensor, t_idx: int):
        t = torch.full((xt.shape[0],), t_idx, device=self.device, dtype=torch.long)
        with torch.no_grad():
            noise_pred = model(xt, t)

        coef1 = self._gather(self.sqrt_recip_alphas, t, xt.shape)
        coef2 = self._gather(self.betas / self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        mean = coef1 * (xt - coef2 * noise_pred)

        if t_idx == 0:
            return mean
        log_var = self._gather(self.posterior_log_variance_clipped, t, xt.shape)
        z = torch.randn_like(xt)
        return mean + (0.5 * log_var).exp() * z

    def sample(self, model, shape, show_progress: bool = True):
        model.eval()
        x = torch.randn(shape, device=self.device)
        it = reversed(range(self.T))
        if show_progress:
            it = tqdm(it, total=self.T, desc="DDPM sampling", leave=False)
        for t_idx in it:
            x = self.p_sample(model, x, t_idx)
        return x
