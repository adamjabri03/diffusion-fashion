"""Processus de diffusion et échantillonneurs.

Notations (Ho et al. 2020) :
    beta_t       : variance du bruit ajouté au pas t
    alpha_t      = 1 - beta_t
    abar_t       = produit des alpha_s pour s <= t
    x_t          = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps        (processus direct)

Le réseau apprend à prédire eps à partir de (x_t, t, y).

Échantillonneurs implémentés (« manières de retirer le bruit ») :
    - "ddpm"       : chaîne ancestrale de Ho et al. (stochastique, T pas, lent)
    - "ddim"       : Song et al. 2021, eta=0 déterministe, eta=1 ≈ DDPM, peu de pas possibles
    - "dpmsolver"  : DPM-Solver++(2M), Lu et al. 2022, solveur d'ordre 2 multipas
Tous supportent le classifier-free guidance (Ho & Salimans 2022).
"""
import math

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Calendriers de bruit
# ----------------------------------------------------------------------------
def make_betas(schedule: str, T: int) -> torch.Tensor:
    if schedule == "linear":
        scale = 1000 / T
        return torch.linspace(scale * 1e-4, scale * 0.02, T, dtype=torch.float64)
    if schedule == "cosine":
        # Nichol & Dhariwal 2021
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        betas = 1 - abar[1:] / abar[:-1]
        return betas.clamp(max=0.999)
    raise ValueError(f"Calendrier inconnu : {schedule}")


class GaussianDiffusion:
    def __init__(self, T: int = 1000, schedule: str = "linear", device="cpu"):
        self.T = T
        self.schedule = schedule
        self.device = device
        betas = make_betas(schedule, T)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])

        f = lambda v: v.float().to(device)
        self.betas = f(betas)
        self.alphas = f(alphas)
        self.abar = f(abar)
        self.abar_prev = f(abar_prev)
        self.sqrt_abar = f(abar.sqrt())
        self.sqrt_1m_abar = f((1 - abar).sqrt())
        # Postérieure q(x_{t-1} | x_t, x_0)
        self.post_var = f(betas * (1 - abar_prev) / (1 - abar))
        self.post_c0 = f(betas * abar_prev.sqrt() / (1 - abar))
        self.post_ct = f((1 - abar_prev) * alphas.sqrt() / (1 - abar))

    @staticmethod
    def _bc(v, t):  # extrait v[t] et le met en forme (B,1,1,1)
        return v[t][:, None, None, None]

    # ------------------------------------------------------------------ direct
    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return self._bc(self.sqrt_abar, t) * x0 + self._bc(self.sqrt_1m_abar, t) * noise

    # ---------------------------------------------------------- entraînement
    def loss(self, model, x0, y=None, p_uncond: float = 0.1):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        if y is not None and p_uncond > 0:
            drop = torch.rand(b, device=x0.device) < p_uncond
            y = torch.where(drop, torch.full_like(y, model.num_classes), y)
        pred = model(xt, t, y)
        return F.mse_loss(pred, noise)

    # ----------------------------------------------------------- prédiction
    def predict_eps(self, model, x, t_int: int, y=None, guidance: float = 1.0):
        """Prédit le bruit. guidance=1 : conditionnel pur ; 0 : non conditionnel ;
        >1 : renforce la classe (classifier-free guidance)."""
        b = x.shape[0]
        t = torch.full((b,), t_int, device=x.device, dtype=torch.long)
        if y is None or guidance == 1.0:
            return model(x, t, y)
        y_null = torch.full_like(y, model.num_classes)
        if guidance == 0.0:
            return model(x, t, y_null)
        eps = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, y_null]))
        e_c, e_u = eps.chunk(2)
        return e_u + guidance * (e_c - e_u)

    def _x0_from_eps(self, x, t_int, eps, clip=True):
        x0 = (x - self.sqrt_1m_abar[t_int] * eps) / self.sqrt_abar[t_int]
        return x0.clamp(-1, 1) if clip else x0

    # -------------------------------------------------------- pas de temps
    def timesteps(self, steps: int, spacing: str = "uniform"):
        """Sous-suite décroissante de {T-1, ..., 0} de longueur `steps`."""
        steps = max(1, min(steps, self.T))
        if spacing == "uniform":
            ts = torch.linspace(self.T - 1, 0, steps)
        elif spacing == "quadratic":  # plus de pas près de t=0 (DDIM)
            ts = (torch.linspace(math.sqrt(self.T - 1), 0, steps)) ** 2
        else:
            raise ValueError(spacing)
        ts = ts.round().long().tolist()
        out = []
        for t in ts:  # supprime les doublons en gardant l'ordre
            if not out or t != out[-1]:
                out.append(t)
        return out

    # ----------------------------------------------------- échantillonneurs
    @torch.no_grad()
    def sample(
        self,
        model,
        n: int,
        shape,
        y=None,
        method: str = "ddim",
        steps: int = 50,
        eta: float = 0.0,
        guidance: float = 1.0,
        spacing: str = "uniform",
        seed=None,
        return_trajectory: bool = False,
    ):
        """Génère n images. shape = (C, H, W). Retourne x (et la trajectoire des x0 prédits)."""
        g = torch.Generator(device=self.device)
        if seed is not None:
            g.manual_seed(seed)
        else:
            g.seed()
        x = torch.randn((n, *shape), device=self.device, generator=g)
        if y is not None:
            y = y.to(self.device)

        if method == "ddpm":
            return self._ddpm(model, x, y, guidance, g, return_trajectory)
        ts = self.timesteps(steps, spacing)
        if method == "ddim":
            return self._ddim(model, x, y, ts, eta, guidance, g, return_trajectory)
        if method == "dpmsolver":
            return self._dpmsolver(model, x, y, ts, guidance, return_trajectory)
        raise ValueError(f"Méthode inconnue : {method}")

    def _ddpm(self, model, x, y, guidance, g, traj):
        trajectory = []
        for t in reversed(range(self.T)):
            eps = self.predict_eps(model, x, t, y, guidance)
            x0 = self._x0_from_eps(x, t, eps)
            mean = self.post_c0[t] * x0 + self.post_ct[t] * x
            if t > 0:
                z = torch.randn(x.shape, device=x.device, generator=g)
                x = mean + self.post_var[t].sqrt() * z
            else:
                x = mean
            if traj and (t % (self.T // 10) == 0):
                trajectory.append(x0.cpu())
        return (x, trajectory) if traj else x

    def _ddim(self, model, x, y, ts, eta, guidance, g, traj):
        trajectory = []
        for i, t in enumerate(ts):
            t_prev = ts[i + 1] if i + 1 < len(ts) else -1
            abar_t = self.abar[t]
            abar_p = self.abar[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=x.device)
            eps = self.predict_eps(model, x, t, y, guidance)
            x0 = self._x0_from_eps(x, t, eps)
            eps = (x - abar_t.sqrt() * x0) / (1 - abar_t).sqrt()  # cohérent avec x0 tronqué
            sigma = eta * ((1 - abar_p) / (1 - abar_t) * (1 - abar_t / abar_p)).clamp(min=0).sqrt()
            direction = (1 - abar_p - sigma**2).clamp(min=0).sqrt() * eps
            x = abar_p.sqrt() * x0 + direction
            if eta > 0 and t_prev >= 0:
                x = x + sigma * torch.randn(x.shape, device=x.device, generator=g)
            if traj:
                trajectory.append(x0.cpu())
        return (x, trajectory) if traj else x

    def _dpmsolver(self, model, x, y, ts, guidance, traj):
        """DPM-Solver++(2M) avec prédiction de x0 ; premier et dernier pas d'ordre 1."""
        trajectory = []
        alpha = lambda t: self.sqrt_abar[t]
        sigma = lambda t: self.sqrt_1m_abar[t]
        lam = lambda t: torch.log(alpha(t) / sigma(t))
        x0_prev, h_prev = None, None
        for i, t in enumerate(ts):
            t_next = ts[i + 1] if i + 1 < len(ts) else -1
            eps = self.predict_eps(model, x, t, y, guidance)
            x0 = self._x0_from_eps(x, t, eps)
            if traj:
                trajectory.append(x0.cpu())
            if t_next < 0:  # dernier pas : on renvoie la prédiction de x0
                x = x0
                break
            h = lam(t_next) - lam(t)
            if x0_prev is None:
                D = x0
            else:
                r = h_prev / h
                D = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * x0_prev
            x = (sigma(t_next) / sigma(t)) * x - alpha(t_next) * torch.expm1(-h) * D
            x0_prev, h_prev = x0, h
        return (x, trajectory) if traj else x


def build_diffusion(cfg: dict, device) -> GaussianDiffusion:
    d = cfg["diffusion"]
    return GaussianDiffusion(T=d["T"], schedule=d["schedule"], device=device)
