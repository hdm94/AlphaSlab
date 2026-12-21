import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from alphaslab.data_models import CellType, ParamIdx
from alphaslab.env.vectorised_env import EnvObs
from alphaslab.models.base import BaseActorCritic
from alphaslab.models.blocks import DownBlock, FiLMConvBlock, UpBlock, ortho_init

_MASK_LOGIT = -1e9


class _UNetEncoder(nn.Module):
    """Downsampling encoder returning `(bottleneck, skip_connections)`."""

    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        depth: int,
        cond_dim: int,
        norm_groups: int,
    ) -> None:
        super().__init__()
        self.stem = FiLMConvBlock(in_channels, base_channels, cond_dim, norm_groups)
        self.downs = nn.ModuleList()
        self.skip_channels: list[int] = [base_channels]

        ch = base_channels
        for _ in range(depth):
            next_ch = ch * 2
            self.downs.append(DownBlock(ch, next_ch, cond_dim, norm_groups))
            self.skip_channels.append(next_ch)
            ch = next_ch

        self.out_channels = ch

    def forward(self, x: Tensor, cond: Tensor) -> tuple[Tensor, list[Tensor]]:
        h = self.stem(x, cond)
        skips = [h]
        for down in self.downs:
            h = down(h, cond)
            skips.append(h)
        # Final element is the bottleneck; preceding elements are decoder skips
        return skips[-1], skips[:-1]


class UNetActorCritic(BaseActorCritic):
    """FiLM-conditioned U-Net actor with separate (or shared-encoder) critic.

    - **Spatial input** (`10` channels): `[geometry (5), log1p(loading) (1), action_mask (1), util_maps (3)]`
      where `util_maps` are `log1p`-compressed `[shear_util, bending_util, deflection_util]`.
    - **Conditioning** (`10` scalars): `[signed_log1p(params) (9), budget_remaining (1)]` via FiLM.
    - **Critic**: Separate encoder-only CNN (`share_backbone=False`) or shared actor bottleneck
      (`share_backbone=True`), plus optional privileged utilisation and budget scalars.
    """

    def __init__(
        self,
        in_channels: int = len(CellType) + 5,  # 5 geom + 1 load + 1 mask + 3 util_maps
        param_dim: int = len(ParamIdx) + 1,  # 9 slab params + 1 budget_remaining
        base_channels: int = 32,
        depth: int = 3,
        param_embed_dim: int = 64,
        norm_groups: int = 8,
        share_backbone: bool = False,
        use_privileged_critic: bool = True,
        priv_scalar_dim: int = 5,
    ) -> None:
        super().__init__()
        self.share_backbone = share_backbone
        self.use_privileged_critic = use_privileged_critic
        self.priv_scalar_dim = priv_scalar_dim

        # Shared scalar parameter MLP -> FiLM conditioning vector
        self.param_mlp = nn.Sequential(
            ortho_init(nn.Linear(param_dim, param_embed_dim)),
            nn.SiLU(),
            ortho_init(nn.Linear(param_embed_dim, param_embed_dim)),
            nn.SiLU(),
        )

        # Actor: U-Net encoder + decoder + 1x1 policy logits head
        self.actor_encoder = _UNetEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            depth=depth,
            cond_dim=param_embed_dim,
            norm_groups=norm_groups,
        )
        self.actor_ups = nn.ModuleList()
        ch = self.actor_encoder.out_channels
        for skip_ch in reversed(self.actor_encoder.skip_channels[:-1]):
            self.actor_ups.append(UpBlock(ch, skip_ch, skip_ch, param_embed_dim, norm_groups))
            ch = skip_ch
        self.actor_head = ortho_init(nn.Conv2d(ch, 1, kernel_size=1), gain=0.01)

        # Critic: optional separate encoder + global-pooled MLP
        if not share_backbone:
            self.critic_encoder: _UNetEncoder | None = _UNetEncoder(
                in_channels=in_channels,
                base_channels=base_channels,
                depth=depth,
                cond_dim=param_embed_dim,
                norm_groups=norm_groups,
            )
            critic_feat_ch = self.critic_encoder.out_channels
        else:
            self.critic_encoder = None
            critic_feat_ch = self.actor_encoder.out_channels

        # Global avg + max pool (2 * C) + cond + optional privileged scalars
        critic_mlp_in = 2 * critic_feat_ch + param_embed_dim + (priv_scalar_dim if use_privileged_critic else 0)
        self.critic_head = nn.Sequential(
            ortho_init(nn.Linear(critic_mlp_in, 128)),
            nn.SiLU(),
            ortho_init(nn.Linear(128, 1), gain=1.0),
        )

    # ------------------------------------------------------------------
    # Input encoding helpers
    # ------------------------------------------------------------------

    def _encode_spatial(self, obs: EnvObs) -> Tensor:
        log_load = torch.log1p(obs.loading.clamp(min=0.0)).unsqueeze(1)
        mask_ch = obs.action_mask.to(dtype=obs.geometry.dtype).unsqueeze(1)
        util_maps = obs.util_maps.to(device=obs.geometry.device, dtype=obs.geometry.dtype)
        return torch.cat([obs.geometry, log_load, mask_ch, util_maps], dim=1)  # (B, 10, H, W)

    def _encode_cond(self, obs: EnvObs) -> Tensor:
        # Signed log1p compresses multi-order-of-magnitude params (e.g. E ~ 3e10 Pa, D ~ 4e7 N·m)
        p = obs.params
        scaled_params = torch.sign(p) * torch.log1p(p.abs())
        vec = torch.cat([scaled_params, obs.budget_remaining.unsqueeze(1)], dim=1)
        return self.param_mlp(vec)

    def _critic_from_bottleneck(self, bottleneck: Tensor, cond: Tensor, obs: EnvObs) -> Tensor:
        avg_pool = bottleneck.mean(dim=(-2, -1))
        max_pool = bottleneck.amax(dim=(-2, -1))
        parts = [avg_pool, max_pool, cond]
        if self.use_privileged_critic:
            if obs.critic_priv is None:
                priv = torch.zeros(
                    bottleneck.shape[0],
                    self.priv_scalar_dim,
                    dtype=bottleneck.dtype,
                    device=bottleneck.device,
                )
            else:
                priv = obs.critic_priv.scalars.to(device=bottleneck.device, dtype=bottleneck.dtype)
            parts.append(priv)
        return self.critic_head(torch.cat(parts, dim=1)).squeeze(-1).float()

    def _compute_value(self, obs: EnvObs, x: Tensor, cond: Tensor, actor_bottleneck: Tensor | None) -> Tensor:
        if self.share_backbone:
            assert actor_bottleneck is not None
            return self._critic_from_bottleneck(actor_bottleneck, cond, obs)

        assert self.critic_encoder is not None
        critic_bottleneck, _ = self.critic_encoder(x, cond)
        return self._critic_from_bottleneck(critic_bottleneck, cond, obs)

    # ------------------------------------------------------------------
    # BaseActorCritic interface
    # ------------------------------------------------------------------

    def get_value(self, obs: EnvObs) -> Tensor:
        x = self._encode_spatial(obs)
        cond = self._encode_cond(obs)
        actor_bottleneck = self.actor_encoder(x, cond)[0] if self.share_backbone else None
        return self._compute_value(obs, x, cond, actor_bottleneck)

    def get_action_and_value(
        self,
        obs: EnvObs,
        action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self._encode_spatial(obs)
        cond = self._encode_cond(obs)

        bottleneck, skips = self.actor_encoder(x, cond)
        h = bottleneck
        for up, skip in zip(self.actor_ups, reversed(skips), strict=True):
            h = up(h, skip, cond)

        logits = self.actor_head(h).flatten(1).float()  # (B, H * W) FP32 for stable Categorical
        masked_logits = logits.masked_fill(~obs.flat_action_mask, _MASK_LOGIT)
        dist = Categorical(logits=masked_logits)

        if action is None:
            action = dist.sample()

        value = self._compute_value(obs, x, cond, bottleneck)
        return action, dist.log_prob(action), dist.entropy(), value
