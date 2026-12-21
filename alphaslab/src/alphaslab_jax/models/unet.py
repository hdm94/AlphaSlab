"""Flax NNX FiLM-conditioned U-Net actor-critic (NHWC layout for fast cuDNN execution)."""

import math

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp

from alphaslab_jax.types import CellType, EnvObs, ParamIdx

_MASK_LOGIT = -1e9


def _valid_groups(num_channels: int, requested: int) -> int:
    g = min(requested, num_channels)
    while g > 1 and num_channels % g != 0:
        g -= 1
    return g


class FiLMConvBlock(nnx.Module):
    """Two 3x3 conv layers (NHWC) with GroupNorm, SiLU, residual skip, and FiLM conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        norm_groups: int = 8,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.float32,
    ) -> None:
        g = _valid_groups(out_channels, norm_groups)
        k_init = nnx.initializers.orthogonal(scale=math.sqrt(2.0))
        z_init = nnx.initializers.zeros_init()

        self.conv1 = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            padding="SAME",
            kernel_init=k_init,
            bias_init=z_init,
            dtype=dtype,
            rngs=rngs,
        )
        self.norm1 = nnx.GroupNorm(num_features=out_channels, num_groups=g, dtype=dtype, rngs=rngs)
        self.film = nnx.Linear(
            cond_dim,
            2 * out_channels,
            kernel_init=nnx.initializers.orthogonal(scale=1.0),
            bias_init=z_init,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            out_channels,
            out_channels,
            kernel_size=(3, 3),
            padding="SAME",
            kernel_init=k_init,
            bias_init=z_init,
            dtype=dtype,
            rngs=rngs,
        )
        self.norm2 = nnx.GroupNorm(num_features=out_channels, num_groups=g, dtype=dtype, rngs=rngs)
        self.use_skip_conv = in_channels != out_channels
        if self.use_skip_conv:
            self.skip = nnx.Conv(
                in_channels,
                out_channels,
                kernel_size=(1, 1),
                padding="SAME",
                kernel_init=nnx.initializers.orthogonal(scale=1.0),
                bias_init=z_init,
                dtype=dtype,
                rngs=rngs,
            )

    def __call__(self, x: Array, cond: Array) -> Array:
        h = self.norm1(self.conv1(x))
        scale, shift = jnp.split(self.film(cond), 2, axis=-1)
        h = h * (1.0 + scale[:, None, None, :]) + shift[:, None, None, :]
        h = nnx.silu(h)
        h = nnx.silu(self.norm2(self.conv2(h)))
        skip = self.skip(x) if self.use_skip_conv else x
        return h + skip


class DownBlock(nnx.Module):
    """Stride-2 spatial downsampling followed by a FiLMConvBlock."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        norm_groups: int = 8,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.float32,
    ) -> None:
        self.downsample = nnx.Conv(
            in_channels,
            in_channels,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="SAME",
            kernel_init=nnx.initializers.orthogonal(scale=math.sqrt(2.0)),
            bias_init=nnx.initializers.zeros_init(),
            dtype=dtype,
            rngs=rngs,
        )
        self.block = FiLMConvBlock(
            in_channels, out_channels, cond_dim, norm_groups, rngs=rngs, dtype=dtype
        )

    def __call__(self, x: Array, cond: Array) -> Array:
        return self.block(self.downsample(x), cond)


class UpBlock(nnx.Module):
    """Bilinear upsampling to match skip resolution, channel concat, and FiLMConvBlock."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        cond_dim: int,
        norm_groups: int = 8,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.float32,
    ) -> None:
        self.block = FiLMConvBlock(
            in_channels + skip_channels,
            out_channels,
            cond_dim,
            norm_groups,
            rngs=rngs,
            dtype=dtype,
        )

    def __call__(self, x: Array, skip: Array, cond: Array) -> Array:
        b, h, w, _ = skip.shape
        x_up = jax.image.resize(x, shape=(b, h, w, x.shape[-1]), method="bilinear")
        return self.block(jnp.concatenate([x_up, skip], axis=-1), cond)


class _UNetEncoder(nnx.Module):
    """Downsampling encoder returning `(bottleneck, skip_connections)`."""

    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        depth: int,
        cond_dim: int,
        norm_groups: int,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.float32,
    ) -> None:
        self.stem = FiLMConvBlock(
            in_channels, base_channels, cond_dim, norm_groups, rngs=rngs, dtype=dtype
        )
        downs = []
        skip_channels = [base_channels]
        ch = base_channels
        for _ in range(depth):
            next_ch = ch * 2
            downs.append(DownBlock(ch, next_ch, cond_dim, norm_groups, rngs=rngs, dtype=dtype))
            skip_channels.append(next_ch)
            ch = next_ch
        self.downs = nnx.List(downs)
        self.skip_channels = tuple(skip_channels)
        self.out_channels = ch

    def __call__(self, x: Array, cond: Array) -> tuple[Array, list[Array]]:
        h = self.stem(x, cond)
        skips = [h]
        for down in self.downs:
            h = down(h, cond)
            skips.append(h)
        return skips[-1], skips[:-1]


class UNetActorCritic(nnx.Module):
    """Flax NNX FiLM-conditioned U-Net actor with separate (or shared-encoder) critic."""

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
        dtype: jnp.dtype = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.share_backbone = share_backbone
        self.use_privileged_critic = use_privileged_critic
        self.priv_scalar_dim = priv_scalar_dim
        self.dtype = dtype

        k_init = nnx.initializers.orthogonal(scale=math.sqrt(2.0))
        z_init = nnx.initializers.zeros_init()

        self.param_fc1 = nnx.Linear(
            param_dim, param_embed_dim, kernel_init=k_init, bias_init=z_init, dtype=dtype, rngs=rngs
        )
        self.param_fc2 = nnx.Linear(
            param_embed_dim,
            param_embed_dim,
            kernel_init=k_init,
            bias_init=z_init,
            dtype=dtype,
            rngs=rngs,
        )

        self.actor_encoder = _UNetEncoder(
            in_channels, base_channels, depth, param_embed_dim, norm_groups, rngs=rngs, dtype=dtype
        )
        ups = []
        ch = self.actor_encoder.out_channels
        for skip_ch in reversed(self.actor_encoder.skip_channels[:-1]):
            ups.append(UpBlock(ch, skip_ch, skip_ch, param_embed_dim, norm_groups, rngs=rngs, dtype=dtype))
            ch = skip_ch
        self.actor_ups = nnx.List(ups)
        self.actor_head = nnx.Conv(
            ch,
            1,
            kernel_size=(1, 1),
            padding="SAME",
            kernel_init=nnx.initializers.orthogonal(scale=0.01),
            bias_init=z_init,
            dtype=dtype,
            rngs=rngs,
        )

        if not share_backbone:
            self.critic_encoder = _UNetEncoder(
                in_channels,
                base_channels,
                depth,
                param_embed_dim,
                norm_groups,
                rngs=rngs,
                dtype=dtype,
            )
            critic_feat_ch = self.critic_encoder.out_channels
        else:
            self.critic_encoder = None
            critic_feat_ch = self.actor_encoder.out_channels

        critic_in = 2 * critic_feat_ch + param_embed_dim + (priv_scalar_dim if use_privileged_critic else 0)
        self.critic_fc1 = nnx.Linear(
            critic_in, 128, kernel_init=k_init, bias_init=z_init, dtype=dtype, rngs=rngs
        )
        self.critic_fc2 = nnx.Linear(
            128,
            1,
            kernel_init=nnx.initializers.orthogonal(scale=1.0),
            bias_init=z_init,
            dtype=dtype,
            rngs=rngs,
        )

    def _encode_spatial(self, obs: EnvObs) -> Array:
        log_load = jnp.log1p(jnp.maximum(obs.loading, 0.0))[..., None]
        mask_ch = obs.action_mask.astype(jnp.float32)[..., None]
        x = jnp.concatenate([obs.geometry, log_load, mask_ch, obs.util_maps], axis=-1)
        return x.astype(self.dtype)

    def _encode_cond(self, obs: EnvObs) -> Array:
        p = obs.params
        scaled = jnp.sign(p) * jnp.log1p(jnp.abs(p))
        vec = jnp.concatenate([scaled, obs.budget_remaining[:, None]], axis=-1).astype(self.dtype)
        return nnx.silu(self.param_fc2(nnx.silu(self.param_fc1(vec))))

    def _critic_from_bottleneck(self, bottleneck: Array, cond: Array, obs: EnvObs) -> Array:
        avg_pool = jnp.mean(bottleneck, axis=(1, 2))
        max_pool = jnp.max(bottleneck, axis=(1, 2))
        parts = [avg_pool, max_pool, cond]
        if self.use_privileged_critic:
            parts.append(obs.critic_priv.scalars.astype(self.dtype))
        h = nnx.silu(self.critic_fc1(jnp.concatenate(parts, axis=-1)))
        return self.critic_fc2(h).squeeze(-1).astype(jnp.float32)

    def get_value(self, obs: EnvObs) -> Array:
        x = self._encode_spatial(obs)
        cond = self._encode_cond(obs)
        if self.share_backbone:
            bottleneck, _ = self.actor_encoder(x, cond)
        else:
            assert self.critic_encoder is not None
            bottleneck, _ = self.critic_encoder(x, cond)
        return self._critic_from_bottleneck(bottleneck, cond, obs)

    def get_logits_and_value(self, obs: EnvObs) -> tuple[Array, Array]:
        x = self._encode_spatial(obs)
        cond = self._encode_cond(obs)

        bottleneck, skips = self.actor_encoder(x, cond)
        h = bottleneck
        for up, skip in zip(self.actor_ups, reversed(skips), strict=True):
            h = up(h, skip, cond)

        logits = self.actor_head(h).reshape(x.shape[0], -1).astype(jnp.float32)
        flat_mask = obs.action_mask.reshape(x.shape[0], -1)
        masked_logits = jnp.where(flat_mask, logits, _MASK_LOGIT)

        if self.share_backbone:
            value = self._critic_from_bottleneck(bottleneck, cond, obs)
        else:
            assert self.critic_encoder is not None
            c_bottleneck, _ = self.critic_encoder(x, cond)
            value = self._critic_from_bottleneck(c_bottleneck, cond, obs)

        return masked_logits, value

    def get_action_and_value(
        self,
        obs: EnvObs,
        rng: Array,
        action: Array | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        masked_logits, value = self.get_logits_and_value(obs)
        log_probs_all = jax.nn.log_softmax(masked_logits, axis=-1)
        probs = jnp.exp(log_probs_all)

        if action is None:
            action = jax.random.categorical(rng, masked_logits, axis=-1)

        log_prob = jnp.take_along_axis(log_probs_all, action[:, None], axis=-1).squeeze(-1)
        # Mask zero-prob terms to avoid 0 * -inf = NaN
        entropy = -jnp.sum(jnp.where(probs > 0.0, probs * log_probs_all, 0.0), axis=-1)
        return action, log_prob, entropy, value
