from wan.modules.attention import attention
from wan.modules.model import (
    WanRMSNorm,
    rope_apply,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from einops import rearrange
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.nn.attention.flex_attention import BlockMask
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch.nn.functional as F
import torch
import math
import torch.distributed as dist
try:
    from utils.prope import PropeDotProductAttention
    _PROPE_AVAILABLE = True
except ImportError:
    _PROPE_AVAILABLE = False

from wan.modules.ltm_processor import (
    LTMAttentionMetadata,
    LTMAttentionProcessor,
    build_ltm_metadata,
)

# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6,
                 use_ltm_attn=False,
                 ltm_tile_size=(1, 8, 8),
                 ltm_topk=-1,
                 stm_sliding_window=-1):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.max_attention_size = 32760 if local_attn_size == -1 else local_attn_size * 1560

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        # PRoPE: set to a PropeDotProductAttention instance via CausalWanModel.setup_prope()
        self.prope = None

        # Long-Term Memory (LTM branch). When enabled, the training-time
        # forward path combines STM (sliding-window dense via flex_attention)
        # with LTM (sparse via LTMAttentionProcessor), gated by a
        # zero-init mem_proj so the initial output equals the STM-only result.
        self.use_ltm_attn = use_ltm_attn
        self.ltm_tile_size = tuple(ltm_tile_size)
        self.ltm_topk = ltm_topk
        self.stm_sliding_window = stm_sliding_window
        if use_ltm_attn:
            assert ltm_topk != -1, "ltm_topk must be set when use_ltm_attn=True"
            assert stm_sliding_window != -1, "stm_sliding_window must be set when use_ltm_attn=True"
            self.ltm_process = LTMAttentionProcessor(ltm_tile_size=self.ltm_tile_size)
            self.mem_proj = nn.Linear(dim, dim, bias=False)
            self.mem_proj.weight.data.zero_()
        else:
            self.ltm_process = None
            self.mem_proj = None

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        is_tf=False,
        ltm_metadata=None,
        num_frame_per_block=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            block_mask (BlockMask)
            is_tf(bool): teacher-forcing; x arrives as (2B, F*fs, dim) batch-concat
            ltm_metadata: LTMAttentionMetadata; required when use_ltm_attn=True
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        # Keep the un-projected input for mem_proj on the LTM path.
        input_hs = x if self.use_ltm_attn else None
        q, k, v = qkv_fn(x)

        if kv_cache is None:

            if self.prope is not None and hasattr(self.prope, 'apply_fn_q'):
                # PRoPE path. In TF mode viewmats are precomputed for 2F cameras (clean||noisy),
                # so the full 2F*fs sequence can be encoded directly without chunking.
                q_t = q.permute(0, 2, 1, 3)
                k_t = k.permute(0, 2, 1, 3)
                v_t = v.permute(0, 2, 1, 3)
                roped_query = self.prope._apply_to_q(q_t).type_as(v)
                roped_key = self.prope._apply_to_k(k_t).type_as(v)
                v = self.prope._apply_to_v(v_t)
            else:
                # Original RoPE path (kept intact)
                if is_tf:
                    q_chunk = torch.chunk(q, 2, dim=1)
                    k_chunk = torch.chunk(k, 2, dim=1)
                    roped_query = []
                    roped_key = []
                    # rope should be same for clean and noisy parts
                    for ii in range(2):
                        rq = rope_apply(q_chunk[ii], grid_sizes, freqs).type_as(v)
                        rk = rope_apply(k_chunk[ii], grid_sizes, freqs).type_as(v)
                        roped_query.append(rq)
                        roped_key.append(rk)

                    roped_query = torch.cat(roped_query, dim=1)
                    roped_key = torch.cat(roped_key, dim=1)
                else:
                    roped_query = rope_apply(q, grid_sizes, freqs).type_as(v)
                    roped_key = rope_apply(k, grid_sizes, freqs).type_as(v)

            if is_tf:
                roped_query = rearrange(roped_query, '(f b) h l c -> b h (f l) c', f=2)
                roped_key = rearrange(roped_key, '(f b) h l c -> b h (f l) c', f=2)
                v = rearrange(v, '(f b) h l c -> b h (f l) c', f=2)

            padded_length = math.ceil(roped_query.shape[2] / 128) * 128 - roped_query.shape[2]
            pad = lambda t: torch.cat(
                    [t, torch.zeros(t.shape[0], t.shape[1], padded_length, t.shape[3],
                                    device=t.device, dtype=v.dtype)], dim=2)
            padded_roped_query, padded_roped_key, padded_v = pad(roped_query), pad(roped_key), pad(v)

            x = flex_attention(
                query=padded_roped_query,   # b h l d
                key=padded_roped_key,
                value=padded_v,
                block_mask=block_mask
            )
            if padded_length > 0:
                x = x[:, :, :-padded_length]

            # ── LTM branch ──
            # x at this point is the STM output (sliding-window dense attention via
            # flex_attention). The LTM contribution is computed by the sparse LTM
            # processor and gated by mem_proj (zero-init so the initial total
            # equals STM exactly). Both branches operate in the (B, H, F*fs, D)
            # layout the TF path has already materialised; non-TF inputs use the
            # same call with f=1 implicitly.
            if self.use_ltm_attn:
                assert ltm_metadata is not None, "ltm_metadata required for LTM path"
                # mem_proj operates on the pre-attention input. In TF mode
                # ltm_input is (2B, S, dim) → reshape to (B, H, 2*S, D) before
                # multiplying with out_v.
                mem_proj_matrix = self.mem_proj(input_hs).view(b, s, n, d).permute(0, 2, 1, 3)
                if is_tf:
                    mem_proj_matrix = rearrange(
                        mem_proj_matrix, '(f b) h l c -> b h (f l) c', f=2
                    )
                out_v = self.ltm_process(
                    roped_query, roped_key, v,
                    ltm_metadata=ltm_metadata,
                    enable_clean_noise_mask=is_tf,
                    num_frame_per_block=num_frame_per_block
                )
                x = x + mem_proj_matrix * out_v

            if is_tf:
                x = rearrange(x, 'b h (f l) c -> (f b) h l c', f=2)

            # Apply PRoPE output transform after attention
            if self.prope is not None and hasattr(self.prope, 'apply_fn_o'):
                x = self.prope._apply_to_o(x)
        else:
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            current_start_frame = current_start // frame_seqlen

            if self.prope is not None and hasattr(self.prope, 'apply_fn_q'):
                q_t = q.permute(0, 2, 1, 3)
                k_t = k.permute(0, 2, 1, 3)
                v_t = v.permute(0, 2, 1, 3)
                roped_query_h = self.prope._apply_to_q(q_t).type_as(v)
                roped_key_h = self.prope._apply_to_k(k_t).type_as(v)
                roped_v_h = self.prope._apply_to_v(v_t)
            else:
                roped_query = causal_rope_apply(
                    q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
                roped_key = causal_rope_apply(
                    k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
                roped_query_h = roped_query.permute(0, 2, 1, 3)
                roped_key_h = roped_key.permute(0, 2, 1, 3)
                roped_v_h = v.permute(0, 2, 1, 3)

            current_end = current_start + roped_query_h.shape[2]
            nfpb = num_frame_per_block or 1
            write_cache = kv_cache.get("write_cache", True)

            if self.use_ltm_attn:
                assert ltm_metadata is not None, "ltm_metadata required for LTM inference"
                mem_proj_matrix = self.mem_proj(input_hs).view(b, s, n, d).permute(0, 2, 1, 3)

                patch_F = grid_sizes[0][0].item()
                patch_H = grid_sizes[0][1].item()
                patch_W = grid_sizes[0][2].item()
                # num_cached_frames = kv_cache.get("num_frames", 0)
                if kv_cache["k"] is not None and kv_cache["v"] is not None:
                    k_stm = torch.cat([kv_cache["k"], roped_key_h], dim=2)
                    v_stm = torch.cat([kv_cache["v"], roped_v_h], dim=2)
                else:
                    k_stm = roped_key_h
                    v_stm = roped_v_h

                # STM: only attend to the last stm_sliding_window latent frames.
                out_s = F.scaled_dot_product_attention(
                    roped_query_h, k_stm, v_stm, dropout_p=0.0, is_causal=False
                )

                # LTM: tile/compress current block only; merged tiled+compressed KV
                # lives in kv_cache (no separate meta_kv for full history).
                out_v = self.ltm_process(
                    roped_query_h,
                    roped_key_h,
                    roped_v_h,
                    ltm_metadata=ltm_metadata,
                    kv_cache=kv_cache,
                    write_cache=write_cache,
                    enable_clean_noise_mask=False,
                    num_frame_per_block=nfpb,
                    apply_block_causal_mask=False,
                )
                if write_cache: 
                    keep_length = (self.stm_sliding_window - num_frame_per_block) * frame_seqlen
                    kv_cache["k"] = k_stm[:, :, -keep_length:, :]
                    kv_cache["v"] = v_stm[:, :, -keep_length:, :]
                    # kv_cache["num_frames"] = num_cached_frames + patch_F
                x = out_s + mem_proj_matrix * out_v
            else:
                roped_query = roped_query_h.permute(0, 2, 1, 3)
                roped_key = roped_key_h.permute(0, 2, 1, 3)
                v = roped_v_h.permute(0, 2, 1, 3)
                sink_tokens = self.sink_size * frame_seqlen
                kv_cache_size = kv_cache["k"].shape[1]
                num_new_tokens = roped_query.shape[1]
                if self.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
                        num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
                    num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
                    num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens
                    kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    local_end_index = kv_cache["local_end_index"].item() + current_end - \
                        kv_cache["global_end_index"].item() - num_evicted_tokens
                    local_start_index = local_end_index - num_new_tokens
                    kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                    kv_cache["v"][:, local_start_index:local_end_index] = v
                else:
                    local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
                    local_start_index = local_end_index - num_new_tokens
                    kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                    kv_cache["v"][:, local_start_index:local_end_index] = v

                k_attn = kv_cache["k"][:, max(0, local_end_index - self.max_attention_size):local_end_index]
                v_attn = kv_cache["v"][:, max(0, local_end_index - self.max_attention_size):local_end_index]
                x = attention(roped_query, k_attn, v_attn)
                x = x.transpose(1, 2)
                kv_cache["local_end_index"].fill_(local_end_index)

            if self.prope is not None and hasattr(self.prope, 'apply_fn_o'):
                x = self.prope._apply_to_o(x)
            kv_cache["global_end_index"].fill_(current_end)

        # output
        x = x.permute(0, 2, 1, 3).flatten(2)
        x = self.o(x)

        return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 use_ltm_attn=False,
                 ltm_tile_size=(1, 8, 8),
                 ltm_topk=-1,
                 stm_sliding_window=-1):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(
            dim, num_heads, local_attn_size, sink_size, qk_norm, eps,
            use_ltm_attn=use_ltm_attn,
            ltm_tile_size=ltm_tile_size,
            ltm_topk=ltm_topk,
            stm_sliding_window=stm_sliding_window,
        )
        if cross_attn_type is not None:
            self.norm3 = WanLayerNorm(
                dim, eps,
                elementwise_affine=True) if cross_attn_norm else nn.Identity()
            self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                          num_heads,
                                                                          (-1, -1),
                                                                          qk_norm,
                                                                          eps)
        else:
            self.norm3 = None
            self.cross_attn = None
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        is_tf=False,
        ltm_metadata=None,
        num_frame_per_block=4
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            is_tf(bool): teacher-forcing; x/e are batch-concat (2B, F*fs/F, ...)
            ltm_metadata: forwarded to self_attn when LTM is enabled
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        # assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start,
            is_tf=is_tf, ltm_metadata=ltm_metadata, num_frame_per_block=num_frame_per_block
        )

        # with amp.autocast(dtype=torch.float32):
        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention
        if self.cross_attn is not None and context is not None:
            x = x + self.cross_attn(self.norm3(x), context, context_lens,
                                    crossattn_cache=crossattn_cache)

        # ffn
        y = self.ffn(
            (self.norm2(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
        )
        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[5]).flatten(1, 2)
        return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 use_ltm_attn=False,
                 ltm_tile_size=(1, 8, 8),
                 ltm_topk=-1,
                 stm_sliding_window=-1):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.use_ltm_attn = use_ltm_attn
        self.ltm_tile_size = tuple(ltm_tile_size)
        self.ltm_topk = ltm_topk
        self.stm_sliding_window = stm_sliding_window

        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        cross_attn_type = None

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        
        if cross_attn_type is not None:
            self.text_embedding = nn.Sequential(
                nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
                nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps,
                                    use_ltm_attn=use_ltm_attn,
                                    ltm_tile_size=self.ltm_tile_size,
                                    ltm_topk=ltm_topk,
                                    stm_sliding_window=stm_sliding_window)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

        self.block_mask = None
        self.ltm_metadata = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

        self.prope = None
        self.prope_Ks = None

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                        device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for tmp in frame_indices:
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_teacher_forcing_mask(  # prepare tf attn mask for flex attention; add support for STM Mask
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1,
        local_attn_size: int = -1,
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent chunk] [1 latent chunk] ... [1 latent chunk]
        We use flexattention to construct the attention mask.

        ``local_attn_size`` (in frames, default -1 = no limit) restricts both
        clean and noisy q to kv inside the most recent ``local_attn_size``
        frames (window anchored at the end of q's own clean block). The noisy
        half still excludes its own clean block to avoid teacher-forcing leak,
        so a noisy q sees (1 noisy block of itself) plus up to
        (local_attn_size - num_frame_per_block) frames of preceding clean kv.
        """
        # debug
        DEBUG = False
        # if DEBUG:
        #     num_frames = 9
        #     frame_seqlen = 256

        total_length = num_frames * frame_seqlen * 2

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        clean_ends = num_frames * frame_seqlen
        # for clean context frames, we can construct their flex attention mask based on a [start, end] interval
        context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        # for noisy frames, we need two intervals to construct the flex attention mask [context_start, context_end] [noisy_start, noisy_end]
        noise_context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)

        # chunk-wise causal mask will attend to all elements that are before the end of the current chunk
        attention_chunk_size = frame_seqlen * num_frame_per_block
        window_tokens = local_attn_size * frame_seqlen if local_attn_size != -1 else None
        frame_indices = torch.arange(
            start=0,
            end=num_frames * frame_seqlen,
            step=attention_chunk_size,
            device=device, dtype=torch.long
        )

        # attention for clean context frames
        for start in frame_indices:
            s = int(start)
            chunk_end = s + attention_chunk_size
            context_ends[s:chunk_end] = chunk_end
            if window_tokens is not None:
                context_starts[s:chunk_end] = max(0, chunk_end - window_tokens)

        noisy_image_start_list = torch.arange(
            num_frames * frame_seqlen, total_length,
            step=attention_chunk_size,
            device=device, dtype=torch.long
        )
        noisy_image_end_list = noisy_image_start_list + attention_chunk_size

        # attention for noisy frames
        for block_index, (start, end) in enumerate(zip(noisy_image_start_list, noisy_image_end_list)):
            s, e = int(start), int(end)
            # attend to noisy tokens within the same block
            noise_noise_starts[s:e] = s
            noise_noise_ends[s:e] = e
            # attend to clean context in earlier blocks (own clean block excluded to avoid GT leak)
            noise_context_ends[s:e] = block_index * attention_chunk_size
            if window_tokens is not None:
                # Window anchored at end of own clean block; the own block is
                # excluded above, leaving up to (local_attn_size - num_frame_per_block)
                # frames of preceding clean kv.
                clean_chunk_end = (block_index + 1) * attention_chunk_size
                noise_context_starts[s:e] = max(0, clean_chunk_end - window_tokens)

        def attention_mask(b, h, q_idx, kv_idx):
            # first design the mask for clean frames
            clean_mask = (
                (q_idx < clean_ends)
                & (kv_idx < context_ends[q_idx])
                & (kv_idx >= context_starts[q_idx])
            )
            # then design the mask for noisy frames
            # noisy frames will attend to all clean preceeding clean frames + itself
            C1 = (kv_idx < noise_noise_ends[q_idx]) & (kv_idx >= noise_noise_starts[q_idx])
            C2 = (kv_idx < noise_context_ends[q_idx]) & (kv_idx >= noise_context_starts[q_idx])
            noise_mask = (q_idx >= clean_ends) & (C1 | C2)

            eye_mask = q_idx == kv_idx
            return eye_mask | clean_mask | noise_mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if DEBUG:
            print(block_mask)
            import imageio
            import numpy as np
            from torch.nn.attention.flex_attention import create_mask

            mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
                               padded_length, KV_LEN=total_length + padded_length, device=device)
            import cv2
            mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
            imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [N latent frame] ... [N latent frame]
        The first frame is separated out to support I2V generation
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                        device=device, dtype=torch.long)

        # special handling for the first frame
        ends[:frame_seqlen] = frame_seqlen

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=frame_seqlen,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for idx, tmp in enumerate(frame_indices):
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | \
                    (q_idx == kv_idx)

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                    KV_LEN=total_length + padded_length, _compile=False, device=device)

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        # assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        """
        torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])
        """

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context (optional: skip text cross-attention when context is None)
        context_lens = None
        if context is not None:
            context = self.text_embedding(
                torch.stack([
                    torch.cat(
                        [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                    for u in context
                ]))

            if clip_fea is not None:
                context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
                context = torch.concat([context_clip, context], dim=1)

        ltm_metadata = None
        if self.use_ltm_attn:
            patch_F = grid_sizes[0][0].item()
            patch_H = grid_sizes[0][1].item()
            patch_W = grid_sizes[0][2].item()
            ltm_metadata = build_ltm_metadata(
                dit_seq_shape=(patch_F, patch_H, patch_W),
                ltm_topk=self.ltm_topk,
                ltm_tile_size=self.ltm_tile_size,
                device=device,
                is_tf=False,
            )

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask,
            ltm_metadata=ltm_metadata,
            num_frame_per_block=self.num_frame_per_block,
        )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block_index, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "crossattn_cache": (None if crossattn_cache is None
                                            else crossattn_cache[block_index]),
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                x = block(x, **kwargs)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _forward_train(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        clip_fea=None,
        y=None,
        viewmats=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Construct chunkwise causal attn mask. When LTM is enabled, the
        # flex_attention block_mask above represents the STM (sliding-window
        # dense) path; the local window is therefore overridden to
        # `stm_sliding_window` so STM and LTM are partitioned consistently with
        # the LTM coarse-block mask inside the LTM processor.
        stm_local_attn_size = (
            self.stm_sliding_window if self.use_ltm_attn else self.local_attn_size
        )
        # `is_tf` is a per-call flag, derived from whether teacher-forcing inputs
        # are provided. It MUST be computed independently of the block_mask cache,
        # otherwise iter ≥ 2 (when self.block_mask is already populated) silently
        # falls back to is_tf=False even though clean_x is still given — which then
        # mismatches the (2B, H, L, D) input layout the caller is still producing.
        is_tf = clean_x is not None
        if self.block_mask is None:
            if is_tf:
                if self.independent_first_frame:
                    raise NotImplementedError()
                else:
                    self.block_mask = self._prepare_teacher_forcing_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=stm_local_attn_size,
                    )
            else:
                if self.independent_first_frame:
                    assert not self.use_ltm_attn, "LTM + independent_first_frame is not supported"
                    self.block_mask = self._prepare_blockwise_causal_attn_mask_i2v(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )
                else:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=stm_local_attn_size,
                    )

        # LTM metadata depends on is_tf (TF mode doubles num_tiles[0]), so
        # rebuild every call instead of caching once. build_ltm_metadata has its
        # own lru_cache, so repeated calls with identical args are essentially
        # free.
        if self.use_ltm_attn:
            patch_F = x.shape[2] // self.patch_size[0]
            patch_H = x.shape[-2] // self.patch_size[1]
            patch_W = x.shape[-1] // self.patch_size[2]
            self.ltm_metadata = build_ltm_metadata(
                dit_seq_shape=(patch_F, patch_H, patch_W),
                ltm_topk=self.ltm_topk,
                ltm_tile_size=self.ltm_tile_size,
                device=device,
                is_tf=is_tf,
            )

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        # assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_lens[0] - u.size(1), u.size(2))],
                    dim=1) for u in x
        ])

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context (optional: skip text cross-attention when context is None)
        context_lens = None
        if context is not None:
            context = self.text_embedding(
                torch.stack([
                    torch.cat(
                        [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                    for u in context
                ]))

            if clip_fea is not None:
                context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
                context = torch.concat([context_clip, context], dim=1)

        if clean_x is not None:
            clean_x = [self.patch_embedding(u.unsqueeze(0)) for u in clean_x]
            clean_x = [u.flatten(2).transpose(1, 2) for u in clean_x]

            seq_lens_clean = torch.tensor([u.size(1) for u in clean_x], dtype=torch.long)
            # assert seq_lens_clean.max() <= seq_len
            clean_x = torch.cat([
                torch.cat([u, u.new_zeros(1, seq_lens_clean[0] - u.size(1), u.size(2))], dim=1) for u in clean_x
            ])

            x = torch.cat([clean_x, x], dim=0)  # 2b l h c
            if aug_t is None:
                aug_t = torch.zeros_like(t)
            e_clean = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, aug_t.flatten()).type_as(x))
            e0_clean = self.time_projection(e_clean).unflatten(
                1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
            e0 = torch.cat([e0_clean, e0], dim=0)   # 2b l 6 c

        # Precompute PRoPE apply functions if viewmats are provided.
        # In TF mode duplicate viewmats so PRoPE covers 2F cameras (clean||noisy).
        if viewmats is not None:
            prope_viewmats = torch.cat([viewmats, viewmats], dim=0) if clean_x is not None else viewmats
            self.precompute_prope(prope_viewmats)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask,
            is_tf=is_tf,
            ltm_metadata=self.ltm_metadata,
            num_frame_per_block=self.num_frame_per_block,
        )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

        if clean_x is not None:
            x = x[x.shape[0] // 2:]  # extract noisy half from batch dim

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def forward(
        self,
        *args,
        **kwargs
    ):
        if kwargs.get('kv_cache', None) is not None:
            return self._forward_inference(*args, **kwargs)
        else:
            return self._forward_train(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def setup_prope(
        self,
        patches_x: int,
        patches_y: int,
        image_width: int,
        image_height: int,
        cameras: int,
        prope_max_time: int = 60,
        rope_scale_pattern: str = "rope",
    ):
        """Initialize a single shared PropeDotProductAttention for all self-attention layers."""
        if not _PROPE_AVAILABLE:
            raise ImportError("utils.prope is not available")
        self.prope = PropeDotProductAttention(
            head_dim=self.dim // self.num_heads,
            patches_x=patches_x,
            patches_y=patches_y,
            image_width=image_width,
            image_height=image_height,
            cameras=cameras,
            prope_max_time=prope_max_time,
            rope_scale_pattern=rope_scale_pattern,
        )
        for block in self.blocks:
            block.self_attn.prope = self.prope

        focal_length = 0.24
        fx = focal_length * image_width
        fy = focal_length * image_height
        self.prope_Ks = torch.tensor([
            [fx,  0.0, 0.5 * image_width],
            [0.0, fy,  0.5 * image_height],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32)

    def precompute_prope(self, viewmats: torch.Tensor, Ks=None, **kwargs):
        """Precompute PRoPE apply functions for the current batch of viewmats.

        Args:
            viewmats: (B, T, 4, 4) world-to-camera matrices
            Ks: (3, 3) or (B, T, 3, 3) camera intrinsics; defaults to fixed focal_length=0.24
        """
        if self.prope is not None:
            if Ks is None and self.prope_Ks is not None:
                Ks = self.prope_Ks.to(viewmats.device)
            self.prope._precompute_and_cache_apply_fns_with_tem_rope(
                viewmats=viewmats, Ks=Ks, **kwargs)

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        if hasattr(self, 'text_embedding'):
            for m in self.text_embedding.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
