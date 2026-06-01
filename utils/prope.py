# MIT License
#
# Copyright (c) Authors of
# "Cameras as Relative Positional Encoding" https://arxiv.org/pdf/2507.10496
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from functools import partial
from typing import Callable, Optional, Tuple, List

import torch
import torch.nn.functional as F
import math

class PropeDotProductAttention(torch.nn.Module):
    """PRoPE attention with precomputed RoPE coefficients."""

    coeffs_x_0: torch.Tensor
    coeffs_x_1: torch.Tensor
    coeffs_y_0: torch.Tensor
    coeffs_y_1: torch.Tensor
    coeffs_t_0: torch.Tensor
    coeffs_t_1: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        patches_x: int,
        patches_y: int,
        image_width: int,
        image_height: int,
        Ks: torch.Tensor = None,
        freq_base: float = 100.0,
        freq_scale: float = 1.0,
        freq_base_tem: float = 10000.0,
        cameras: int = -1,
        prope_max_time: int = 2000,
        rope_scale_pattern: str = None,
        tem_dim_scale: int = 1
    ):
        super().__init__()
        self.head_dim = head_dim
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height
        self.freq_base_tem = freq_base_tem
        self.freq_base = freq_base

        if cameras != -1:   # has tem rope
            # Divide head_dim equally among: projmat | x-RoPE | y-RoPE | temporal-RoPE (4 parts)
            # head_dim=128 -> feat_dim=32; each part is 32, total 32*4=128 (all even)
            feat_dim = head_dim // 4
        self.feat_dim = feat_dim
        self.freq_scale = freq_scale
        self.max_frames = cameras
        self.prope_max_time = prope_max_time
        self.tem_dim_scale = tem_dim_scale
        self.rope_scale_pattern = rope_scale_pattern

        self.attn_scale = None

        coeffs_x: Tuple[torch.Tensor, torch.Tensor] = _rope_precompute_coeffs(
            torch.tile(torch.arange(patches_x), (patches_y,)),
            freq_base=freq_base,
            freq_scale=freq_scale,
            feat_dim=feat_dim,
        )
        coeffs_y: Tuple[torch.Tensor, torch.Tensor] = _rope_precompute_coeffs(
            torch.repeat_interleave(torch.arange(patches_y), patches_x),
            freq_base=freq_base,
            freq_scale=freq_scale,
            feat_dim=feat_dim,
        )

        if cameras != -1:
            coeffs_t: Tuple[torch.Tensor, torch.Tensor] = _rope_precompute_coeffs(
                torch.repeat_interleave(torch.arange(cameras), patches_x * patches_y),
                freq_base=freq_base_tem, freq_scale=freq_scale, feat_dim=feat_dim * self.tem_dim_scale,
            )
            self.register_buffer("coeffs_t_0", coeffs_t[0], persistent=False)
            self.register_buffer("coeffs_t_1", coeffs_t[1], persistent=False)

        # Do not save coeffs to checkpoint as `cameras` might change during testing.
        self.register_buffer("coeffs_x_0", coeffs_x[0], persistent=False)
        self.register_buffer("coeffs_x_1", coeffs_x[1], persistent=False)
        self.register_buffer("coeffs_y_0", coeffs_y[0], persistent=False)
        self.register_buffer("coeffs_y_1", coeffs_y[1], persistent=False)

    # override load_state_dict to not load coeffs if they exist (for backward compatibility)
    def load_state_dict(self, state_dict, strict=True):
        # remove coeffs from state_dict
        state_dict.pop("coeffs_x_0", None)
        state_dict.pop("coeffs_x_1", None)
        state_dict.pop("coeffs_y_0", None)
        state_dict.pop("coeffs_y_1", None)
        if 'coeffs_t_0' in state_dict:
            state_dict.pop("coeffs_t_0", None)
            state_dict.pop("coeffs_t_1", None)
        super().load_state_dict(state_dict, strict)

    def forward(
        self,
        q: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
        k: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
        v: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
        viewmats: torch.Tensor,  # (batch, cameras, 4, 4)
        Ks: Optional[torch.Tensor],  # (batch, cameras, 3, 3)
        **kwargs,
    ) -> torch.Tensor:
        Ks = torch.tensor(self.Ks, device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0).repeat(viewmats.shape[0], viewmats.shape[1], 1, 1)
        return prope_dot_product_attention(
            q,
            k,
            v,
            viewmats=viewmats,
            Ks=Ks,
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=self.image_width,
            image_height=self.image_height,
            coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
            coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
            **kwargs,
        )

    def _precompute_and_cache_apply_fns(
        self, viewmats: torch.Tensor, Ks: Optional[torch.Tensor] = None
    ):
        (batch, cameras, _, _) = viewmats.shape
        assert viewmats.shape == (batch, cameras, 4, 4)
        assert Ks is None or Ks.shape == (batch, cameras, 3, 3)
        self.cameras = cameras

        if len(self.Ks.shape) != len(viewmats.shape):
            Ks = self.Ks.unsqueeze(0).unsqueeze(0).repeat(viewmats.shape[0], viewmats.shape[1], 1, 1)

        self.apply_fn_q, self.apply_fn_kv, self.apply_fn_o = _prepare_apply_fns(
            head_dim=self.head_dim,
            viewmats=viewmats,
            Ks=Ks.type_as(viewmats).to(viewmats) if Ks is not None else None,
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=self.image_width,
            image_height=self.image_height,
            coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
            coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
        )

    def _precompute_and_cache_apply_fns_with_tem_rope(
        self, viewmats: torch.Tensor, Ks: Optional[torch.Tensor] = None,
        time_ids: int = 0, pre_rope: bool = True,
        tem_rope_scaling_factor: float = 1.0, training: bool = False,
    ):
        (batch, cameras, _, _) = viewmats.shape
        assert viewmats.shape == (batch, cameras, 4, 4)
        assert Ks is None or Ks.shape == (3, 3) or Ks.shape == (batch, cameras, 3, 3)
        self.cameras = cameras
        if Ks is not None and len(Ks.shape) == 2:
            Ks = Ks.unsqueeze(0).unsqueeze(0).repeat(batch, cameras, 1, 1)

        if pre_rope:
            cur_time_max = time_ids + cameras
        else:
            cur_time_max = cameras

        feat_dim = self.feat_dim * self.tem_dim_scale
        freq_base_tem = self.freq_base_tem
        freq_scale = self.freq_scale
        coeffs_t = None
        if cur_time_max > self.max_frames:
            time_indices = torch.repeat_interleave(torch.arange(cur_time_max, device=viewmats.device), self.patches_x * self.patches_y)
            coeffs_t: Tuple[torch.Tensor, torch.Tensor] = _rope_precompute_coeffs(time_indices, freq_base=freq_base_tem, freq_scale=freq_scale, feat_dim=feat_dim)

        if coeffs_t is None:
            coeffs_t = (self.coeffs_t_0, self.coeffs_t_1)

        start = time_ids * (self.patches_x * self.patches_y) if pre_rope else 0
        end = cur_time_max * (self.patches_x * self.patches_y)
        if training:
            coeffs_t_0, coeffs_t_1 = coeffs_t[0][:, :, start:end], coeffs_t[1][:, :, start:end]
        else:
            coeffs_t_0 = coeffs_t[0][:, :, start:end].type_as(self.coeffs_t_0)
            coeffs_t_1 = coeffs_t[1][:, :, start:end].type_as(self.coeffs_t_0)

        if time_ids == 0 or pre_rope:    # cache rope embedding
            self.apply_fn_q, self.apply_fn_k, self.apply_fn_v, self.apply_fn_o = _prepare_apply_fns_with_tem_rope_v3(
                head_dim=self.head_dim,
                viewmats=viewmats,
                Ks=Ks.type_as(viewmats).to(viewmats) if Ks is not None else None,
                patches_x=self.patches_x,
                patches_y=self.patches_y,
                image_width=self.image_width,
                image_height=self.image_height,
                coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
                coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
                coeffs_t=(coeffs_t_0, coeffs_t_1),
                tem_dim_scale=self.tem_dim_scale,
            )
        elif not pre_rope:
            _, self.apply_fn_k, self.apply_fn_v, _, = _prepare_apply_fns_with_tem_rope_v3(
                head_dim=self.head_dim,
                viewmats=viewmats,
                Ks=Ks.type_as(viewmats).to(viewmats) if Ks is not None else None,
                patches_x=self.patches_x,
                patches_y=self.patches_y,
                image_width=self.image_width,
                image_height=self.image_height,
                coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
                coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
                coeffs_t=(coeffs_t_0, coeffs_t_1),
                tem_dim_scale=self.tem_dim_scale,
            )
            self.apply_fn_q, _, _, self.apply_fn_o = _prepare_apply_fns_with_tem_rope_v3(
                head_dim=self.head_dim,
                viewmats=viewmats[:, -4:],
                Ks=Ks.type_as(viewmats).to(viewmats)[:, -4:] if Ks is not None else None,
                patches_x=self.patches_x,
                patches_y=self.patches_y,
                image_width=self.image_width,
                image_height=self.image_height,
                coeffs_x=(self.coeffs_x_0, self.coeffs_x_1),
                coeffs_y=(self.coeffs_y_0, self.coeffs_y_1),
                coeffs_t=(coeffs_t_0[:, :, -4 * self.patches_x * self.patches_y:], coeffs_t_1[:, :, -4 * self.patches_x * self.patches_y:]),
                tem_dim_scale=self.tem_dim_scale,
            )

    def _apply_to_q(self, q: torch.Tensor) -> torch.Tensor:
        (batch, num_heads, seqlen, head_dim) = q.shape
        assert head_dim == self.head_dim
        assert q.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_q is not None
        return self.apply_fn_q(q)

    def _apply_to_kv(self, kv: torch.Tensor) -> torch.Tensor:
        (batch, num_heads, seqlen, head_dim) = kv.shape
        assert seqlen == self.cameras * self.patches_x * self.patches_y
        assert head_dim == self.head_dim
        assert kv.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_kv is not None
        return self.apply_fn_kv(kv)

    def _apply_to_qk_tem_rope(self, qk: torch.Tensor) -> torch.Tensor:
        (batch, num_heads, seqlen, head_dim) = qk.shape
        assert seqlen == self.cameras * self.patches_x * self.patches_y
        assert head_dim == self.head_dim
        assert qk.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_qk_tem_rope is not None
        return self.apply_fn_qk_tem_rope(qk)

    def _apply_to_k(self, k: torch.Tensor) -> torch.Tensor:
        (batch, num_heads, seqlen, head_dim) = k.shape
        assert head_dim == self.head_dim
        assert k.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_k is not None
        return self.apply_fn_k(k)

    def _apply_to_v(self, v: torch.Tensor) -> torch.Tensor:
        (batch, num_heads, seqlen, head_dim) = v.shape
        assert head_dim == self.head_dim
        assert v.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_v is not None
        return self.apply_fn_v(v)

    def _apply_to_o(self, o: torch.Tensor) -> torch.Tensor:
        (batch, num_heads, seqlen, head_dim) = o.shape
        assert head_dim == self.head_dim
        assert o.shape == (batch, num_heads, seqlen, head_dim)
        assert self.apply_fn_o is not None
        return self.apply_fn_o(o)

def prope_dot_product_attention(
    q: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
    k: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
    v: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
    *,
    viewmats: torch.Tensor,  # (batch, cameras, 4, 4)
    Ks: Optional[torch.Tensor],  # (batch, cameras, 3, 3)
    patches_x: int,
    patches_y: int,
    image_width: int,
    image_height: int,
    coeffs_x: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    coeffs_y: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
) -> torch.Tensor:
    (batch, num_heads, seqlen, head_dim) = q.shape
    cameras = viewmats.shape[1]
    assert q.shape == k.shape == v.shape
    assert viewmats.shape == (batch, cameras, 4, 4)
    assert Ks is None or Ks.shape == (batch, cameras, 3, 3)
    assert seqlen == cameras * patches_x * patches_y

    apply_fn_q, apply_fn_kv, apply_fn_o = _prepare_apply_fns(
        head_dim=head_dim,
        viewmats=viewmats,
        Ks=Ks,
        patches_x=patches_x,
        patches_y=patches_y,
        image_width=image_width,
        image_height=image_height,
        coeffs_x=coeffs_x,
        coeffs_y=coeffs_y,
    )

    out = F.scaled_dot_product_attention(
        query=apply_fn_q(q),
        key=apply_fn_kv(k),
        value=apply_fn_kv(v),
        **kwargs,
    )
    out = apply_fn_o(out)
    assert out.shape == (batch, num_heads, seqlen, head_dim)
    return out

def _prepare_apply_fns_with_tem_rope(
    head_dim: int,
    viewmats: torch.Tensor,
    Ks: Optional[torch.Tensor],
    patches_x: int,
    patches_y: int,
    image_width: int,
    image_height: int,
    coeffs_x: Optional[torch.Tensor] = None,
    coeffs_y: Optional[torch.Tensor] = None,
    coeffs_t: Optional[torch.Tensor] = None,
    time_ids: Optional[torch.Tensor] = None,
) -> Tuple[Callable, Callable, Callable]:

    device = viewmats.device
    (batch, cameras, _, _) = viewmats.shape

    if Ks is not None:
        Ks_norm = torch.zeros_like(Ks)
        Ks_norm[..., 0, 0] = Ks[..., 0, 0] / image_width
        Ks_norm[..., 1, 1] = Ks[..., 1, 1] / image_height
        Ks_norm[..., 0, 2] = Ks[..., 0, 2] / image_width - 0.5
        Ks_norm[..., 1, 2] = Ks[..., 1, 2] / image_height - 0.5
        Ks_norm[..., 2, 2] = 1.0
        del Ks

        P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks_norm), viewmats)
        P_T = P.transpose(-1, -2)
        P_inv = torch.einsum(
            "...ij,...jk->...ik",
            _invert_SE3(viewmats),
            _lift_K(_invert_K(Ks_norm)),
        )

    else:
        P = viewmats
        P_T = P.transpose(-1, -2)
        P_inv = _invert_SE3(viewmats)

    assert P.shape == P_inv.shape == (batch, cameras, 4, 4)

    feat_dim_part = head_dim // 4

    if coeffs_x is None:
        coeffs_x = _rope_precompute_coeffs(
            torch.tile(torch.arange(patches_x, device=device), (patches_y * cameras,)),
            freq_base=100.0, freq_scale=1.0, feat_dim=feat_dim_part,
        )
    if coeffs_y is None:
        coeffs_y = _rope_precompute_coeffs(
            torch.tile(torch.repeat_interleave(torch.arange(patches_y, device=device), patches_x), (cameras,)),
            freq_base=100.0, freq_scale=1.0, feat_dim=feat_dim_part,
        )

    if coeffs_t is None:
        coeffs_t = _rope_precompute_coeffs(
            torch.repeat_interleave(torch.arange(cameras, device=device), patches_x * patches_y),
            freq_base=10000.0, freq_scale=1.0, feat_dim=feat_dim_part,
        )

    transforms_q = [
        (partial(_apply_tiled_projmat, matrix=P_T), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_t), feat_dim_part),
    ]
    transforms_kv = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_t), feat_dim_part),
    ]
    transforms_o = [
        (partial(_apply_tiled_projmat, matrix=P), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x, inverse=True), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y, inverse=True), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_t, inverse=True), feat_dim_part),
    ]

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_kv = partial(_apply_block_diagonal, func_size_pairs=transforms_kv)
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)

    return apply_fn_q, apply_fn_kv, apply_fn_o

def _prepare_apply_fns_with_tem_rope_v3(
    head_dim: int,
    viewmats: torch.Tensor,
    Ks: Optional[torch.Tensor],
    patches_x: int,
    patches_y: int,
    image_width: int,
    image_height: int,
    coeffs_x: Optional[torch.Tensor] = None,
    coeffs_y: Optional[torch.Tensor] = None,
    coeffs_t: Optional[torch.Tensor] = None,
    time_ids: Optional[torch.Tensor] = None,
    tem_dim_scale: int = 1,
) -> Tuple[Callable, Callable, Callable, Callable]:
    device = viewmats.device
    (batch, cameras, _, _) = viewmats.shape

    if Ks is not None:
        Ks_norm = torch.zeros_like(Ks)
        Ks_norm[..., 0, 0] = Ks[..., 0, 0] / image_width
        Ks_norm[..., 1, 1] = Ks[..., 1, 1] / image_height
        Ks_norm[..., 0, 2] = Ks[..., 0, 2] / image_width - 0.5
        Ks_norm[..., 1, 2] = Ks[..., 1, 2] / image_height - 0.5
        Ks_norm[..., 2, 2] = 1.0
        del Ks
        P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks_norm), viewmats)
        P_T = P.transpose(-1, -2)
        P_inv = torch.einsum("...ij,...jk->...ik", _invert_SE3(viewmats), _lift_K(_invert_K(Ks_norm)))
    else:
        P = viewmats
        P_T = P.transpose(-1, -2)
        P_inv = _invert_SE3(viewmats)

    assert P.shape == P_inv.shape == (batch, cameras, 4, 4)
    # Divide head_dim into 4 equal even parts: projmat | x-RoPE | y-RoPE | temporal-RoPE
    feat_dim_part = head_dim // 4

    def identity_func(x): return x

    if coeffs_x is None:
        coeffs_x = _rope_precompute_coeffs(
            torch.tile(torch.arange(patches_x, device=device), (patches_y * cameras,)),
            freq_base=100.0, freq_scale=1.0, feat_dim=feat_dim_part,
        )
    if coeffs_y is None:
        coeffs_y = _rope_precompute_coeffs(
            torch.tile(torch.repeat_interleave(torch.arange(patches_y, device=device), patches_x), (cameras,)),
            freq_base=100.0, freq_scale=1.0, feat_dim=feat_dim_part,
        )

    if coeffs_t is None:
        coeffs_t = _rope_precompute_coeffs(
            torch.repeat_interleave(torch.arange(cameras, device=device), patches_x * patches_y),
            freq_base=10000.0, freq_scale=1.0, feat_dim=feat_dim_part * tem_dim_scale,
        )
    qk_temporal_transform = (partial(_rope_apply_coeffs, coeffs=coeffs_t), feat_dim_part * tem_dim_scale)

    transforms_q = [
        (partial(_apply_tiled_projmat, matrix=P_T), head_dim - feat_dim_part*(tem_dim_scale+2)),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), feat_dim_part),
        qk_temporal_transform,
    ]

    transforms_k = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim - feat_dim_part*(tem_dim_scale+2)),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), feat_dim_part),
        qk_temporal_transform,
    ]

    transforms_v = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim - feat_dim_part*(tem_dim_scale+2)),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), feat_dim_part),
        (identity_func, feat_dim_part * tem_dim_scale),
    ]

    transforms_o = [
        (partial(_apply_tiled_projmat, matrix=P), head_dim - feat_dim_part*(tem_dim_scale+2)),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x, inverse=True), feat_dim_part),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y, inverse=True), feat_dim_part),
        (identity_func, feat_dim_part * tem_dim_scale),
    ]

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_k = partial(_apply_block_diagonal, func_size_pairs=transforms_k)
    apply_fn_v = partial(_apply_block_diagonal, func_size_pairs=transforms_v)
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)

    return apply_fn_q, apply_fn_k, apply_fn_v, apply_fn_o

def _prepare_apply_fns(
    head_dim: int,
    viewmats: torch.Tensor,
    Ks: Optional[torch.Tensor],
    patches_x: int,
    patches_y: int,
    image_width: int,
    image_height: int,
    coeffs_x: Optional[torch.Tensor] = None,
    coeffs_y: Optional[torch.Tensor] = None,
) -> Tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    device = viewmats.device
    (batch, cameras, _, _) = viewmats.shape

    if Ks is not None:
        Ks_norm = torch.zeros_like(Ks)
        Ks_norm[..., 0, 0] = Ks[..., 0, 0] / image_width
        Ks_norm[..., 1, 1] = Ks[..., 1, 1] / image_height
        Ks_norm[..., 0, 2] = Ks[..., 0, 2] / image_width - 0.5
        Ks_norm[..., 1, 2] = Ks[..., 1, 2] / image_height - 0.5
        Ks_norm[..., 2, 2] = 1.0
        del Ks

        P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks_norm), viewmats)
        P_T = P.transpose(-1, -2)
        P_inv = torch.einsum(
            "...ij,...jk->...ik",
            _invert_SE3(viewmats),
            _lift_K(_invert_K(Ks_norm)),
        )

    else:
        P = viewmats
        P_T = P.transpose(-1, -2)
        P_inv = _invert_SE3(viewmats)

    assert P.shape == P_inv.shape == (batch, cameras, 4, 4)

    if coeffs_x is None:
        coeffs_x = _rope_precompute_coeffs(
            torch.tile(torch.arange(patches_x, device=device), (patches_y * cameras,)),
            freq_base=100.0,
            freq_scale=1.0,
            feat_dim=head_dim // 4,
        )
    if coeffs_y is None:
        coeffs_y = _rope_precompute_coeffs(
            torch.tile(
                torch.repeat_interleave(
                    torch.arange(patches_y, device=device), patches_x
                ),
                (cameras,),
            ),
            freq_base=100.0,
            freq_scale=1.0,
            feat_dim=head_dim // 4,
        )

    assert head_dim % 4 == 0
    transforms_q = [
        (partial(_apply_tiled_projmat, matrix=P_T), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 4),
    ]
    transforms_kv = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 4),
    ]
    transforms_o = [
        (partial(_apply_tiled_projmat, matrix=P), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x, inverse=True), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y, inverse=True), head_dim // 4),
    ]

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_kv = partial(_apply_block_diagonal, func_size_pairs=transforms_kv)
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)
    return apply_fn_q, apply_fn_kv, apply_fn_o

def _apply_tiled_projmat(
    feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    matrix: torch.Tensor,  # (batch, cameras, D, D)
) -> torch.Tensor:
    (batch, num_heads, seqlen, feat_dim) = feats.shape
    cameras = matrix.shape[1]
    assert seqlen >= cameras and seqlen % cameras == 0
    D = matrix.shape[-1]
    assert matrix.shape == (batch, cameras, D, D)
    assert feat_dim % D == 0
    return torch.einsum(
        "bcij,bncpkj->bncpki",
        matrix.to(dtype=feats.dtype),
        feats.reshape((batch, num_heads, cameras, -1, feat_dim // D, D)),
    ).reshape(feats.shape)


def _rope_precompute_coeffs(
    positions: torch.Tensor,  # (seqlen,)
    freq_base: float,
    freq_scale: float,
    feat_dim: int,
    scaled_positions: torch.Tensor = None,  # (seqlen,)
    scale_dim: int = None,
    gamma: torch.Tensor = None,  # (seqlen,)
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert len(positions.shape) == 1
    assert feat_dim % 2 == 0
    num_freqs = feat_dim // 2
    freqs = freq_scale * (
        freq_base
        ** (
            -torch.arange(num_freqs, device=positions.device)[None, None, None, :]
            / num_freqs
        )
    )

    if scaled_positions is not None and scale_dim is not None:
        angles = torch.cat([positions[None, None, :, None].repeat(1,1,1,num_freqs-scale_dim), \
                           scaled_positions[None, None, :, None].repeat(1,1,1,scale_dim)], dim=-1) * freqs
    elif gamma is not None:
        base_angles = (positions[None, None, :1, None] - 1) * freqs * gamma
        positions = positions - min(positions) + 1
        delta_angles = positions[None, None, :, None] * freqs
        angles = base_angles + delta_angles
    else:
        angles = positions[None, None, :, None] * freqs

    assert angles.shape == (1, 1, positions.shape[0], num_freqs)
    return torch.cos(angles), torch.sin(angles)

def _rope_precompute_coeffs_dynamic_ntk(positions, freq_base, freq_scale, feat_dim,
                             max_train_len, current_len):
    num_freqs = feat_dim // 2

    if current_len <= max_train_len:
        effective_base = freq_base
    else:
        ratio = current_len / max_train_len
        effective_base = freq_base * (ratio ** (feat_dim / (feat_dim - 2)))

    inv_freq = freq_scale * effective_base ** (
        -torch.arange(0, num_freqs, device=positions.device)[None, None, None, :] / num_freqs
    )
    angles = positions[None, None, :, None] * inv_freq
    return torch.cos(angles), torch.sin(angles)

def _rope_precompute_coeffs_yarn(
    positions: torch.Tensor,
    freq_base: float,
    freq_scale: float,
    feat_dim: int,
    scaling_factor: float,
    original_max_position: int = 2048,
    alpha: float = 1.0,
    beta: float = 32.0,
    delta: float = None,
    red_ratio: float = 0.2,
    ntk_by_parts: bool = False,
    redundancy_ratio: float = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:

    num_freqs = feat_dim // 2
    inv_freq = freq_base ** (
        -torch.arange(0, num_freqs, device=positions.device, dtype=torch.float32)
        / num_freqs
    )

    wavelengths = 2 * torch.pi / inv_freq
    ratios = original_max_position / wavelengths

    if delta is not None:
        ada_alpha = alpha*(1 + delta * positions.max().item() / 211)
        gamma = torch.clamp((ratios - ada_alpha) / (beta - ada_alpha), 0.0, 1.0)
    elif redundancy_ratio is not None:
        ada_beta = beta * (1 + red_ratio * (redundancy_ratio-0.5))
        gamma = torch.clamp((ratios - alpha) / (ada_beta - alpha), 0.0, 1.0)
    else:
        gamma = torch.clamp((ratios - alpha) / (beta - alpha), 0.0, 1.0)

    inv_freq_interpolated = inv_freq / scaling_factor
    inv_freq_yarn = (1 - gamma) * inv_freq_interpolated + gamma * inv_freq

    freqs = freq_scale * inv_freq_yarn[None, None, None, :]
    angles = positions[None, None, :, None] * freqs

    attn_scale = 0.1 * math.log(scaling_factor) + 1.0

    assert angles.shape == (1, 1, positions.shape[0], num_freqs)
    if ntk_by_parts:
        return (torch.cos(angles), torch.sin(angles)), (1-gamma)/scaling_factor + gamma
    else:
        return (torch.cos(angles), torch.sin(angles)), attn_scale


def _rope_apply_coeffs(
    feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    coeffs: Tuple[torch.Tensor, torch.Tensor],
    inverse: bool = False,
) -> torch.Tensor:
    cos, sin = coeffs
    cos = cos.to(dtype=feats.dtype)
    sin = sin.to(dtype=feats.dtype)
    if cos.shape[2] != feats.shape[2]:
        n_repeats = feats.shape[2] // cos.shape[2]
        cos = cos.repeat(1, 1, n_repeats, 1)
        sin = sin.repeat(1, 1, n_repeats, 1)
    assert len(feats.shape) == len(cos.shape) == len(sin.shape) == 4
    assert cos.shape[-1] == sin.shape[-1] == feats.shape[-1] // 2
    x_in = feats[..., : feats.shape[-1] // 2]
    y_in = feats[..., feats.shape[-1] // 2 :]
    return torch.cat(
        (
            [cos * x_in + sin * y_in, -sin * x_in + cos * y_in]
            if not inverse
            else [cos * x_in - sin * y_in, sin * x_in + cos * y_in]
        ),
        dim=-1,
    )

def _apply_block_diagonal(
    feats: torch.Tensor,  # (..., dim)
    func_size_pairs: List[Tuple[Callable[[torch.Tensor], torch.Tensor], int]],
) -> torch.Tensor:
    funcs, block_sizes = zip(*func_size_pairs)
    assert feats.shape[-1] == sum(block_sizes)
    x_blocks = torch.split(feats, block_sizes, dim=-1)
    out = torch.cat(
        [f(x_block) for f, x_block in zip(funcs, x_blocks)],
        dim=-1,
    )
    assert out.shape == feats.shape, "Input/output shapes should match."
    return out


def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms, device=transforms.device, dtype=transforms.dtype)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_K(Ks: torch.Tensor) -> torch.Tensor:
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros(Ks.shape[:-2] + (4, 4), device=Ks.device, dtype=Ks.dtype)
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    return out

def _invert_K(Ks: torch.Tensor) -> torch.Tensor:
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros_like(Ks, device=Ks.device, dtype=Ks.dtype)
    out[..., 0, 0] = 1.0 / Ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / Ks[..., 1, 1]
    out[..., 0, 2] = -Ks[..., 0, 2] / Ks[..., 0, 0]
    out[..., 1, 2] = -Ks[..., 1, 2] / Ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out


def rescale_rope_by_scale(
    n: int,
    L: int,
    W_right: Optional[int] = None,
    scale = None,
    is_history = False
) -> torch.Tensor:

    if W_right is None:
        W_right = 0

    cur_assigned_max_time = min(n, L)
    count = n - W_right
    budget = cur_assigned_max_time - W_right - 1

    t = torch.linspace(0, 1, count)
    scale = torch.cat([torch.zeros_like(scale[:1], device=scale.device, dtype=scale.dtype), scale])
    left_mapped = torch.cumsum(scale, dim=0) * budget
    right_mapped = torch.arange(W_right, dtype=torch.float32, device=left_mapped.device) + (cur_assigned_max_time - W_right)

    result = torch.cat([left_mapped, right_mapped])
    result = torch.clamp(result, 0, L - 1)
    return result


def rescale_rope_sin_dir_power(
    n: int,
    L: int,
    W_right: Optional[int] = None,
    smooth_transition: int = 0,
    alpha: float = None,
    **kwargs,
) -> torch.Tensor:
    if n <= L:
        return torch.arange(n, dtype=torch.float32)

    assert W_right is not None, "W_left and W_right must be denoted"

    count = n  - W_right
    budget = L - W_right - 1

    t = torch.linspace(0, 1, count)
    if alpha is None:
        compression_ratio = n / L
        alpha = 1.0 + torch.log(torch.tensor(max(compression_ratio, 1.01))) * 0.5

    left_mapped = torch.pow(t, alpha) * budget
    right_mapped = torch.arange(W_right, dtype=torch.float32) + (L - W_right)

    result = torch.cat([left_mapped, right_mapped])
    result = torch.clamp(result, 0, L - 1)
    return result

def rescale_rope(
    n: int,
    L: int,
    W_left: Optional[int] = None,
    W_right: Optional[int] = None,
    smooth_transition: int = 0,
    **kwargs,
) -> torch.Tensor:
    if n <= L:
        return torch.arange(n, dtype=torch.float32)

    if W_left is None:
        W_left = L // 4
    if W_right is None:
        W_right = L // 4

    middle_count = n - W_left - W_right
    middle_budget = L - W_left - W_right

    if middle_count <= 0 or middle_budget <= 0:
        return torch.linspace(0, L - 1, n)

    left_mapped = torch.arange(W_left, dtype=torch.float32)

    t = torch.linspace(0, 1, middle_count)
    middle_mapped = _compress_power(t, n=n, L=L, W_left=W_left, W_right=W_right, **kwargs) * middle_budget + W_left

    right_mapped = torch.arange(W_right, dtype=torch.float32) + (L - W_right)

    result = torch.cat([left_mapped, middle_mapped, right_mapped])

    result = torch.maximum(result[0], torch.cummax(result, dim=0)[0])
    result = torch.clamp(result, 0, L - 1)
    return result


def _smooth_boundary(result, boundary_idx, T):
    total = len(result)
    start = max(0, boundary_idx - T)
    end = min(total, boundary_idx + T)

    original_spacing = result[1:] - result[:-1]

    for i in range(start, min(end - 1, total - 1)):
        local_t = (i - start) / (end - 1 - start)
        blend = 0.5 * (1 - torch.cos(torch.tensor(3.14159265359 * local_t)))
        target_spacing = (1 - blend) * original_spacing[i] + blend * 1.0
        result[i + 1] = result[i] + target_spacing

    return result


def _compress_power(t, alpha=None, **kw):
    if alpha is None:
        n, L = kw.get("n", 100), kw.get("L", 50)
        compression_ratio = n / L
        alpha = 1.0 + torch.log(torch.tensor(max(compression_ratio, 1.01))) * 0.5

    mask_first_half = t <= 0.5
    mask_second_half = t > 0.5

    result = torch.zeros_like(t)

    if mask_first_half.any():
        t_first = t[mask_first_half] * 2
        result[mask_first_half] = torch.pow(t_first, alpha) * 0.5

    if mask_second_half.any():
        t_second = (t[mask_second_half] - 0.5) * 2
        result[mask_second_half] = 0.5 + (1 - torch.pow(1 - t_second, alpha)) * 0.5

    return result
