from tqdm import tqdm
from typing import List, Optional
import torch

from wan.utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas, retrieve_timesteps
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
class WorldMemCausalDiffusionInferencePipeline(torch.nn.Module):
    """Block-by-block causal inference for WorldMem (action + PRoPE, no text).

    Key differences vs. CausalDiffusionInferencePipeline:
      * No text encoder; conditioning comes from per-frame actions + viewmats.
      * CFG is batched into a single KV cache with batch_size = 2 * B; cond
        and uncond are stacked along dim 0 and chunked back after each forward.
      * PRoPE is precomputed PER BLOCK (with the block's viewmats slice and
        absolute `time_ids=blk_start`). The cache stores PRoPE-rotated K/V,
        so subsequent blocks attend against features in their correct
        rotated frames (relative-position attention falls out naturally).

    KV-cache schedule for one inference call:
      1. PREFIX:    forward each fully-clean block at timestep=0 to write its
                    PRoPE-rotated K/V to the cache.
      2. DENOISE:   for each remaining block, run `sampling_steps` of UniPC,
                    each step a forward with kv_cache + PRoPE for that block.
                    Frames already pinned clean (partial-prefix case) keep
                    timestep=0 within the block.
      3. COMMIT:    after each block converges, re-forward at timestep=0 with
                    the now-clean latents to overwrite that block's cache slot.
    """

    def __init__(self, args, device, generator=None, vae=None):
        super().__init__()
        self.args = args
        self.device = device

        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True
        ) if generator is None else generator
        self.vae = WanVAEWrapper() if vae is None else vae

        self.num_train_timesteps = args.num_train_timestep
        self.sampling_steps = 50
        self.sample_solver = 'unipc'
        self.shift = args.timestep_shift

        self.num_transformer_blocks = len(self.generator.model.blocks)
        # frame_seq_length = patches_y * patches_x for WAN patch_size=(1,2,2)
        latent_h = args.image_or_video_shape[3]
        latent_w = args.image_or_video_shape[4]
        self.frame_seq_length = (latent_h // 2) * (latent_w // 2)

        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.local_attn_size = self.generator.model.local_attn_size

        # Setup PRoPE (mirrors CausalDiffusion._initialize_models).
        model_kwargs = getattr(args, "model_kwargs", {})
        if model_kwargs.get("use_action_encoder", False):
            num_frames = args.image_or_video_shape[1]
            patches_y = latent_h // 2
            patches_x = latent_w // 2
            self.generator.model.setup_prope(
                patches_x=patches_x,
                patches_y=patches_y,
                image_width=latent_w,
                image_height=latent_h,
                cameras=num_frames,
                prope_max_time=getattr(args, "prope_max_time", 60),
                rope_scale_pattern=getattr(args, "rope_scale_pattern", "rope"),
            )

        self.kv_cache = None
        self.crossattn_cache = None

    # ─── Cache lifecycle ─────────────────────────────────────────────────────
    def _initialize_kv_cache(self, batch_size, dtype, device, num_total_frames):
        self.kv_cache = None
        torch.cuda.empty_cache()
        kv_cache = []
        if self.local_attn_size != -1:
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            kv_cache_size = num_total_frames * self.frame_seq_length

        # Extend max_attention_size so attention reads the full cache range.
        if self.local_attn_size == -1:
            for module in self.generator.model.modules():
                if hasattr(module, 'max_attention_size'):
                    module.max_attention_size = kv_cache_size

        head_dim = self.generator.model.dim // self.generator.model.num_heads
        num_heads = self.generator.model.num_heads
        use_ltm = getattr(self.generator.model, "use_ltm_attn", False)
        for _ in range(self.num_transformer_blocks):
            entry = {
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
            }
            if use_ltm:
                # LTM: untiled k/v + incremental tiled/compressed KV (per block).
                # entry["num_frames"] = 0
                entry["k"] = None
                entry["v"] = None
                entry["k_tiled"] = None
                entry["v_tiled"] = None
                entry["k_compress"] = None
                entry["v_compress"] = None
                entry["variable_block_sizes"] = None
            else:
                entry["k"] = torch.zeros(
                    [batch_size, kv_cache_size, num_heads, head_dim], dtype=dtype, device=device)
                entry["v"] = torch.zeros(
                    [batch_size, kv_cache_size, num_heads, head_dim], dtype=dtype, device=device)
            kv_cache.append(entry)
        self.kv_cache = kv_cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        # Cross-attention is disabled for WorldMem (no text); allocate stubs
        # so the model's block forward can still index `crossattn_cache[i]`
        # without surprises.
        crossattn_cache = []
        head_dim = self.generator.model.dim // self.generator.model.num_heads
        num_heads = self.generator.model.num_heads
        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, num_heads, head_dim],
                                dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, num_heads, head_dim],
                                dtype=dtype, device=device),
                "is_init": False,
            })
        self.crossattn_cache = crossattn_cache

    def _init_scheduler(self, device):
        if self.sample_solver == 'unipc':
            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1, use_dynamic_shifting=False)
            scheduler.set_timesteps(self.sampling_steps, device=device, shift=self.shift)
        elif self.sample_solver == 'dpm++':
            scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1, use_dynamic_shifting=False)
            sigmas = get_sampling_sigmas(self.sampling_steps, self.shift)
            _, _ = retrieve_timesteps(scheduler, device=device, sigmas=sigmas)
        else:
            raise NotImplementedError(self.sample_solver)
        return scheduler

    # ─── Inference ───────────────────────────────────────────────────────────
    def _precompute_prope_for_block(self, viewmats_in, blk_start_frame, num_frame_per_block):
        """Call PRoPE precompute once for this block's viewmats slice.

        Must be invoked before any `_forward_block(..., blk_start_frame)` call
        that targets the same block. Reused across all denoising steps within
        the block (viewmats don't change per step) and the clean-commit pass.
        """
        viewmats_blk = viewmats_in[:, blk_start_frame:blk_start_frame + num_frame_per_block]
        self.generator.model.precompute_prope(
            viewmats_blk,
            time_ids=blk_start_frame,
            pre_rope=True,
        )
        return viewmats_blk

    def _forward_block(self, blk_latents, blk_timestep, viewmats_blk,
                       full_action_emb, blk_start_frame, kv_batch, use_cfg,
                       write_cache=True):
        """Run a single forward for one block, assuming PRoPE has already been
        precomputed for this block (via `_precompute_prope_for_block`).

        blk_latents:        (kv_batch, num_frame_per_block, C, H, W)
        blk_timestep:       (kv_batch, num_frame_per_block)
        viewmats_blk:       (kv_batch, num_frame_per_block, 4, 4)
        full_action_emb:    (kv_batch, T_total, C, 1, 1) or None
        write_cache:        if False, k/v are read-only (denoising steps).
                            True for prefix / clean commit forwards (t=0).
        """
        num_frame_per_block = blk_latents.shape[1]
        for cache in self.kv_cache:
            cache["write_cache"] = write_cache
        # Build a per-block conditional_dict: action_emb slice + block viewmats.
        # (We omit "actions" so WanDiffusionWrapper takes the "action_emb" path.)
        conditional_dict = {"viewmats": viewmats_blk}
        if full_action_emb is not None:
            conditional_dict["action_emb"] = full_action_emb[
                :, blk_start_frame:blk_start_frame + num_frame_per_block]

        flow_both, _ = self.generator(
            noisy_image_or_video=blk_latents,
            conditional_dict=conditional_dict,
            timestep=blk_timestep,
            kv_cache=self.kv_cache,
            crossattn_cache=self.crossattn_cache,
            current_start=blk_start_frame * self.frame_seq_length,
            cache_start=blk_start_frame * self.frame_seq_length,
        )
        return flow_both

    def inference(
        self,
        noise: torch.Tensor,              # (B, T, C, H, W) pure noise
        actions: torch.Tensor,            # (B, T_vid, action_dim)
        viewmats: torch.Tensor,           # (B, T, 4, 4)
        initial_latent: torch.Tensor,     # (B, T, C, H, W) — clean latent for frames [:n_cond]
        num_condition_frames: int = 1,
        guidance_scale: float = 3.0,
        sampling_steps: int = 50,
        return_latents: bool = True,
        skip_vae_decode: bool = False,
    ):
        """Block-by-block causal inference for WorldMem."""
        if sampling_steps is not None:
            self.sampling_steps = sampling_steps

        B, T, C, H, W = noise.shape
        device = noise.device
        dtype = noise.dtype
        num_frame_per_block = self.num_frame_per_block
        n_cond = int(num_condition_frames)
        assert 1 <= n_cond < T
        use_cfg = guidance_scale > 1.0
        kv_batch = 2 * B if use_cfg else B

        # ─── Build cond / uncond (batched along dim 0) ───────────────────────
        if use_cfg:
            actions_in = torch.cat([actions, torch.zeros_like(actions)], dim=0)
            viewmats_in = torch.cat([viewmats, viewmats], dim=0)
        else:
            actions_in = actions
            viewmats_in = viewmats

        # Pre-encode the full action embedding once (B, T, C, 1, 1). The block
        # forwards pass a per-block slice via conditional_dict["action_emb"],
        # bypassing the action encoder's "first-frame is special" packing rule
        # which only holds when the slice starts at frame 0.
        if getattr(self.generator, "use_action_encoder", False):
            with torch.no_grad():
                full_action_emb = self.generator.action_encoder(
                    actions_in.to(dtype))   # (kv_batch, T, C, 1, 1)
        else:
            full_action_emb = None

        # ─── Allocate KV/crossattn caches sized for kv_batch ─────────────────
        self._initialize_kv_cache(kv_batch, dtype=dtype, device=device, num_total_frames=T)
        # self._initialize_crossattn_cache(kv_batch, dtype=dtype, device=device)

        # ─── Output buffer (B-batch, not kv_batch) ───────────────────────────
        output = torch.zeros_like(noise)
        output[:, :n_cond] = initial_latent[:, :n_cond]

        # ─── Block layout ────────────────────────────────────────────────────
        # Fully-clean blocks at the front are committed once at t=0. The first
        # block that contains any noisy frames enters the denoise loop; if
        # n_cond is not block-aligned, that block's leading `partial_clean`
        # frames stay pinned to t=0 while the rest are denoised.
        cleaned_blocks = n_cond // num_frame_per_block
        partial_clean = n_cond % num_frame_per_block
        num_total_blocks = T // num_frame_per_block
        assert T % num_frame_per_block == 0, f"T={T} must be a multiple of num_frame_per_block={num_frame_per_block}"

        # Step 1 — commit fully-clean prefix blocks at t=0.
        # PRoPE precomputed once per block (viewmats are block-local).
        for blk_idx in range(cleaned_blocks):
            st = blk_idx * num_frame_per_block
            viewmats_blk = self._precompute_prope_for_block(
                viewmats_in, st, num_frame_per_block)
            blk_lat = initial_latent[:, st:st + num_frame_per_block]
            if use_cfg:
                blk_lat = torch.cat([blk_lat, blk_lat], dim=0)
            t0 = torch.zeros(kv_batch, num_frame_per_block, dtype=torch.float32, device=device)
            self._forward_block(blk_lat, t0, viewmats_blk,
                                full_action_emb, st, kv_batch, use_cfg)

        # Step 2 — denoise remaining blocks one at a time, then commit each.
        # PRoPE is precomputed ONCE per block at the top, reused across all
        # `sampling_steps` denoising forwards AND the clean-commit pass.
        first_noisy_block = cleaned_blocks
        for blk_idx in tqdm(range(first_noisy_block, num_total_blocks), desc="blocks"):
            st = blk_idx * num_frame_per_block
            ed = st + num_frame_per_block

            viewmats_blk = self._precompute_prope_for_block(
                viewmats_in, st, num_frame_per_block)

            # Initialise this block's latents.
            blk_lat = noise[:, st:ed].clone()
            local_partial_clean = partial_clean if blk_idx == cleaned_blocks else 0
            if local_partial_clean > 0:
                blk_lat[:, :local_partial_clean] = initial_latent[:, st:st + local_partial_clean]

            sched = self._init_scheduler(device)
            for step_idx, t in enumerate(sched.timesteps):
                # Per-frame timestep within this block.
                ts = torch.full((B, num_frame_per_block), float(t.item()),
                                dtype=torch.float32, device=device)
                if local_partial_clean > 0:
                    ts[:, :local_partial_clean] = 0.0

                if use_cfg:
                    blk_lat_in = torch.cat([blk_lat, blk_lat], dim=0)
                    ts_in = torch.cat([ts, ts], dim=0)
                else:
                    blk_lat_in = blk_lat
                    ts_in = ts

                flow_both = self._forward_block(
                    blk_lat_in, ts_in, viewmats_blk,
                    full_action_emb, st, kv_batch, use_cfg,
                    write_cache=False)

                if use_cfg:
                    flow_cond, flow_uncond = flow_both.chunk(2, dim=0)
                    flow_pred = flow_uncond + guidance_scale * (flow_cond - flow_uncond)
                else:
                    flow_pred = flow_both

                # Scheduler step on the noisy portion only.
                noisy_flow = flow_pred[:, local_partial_clean:]
                noisy_lat = blk_lat[:, local_partial_clean:]
                new_noisy = sched.step(noisy_flow, t, noisy_lat, return_dict=False)[0]
                blk_lat = blk_lat.clone()
                blk_lat[:, local_partial_clean:] = new_noisy

            output[:, st:ed] = blk_lat

            # Commit clean K/V for this block to cache (overwrites the last
            # denoise step's writes). Reuses the PRoPE precompute from above.
            blk_lat_clean = blk_lat
            if use_cfg:
                blk_lat_clean = torch.cat([blk_lat_clean, blk_lat_clean], dim=0)
            t0 = torch.zeros(kv_batch, num_frame_per_block, dtype=torch.float32, device=device)
            self._forward_block(blk_lat_clean, t0, viewmats_blk,
                                full_action_emb, st, kv_batch, use_cfg)

        # ─── Decode ──────────────────────────────────────────────────────────
        # When `skip_vae_decode=True`, return only the latent so the caller can
        # control where/when the VAE runs (used by the GPU/CPU offload path
        # that swaps generator and VAE in/out of GPU memory).
        if skip_vae_decode:
            if return_latents:
                return None, output
            return None

        video = self.vae.decode_to_pixel(output.to(dtype=dtype))
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output
        return video


class CausalDiffusionInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize scheduler
        self.num_train_timesteps = args.num_train_timestep
        self.sampling_steps = 50
        self.sample_solver = 'unipc'
        self.shift = args.timestep_shift

        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache_pos = None
        self.kv_cache_neg = None
        self.crossattn_cache_pos = None
        self.crossattn_cache_neg = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = args.independent_first_frame
        self.local_attn_size = self.generator.model.local_attn_size

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        start_frame_index: Optional[int] = 0,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            initial_latent (torch.Tensor): The initial latent tensor of shape
                (batch_size, num_input_frames, num_channels, height, width).
                If num_input_frames is 1, perform image to video.
                If num_input_frames is greater than 1, perform video extension.
            return_latents (bool): Whether to return the latents.
            start_frame_index (int): In long video generation, where does the current window start?
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_frames, num_channels, height, width). It is normalized to be in the range [0, 1].
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        elif self.independent_first_frame and initial_latent is None:
            # Using a [1, 4, 4, 4, 4, 4] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames
        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )
        unconditional_dict = self.text_encoder(
            text_prompts=[self.args.negative_prompt] * len(text_prompts)
        )

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Step 1: Initialize KV cache to all zeros
        required_cache_size = (
            num_output_frames * self.frame_seq_length
            if self.local_attn_size == -1
            else self.local_attn_size * self.frame_seq_length
        )
        need_reinit = (
            self.kv_cache_pos is None
            or self.kv_cache_pos[0]["k"].shape[1] < required_cache_size
        )
        if need_reinit:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device,
                num_total_frames=num_output_frames
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache_pos[block_index]["is_init"] = False
                self.crossattn_cache_neg[block_index]["is_init"] = False
            # reset kv cache
            for block_index in range(len(self.kv_cache_pos)):
                self.kv_cache_pos[block_index]["global_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache_pos[block_index]["local_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache_neg[block_index]["global_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache_neg[block_index]["local_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)

        # Step 2: Cache context feature
        current_start_frame = start_frame_index
        cache_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_pos,
                    crossattn_cache=self.crossattn_cache_pos,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=unconditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_neg,
                    crossattn_cache=self.crossattn_cache_neg,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                current_start_frame += 1
                cache_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for block_index in range(num_input_blocks):
                current_ref_latents = \
                    initial_latent[:, cache_start_frame:cache_start_frame + self.num_frame_per_block]
                output[:, cache_start_frame:cache_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_pos,
                    crossattn_cache=self.crossattn_cache_pos,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=unconditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_neg,
                    crossattn_cache=self.crossattn_cache_neg,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                current_start_frame += self.num_frame_per_block
                cache_start_frame += self.num_frame_per_block

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames

        for current_num_frames in all_num_frames:
            noisy_input = noise[
                :, cache_start_frame - num_input_frames:cache_start_frame + current_num_frames - num_input_frames]
            latents = noisy_input

            # Step 3.1: Spatial denoising loop
            sample_scheduler = self._initialize_sample_scheduler(noise)
            for step_idx, t in enumerate(tqdm(sample_scheduler.timesteps)):
                latent_model_input = latents
                timestep = t * torch.ones(
                    [batch_size, current_num_frames], device=noise.device, dtype=torch.float32
                )

                flow_pred_cond, _ = self.generator(
                    noisy_image_or_video=latent_model_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache_pos,
                    crossattn_cache=self.crossattn_cache_pos,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )

                flow_pred_uncond, _ = self.generator(
                    noisy_image_or_video=latent_model_input,
                    conditional_dict=unconditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache_neg,
                    crossattn_cache=self.crossattn_cache_neg,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )

                flow_pred = flow_pred_uncond + self.args.guidance_scale * (
                    flow_pred_cond - flow_pred_uncond)

                temp_x0 = sample_scheduler.step(
                    flow_pred,
                    t,
                    latents,
                    return_dict=False)[0]
                latents = temp_x0
                print(f"kv_cache['local_end_index']: {self.kv_cache_pos[0]['local_end_index']}")
                print(f"kv_cache['global_end_index']: {self.kv_cache_pos[0]['global_end_index']}")

            # Step 3.2: record the model's output
            output[:, cache_start_frame:cache_start_frame + current_num_frames] = latents

            # Step 3.3: rerun with timestep zero to update KV cache using clean context
            self.generator(
                noisy_image_or_video=latents,
                conditional_dict=conditional_dict,
                timestep=timestep * 0,
                kv_cache=self.kv_cache_pos,
                crossattn_cache=self.crossattn_cache_pos,
                current_start=current_start_frame * self.frame_seq_length,
                cache_start=cache_start_frame * self.frame_seq_length
            )
            self.generator(
                noisy_image_or_video=latents,
                conditional_dict=unconditional_dict,
                timestep=timestep * 0,
                kv_cache=self.kv_cache_neg,
                crossattn_cache=self.crossattn_cache_neg,
                current_start=current_start_frame * self.frame_seq_length,
                cache_start=cache_start_frame * self.frame_seq_length
            )

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames
            cache_start_frame += current_num_frames

        # Step 4: Decode the output
        video = self.vae.decode_to_pixel(output)
        video = (video * 0.5 + 0.5).clamp(0, 1)

        if return_latents:
            return video, output
        else:
            return video

    def _initialize_kv_cache(self, batch_size, dtype, device, num_total_frames=None):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache_pos = []
        kv_cache_neg = []
        if self.local_attn_size != -1:
            # Sliding window: cache size equals the window size
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        elif num_total_frames is not None:
            # Full history: allocate enough for every frame in this inference call
            kv_cache_size = num_total_frames * self.frame_seq_length
        else:
            kv_cache_size = 32760

        # For full-history mode, extend max_attention_size on every self-attention
        # module so the attention op actually reads the full cache (default is 32760).
        if self.local_attn_size == -1:
            for module in self.generator.model.modules():
                if hasattr(module, 'max_attention_size'):
                    module.max_attention_size = kv_cache_size

        for _ in range(self.num_transformer_blocks):
            kv_cache_pos.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })
            kv_cache_neg.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache_pos = kv_cache_pos  # always store the clean cache
        self.kv_cache_neg = kv_cache_neg  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache_pos = []
        crossattn_cache_neg = []
        for _ in range(self.num_transformer_blocks):
            crossattn_cache_pos.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
            crossattn_cache_neg.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })

        self.crossattn_cache_pos = crossattn_cache_pos  # always store the clean cache
        self.crossattn_cache_neg = crossattn_cache_neg  # always store the clean cache

    def _initialize_sample_scheduler(self, noise):
        if self.sample_solver == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(
                self.sampling_steps, device=noise.device, shift=self.shift)
            self.timesteps = sample_scheduler.timesteps
        elif self.sample_solver == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(self.sampling_steps, self.shift)
            self.timesteps, _ = retrieve_timesteps(
                sample_scheduler,
                device=noise.device,
                sigmas=sampling_sigmas)
        else:
            raise NotImplementedError("Unsupported solver.")
        return sample_scheduler
