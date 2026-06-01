from utils.lmdb import get_array_shape_from_lmdb, retrieve_row_from_lmdb
from utils.pose_utils import extract_pose_action_from_npz
from torch.utils.data import Dataset
import numpy as np
import torch
import lmdb
import json
import csv
from pathlib import Path
from PIL import Image
import os


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.rstrip() for line in f]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


class ODERegressionLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }


class ShardingLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.envs = []
        self.index = []

        for fname in sorted(os.listdir(data_path)):
            path = os.path.join(data_path, fname)
            env = lmdb.open(path,
                            readonly=True,
                            lock=False,
                            readahead=False,
                            meminit=False)
            self.envs.append(env)

        self.latents_shape = [None] * len(self.envs)
        for shard_id, env in enumerate(self.envs):
            self.latents_shape[shard_id] = get_array_shape_from_lmdb(env, 'latents')
            for local_i in range(self.latents_shape[shard_id][0]):
                self.index.append((shard_id, local_i))

            # print("shard_id ", shard_id, " local_i ", local_i)

        self.max_pair = max_pair

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        """
            Outputs:
                - prompts: List of Strings
                - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        shard_id, local_idx = self.index[idx]

        latents = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "latents", np.float16, local_idx,
            shape=self.latents_shape[shard_id][1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "prompts", str, local_idx
        )

        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }


class TextImagePairDataset(Dataset):
    def __init__(
        self,
        data_dir,
        transform=None,
        eval_first_n=-1,
        pad_to_multiple_of=None
    ):
        """
        Args:
            data_dir (str): Path to the directory containing:
                - target_crop_info_*.json (metadata file)
                - */ (subdirectory containing images with matching aspect ratio)
            transform (callable, optional): Optional transform to be applied on the image
        """
        self.transform = transform
        data_dir = Path(data_dir)

        # Find the metadata JSON file
        metadata_files = list(data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {data_dir}")
        if len(metadata_files) > 1:
            raise ValueError(f"Multiple metadata files found in {data_dir}")

        metadata_path = metadata_files[0]
        # Extract aspect ratio from metadata filename (e.g. target_crop_info_26-15.json -> 26-15)
        aspect_ratio = metadata_path.stem.split('_')[-1]

        # Use aspect ratio subfolder for images
        self.image_dir = data_dir / aspect_ratio
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        eval_first_n = eval_first_n if eval_first_n != -1 else len(self.metadata)
        self.metadata = self.metadata[:eval_first_n]

        # Verify all images exist
        for item in self.metadata:
            image_path = self.image_dir / item['file_name']
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        self.dummy_prompt = "DUMMY PROMPT"
        self.pre_pad_len = len(self.metadata)
        if pad_to_multiple_of is not None and len(self.metadata) % pad_to_multiple_of != 0:
            # Duplicate the last entry
            self.metadata += [self.metadata[-1]] * (
                pad_to_multiple_of - len(self.metadata) % pad_to_multiple_of
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Returns:
            dict: A dictionary containing:
                - image: PIL Image
                - caption: str
                - target_bbox: list of int [x1, y1, x2, y2]
                - target_ratio: str
                - type: str
                - origin_size: tuple of int (width, height)
        """
        item = self.metadata[idx]

        # Load image
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')

        # Apply transform if specified
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'prompts': item['caption'],
            'target_bbox': item['target_crop']['target_bbox'],
            'target_ratio': item['target_crop']['target_ratio'],
            'type': item['type'],
            'origin_size': (item['origin_width'], item['origin_height']),
            'idx': idx
        }


class WorldMemCSVDataset(Dataset):
    """Dataset for WorldMem-format data: CSV index + NPZ action/pose files + raw MP4 videos.

    CSV columns (as produced by WorldMem):
        video_path  — path to MP4 video (640×360 @10fps Minecraft footage)
        action_path — path to NPZ file with 'actions' (N, 8) and 'poses' (N, 5)

    Loads (num_latent_frames - 1) * 4 + 1 = 81 raw video frames per sample and returns
    them as (C, T_vid, H, W). The trainer encodes with the WAN VAE to obtain
    num_latent_frames=21 latent frames (first frame kept, rest 4× compressed).
    Actions/poses are subsampled to match latent frame count (one per latent frame).
    Resolution 352×640 avoids the odd latent-height issue (360/8=45 odd).
    """

    VIDEO_H = 352
    VIDEO_W = 640
    SKIP_FRAMES = 0      # skip unstable early frames

    def __init__(self, csv_path: str, num_latent_frames: int = 21, sample_strategy: str = "random"):
        assert sample_strategy in ("random", "first"), \
            f"sample_strategy must be 'random' or 'first', got {sample_strategy!r}"
        self.sample_strategy = sample_strategy
        self.num_latent_frames = num_latent_frames
        # WAN VAE: T_vid = (T_lat - 1) * 4 + 1
        self.num_video_frames = (num_latent_frames - 1) * 4 + 1
        # Pose subsample indices: frame 0, then first frame of each 4-frame group
        self.pose_indices = [k * 4 for k in range(num_latent_frames)]
        self.rows = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    def _load_video_frames(self, video_path: str, start_frame: int) -> torch.Tensor:
        """Load num_video_frames frames from an MP4, returns (C, T, H, W) float32 in [-1,1]."""
        import decord
        decord.bridge.set_bridge("torch")
        reader = decord.VideoReader(
            video_path,
            ctx=decord.cpu(0),
            height=self.VIDEO_H,
            width=self.VIDEO_W,
        )
        total = len(reader)
        end_frame = min(start_frame + self.num_video_frames, total)
        frame_indices = list(range(start_frame, end_frame))
        frames = reader.get_batch(frame_indices)  # (T, H, W, C) uint8, torch.Tensor
        # (T, H, W, C) uint8 -> (C, T, H, W) float32 in [-1, 1]
        return frames.permute(3, 0, 1, 2).to(torch.float32).div(127.5).sub(1.0).contiguous()

    def __getitem__(self, idx):
        import decord
        row = self.rows[idx]
        video_path = row["video_path"]
        action_path = row["action_path"]

        reader = decord.VideoReader(video_path, ctx=decord.cpu(0))
        total = len(reader)
        if self.sample_strategy == "first":
            start_frame = self.SKIP_FRAMES
        else:
            max_start = max(self.SKIP_FRAMES, total - self.num_video_frames)
            start_frame = int(np.random.randint(self.SKIP_FRAMES, max_start + 1))

        frames = self._load_video_frames(video_path, start_frame)  # (C, T_vid, H, W)

        actions_full, poses_full = extract_pose_action_from_npz(
            action_path, start_frame, self.num_video_frames
        )  # (T_vid, 25), (T_vid, 5)

        actions = actions_full                        # (T_vid, 25) — all raw frames
        poses   = poses_full[self.pose_indices]       # (T_lat, 5)  — one per latent frame

        return {
            "prompts": "",        # unused for WorldMem
            "frames": frames,     # (C, T_vid, H, W) float32 in [-1, 1]
            "actions": actions,   # (T_vid, 25)
            "poses": poses,       # (T_lat, 5)
        }


def cycle(dl):
    while True:
        for data in dl:
            yield data
