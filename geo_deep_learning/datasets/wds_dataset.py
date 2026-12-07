"""Sharded WebDataset."""

import json
import logging
import math
import random
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import webdataset as wds
import yaml
from pytorch_lightning.utilities import rank_zero_only
from torch.utils.data import default_collate, get_worker_info

from geo_deep_learning.tools.utils import manage_bands, normalization

logger = logging.getLogger(__name__)

GEO_KEYS = ("edt", "roads_centerline_weight")
_BUILDING_GEO = ("edt",)
_ROAD_GEO = ("roads_centerline_weight",)
_GEO_GROUPS = ((_BUILDING_GEO, "buildings_geo"), (_ROAD_GEO, "roads_geo"))
INSTANCE_IGNORE = 65535
SEMANTIC_IGNORE = 255


def _collate_geo(samples: list[dict[str, Any]]) -> dict[str, Any]:
    geo = set(GEO_KEYS)
    batch = default_collate(
        [{k: v for k, v in s.items() if k not in geo} for s in samples],
    )
    n = len(samples)
    for keys, flag in _GEO_GROUPS:
        idx = [i for i, s in enumerate(samples) if keys[0] in s]
        if not idx:
            continue
        valid = torch.zeros(n, dtype=torch.bool)
        valid[idx] = True
        batch[flag] = valid
        ref = samples[idx[0]][keys[0]]
        for key in keys:
            t = ref.new_zeros((n, *ref.shape))
            t[idx] = torch.stack([samples[i][key] for i in idx])
            batch[key] = t
    return batch


@rank_zero_only
def log_dataset(
    sensor_name: str,
    split: str,
    shard_count: int | None = None,
    patch_count: int | None = None,
    *,
    valid: bool = False,
) -> None:
    """Log dataset(only on rank 0)."""
    if valid:
        logger.info(
            "Created dataset for %s %s split (%s shards) with %s patches",
            sensor_name,
            split,
            shard_count,
            patch_count,
        )
    else:
        logger.warning(
            "No shards found for %s %s split",
            sensor_name,
            split,
        )


def load_sensor_configs(config_path: str) -> dict[str, dict[str, str]]:
    """Load sensor configurations from a YAML file."""
    with Path(config_path).open() as f:
        return yaml.safe_load(f)


def create_shard_split_paths(
    manifest_path: str,
    split: str,
    parent_dir: str | None = None,
) -> tuple[list[str], int]:
    """
    Create shard split paths from a manifest file.

    Args:
        manifest_path: Path to the manifest file
        split: Split name (e.g., "trn", "val", "tst")
        parent_dir: Optional parent directory for the split shards

    Returns:
        Tuple of list of shard paths for the specified split and patch count

    """
    if parent_dir is None:
        shard_parent_path = Path(manifest_path).parent / split
    else:
        shard_parent_path = Path(parent_dir) / split
    with Path(manifest_path).open() as f:
        data = json.load(f)
    shard_data = data["shards"][split]
    patch_count = data["statistics"]["patch_counts"][split]
    return (
        [(shard_parent_path / item["path"]).as_posix() for item in shard_data],
        patch_count,
    )


def compute_sample_weights(  # noqa: PLR0913
    rows: pd.DataFrame,
    target_rare_frac: float | None = 0.3,
    max_site_frac: float | None = 0.15,
    max_boost: float = 4.0,
    n_iter: int = 50,
    name: str = "",
) -> dict[str, float]:
    """Per-key repeat weights hitting a rare share and a per-site cap (IPF)."""
    rare = ((rows["n_structure"] + rows["n_foundation"]) > 0).to_numpy()
    codes, sites = pd.factorize(rows["site"])
    cap = 1.0 if max_site_frac is None else max(max_site_frac, 1 / len(sites))
    w = np.ones(len(rows))
    for _ in range(n_iter):
        r = w[rare].sum() / w.sum()
        if target_rare_frac is not None and 0 < r < 1:
            w[rare] *= target_rare_frac / r
            w[~rare] *= (1 - target_rare_frac) / (1 - r)
        share = np.bincount(codes, weights=w) / w.sum()
        w *= np.minimum(1.0, cap / share)[codes]
        w = np.minimum(w / w.mean(), max_boost)

    rare_frac = w[rare].sum() / w.sum()
    share = np.bincount(codes, weights=w) / w.sum()
    base = np.bincount(codes) / len(rows)
    logger.info(
        "%s weights: rare %.3f -> %.3f, site cap %.3f, max weight %.2f",
        name, rare.mean(), rare_frac, cap, w.max(),
    )
    for site, b, a in sorted(zip(sites, base, share, strict=True), key=lambda t: -t[1]):
        logger.info("%s site %s: %.3f -> %.3f", name, site, b, a)
    if target_rare_frac is not None and abs(rare_frac - target_rare_frac) > 0.01:  # noqa: PLR2004
        logger.warning(
            "%s rare share %.3f misses target %.3f (max_boost=%.1f)",
            name, rare_frac, target_rare_frac, max_boost,
        )
    if share.max() > cap + 0.01:
        logger.warning("%s site share %.3f exceeds cap %.3f", name, share.max(), cap)
    return dict(zip(rows["key"], w.tolist(), strict=True))


def _keys(value: object) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str | Path):
        text = Path(value).read_text().splitlines()
        keys = {line.strip() for line in text if line.strip()}
        return keys or None
    return {str(item) for item in value}


def create_sensor_datasets(
    sensor_configs_path: str,
    task: str = "segmentation",
    **common_kwargs: object,
) -> dict[str, Any]:
    """
    Create multiple sensor datasets from configuration.

    Args:
        sensor_configs_path: Path to the sensor configurations YAML file
        task: "segmentation" or "instance"
        **common_kwargs: Common arguments for all datasets

    Returns:
        Dict mapping sensor_name -> MultiSensorWebDataset

    """
    allowlist_val_from_train = bool(
        common_kwargs.pop("allowlist_val_from_train", False),
    )
    sensor_configs = load_sensor_configs(sensor_configs_path)
    dataset_cls = InstanceShardedDataset if task == "instance" else ShardedDataset
    datasets = {}
    for sensor_name, config in sensor_configs.items():
        try:
            datasets[sensor_name] = {}
            extra = {}
            if task == "instance":
                default_csv = Path(config["manifest_path"]).parent / "patches.csv"
                extra["patches_csv"] = config.get("patches_csv", default_csv)
            allowed_splits = config.get("splits", ["trn", "val", "tst"])
            for split in ["trn", "val", "tst"]:
                if split not in allowed_splits:
                    continue
                shard_paths, patch_count = create_shard_split_paths(
                    manifest_path=config["manifest_path"],
                    split=split,
                    parent_dir=config["parent_dir"],
                )
                if len(shard_paths) == 0:
                    log_dataset(sensor_name, split, valid=False)
                    continue
                datasets[sensor_name][split] = dataset_cls(
                    sensor_name=sensor_name,
                    shard_paths=shard_paths,
                    patch_count=patch_count,
                    normalization_stats_path=config["stats_path"],
                    split=split,
                    wavelength_keys=config.get("wavelength_keys"),
                    band_indices=config.get("band_indices"),
                    **extra,
                    **common_kwargs,
                )
                made = datasets[sensor_name][split]
                log_dataset(
                    sensor_name,
                    split,
                    len(shard_paths),
                    made.patch_count,
                    valid=True,
                )
            train_ds = datasets[sensor_name].get("trn")
            kept = train_ds.key_allowlist if train_ds is not None else None
            if allowlist_val_from_train and kept:
                datasets[sensor_name]["val"] = dataset_cls(
                    sensor_name=sensor_name,
                    shard_paths=list(train_ds.shard_paths),
                    patch_count=len(train_ds.key_allowlist),
                    normalization_stats_path=config["stats_path"],
                    split="val",
                    wavelength_keys=config.get("wavelength_keys"),
                    band_indices=config.get("band_indices"),
                    **extra,
                    **common_kwargs,
                )
        except Exception:
            logger.exception(
                "Failed to create dataset for %s %s split",
                sensor_name,
                split,
            )

    return datasets


class ShardedDataset:
    """
    High-performance WebDataset for multi-sensor Earth observation data.

    - Sensor-specific normalization and standardization
    - Flexible foundation model formats (CLAY/DOFA/Unified)
    - Metadata parsing and encoding
    """

    map_handler = staticmethod(wds.warn_and_continue)

    def __init__(  # noqa: PLR0913
        self,
        sensor_name: str,
        shard_paths: list[str],
        patch_count: int,
        normalization_stats_path: str,
        model_type: str = "clay",  # "clay", "dofa", "unified"
        split: str = "trn",
        batch_size: int = 16,
        shuffle_buffer: int = 1000,
        seed: int = 42,
        epoch_size: int | None = None,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        wavelength_keys: list[str] | None = None,
        band_indices: list[int] | None = None,
        key_allowlist: object = None,
    ) -> None:
        """
        Initialize MultiSensorWebDataset.

        Args:
            sensor_name: Name of the sensor (e.g., "geoeye-1-ortho-pansharp_base")
            shard_paths: List of WebDataset shard URLs/paths
            patch_count: Number of patches in the dataset
            normalization_stats_path: Path to normalization statistics JSON
            model_type: Output format - "clay", "dofa", or "unified"
            split: Data split - "trn", "val", "tst"
            batch_size: Batch size
            shuffle_buffer: Number of batches to prefetch for shuffling
            seed: Random seed for shuffling
            epoch_size: Size of epoch (for infinite streaming)
            mean: Optional list of mean values for normalization
            std: Optional list of std values for normalization
            wavelength_keys: Optional list of metadata keys for wavelengths
            band_indices: Optional list of band indices to select from the image
            key_allowlist: Keys to keep, as a set or a newline-separated file

        """
        super().__init__()

        self.sensor_name = sensor_name
        self.shard_paths = shard_paths
        self.model_type = model_type
        self.split = split
        self.batch_size = batch_size
        self.epoch_size = epoch_size
        self.shuffle_buffer = shuffle_buffer
        self.patch_count = patch_count
        self.band_indices = band_indices
        self.norm_stats = self._load_normalization_stats(
            stats_path=normalization_stats_path,
            mean=mean,
            std=std,
        )
        self.wavelength_keys = wavelength_keys
        self.wavelengths_cache = {}
        self.dataset = None
        self.seed = seed
        self.key_allowlist = _keys(key_allowlist)
        if self.key_allowlist is not None:
            self.patch_count = len(self.key_allowlist)

    def _load_normalization_stats(
        self,
        stats_path: str,
        mean: list[float] | None = None,
        std: list[float] | None = None,
    ) -> dict[str, Any]:
        """Load normalization statistics from JSON file."""
        with Path(stats_path).open() as f:
            data = json.load(f)
        stats = data["statistics"][self.sensor_name]
        from_stats_mean = mean is None
        from_stats_std = std is None
        if from_stats_mean:
            mean = (
                torch.tensor(stats["mean"], dtype=torch.float32)
                .div(255.0)
                .view(-1, 1, 1)
            )
        else:
            mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        if from_stats_std:
            std = (
                torch.tensor(stats["std"], dtype=torch.float32)
                .div(255.0)
                .view(-1, 1, 1)
            )
        else:
            std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        # Filter mean/std by band_indices if specified
        if self.band_indices is not None:
            indices = torch.LongTensor(self.band_indices)
            if from_stats_mean:
                mean = torch.index_select(mean, dim=0, index=indices)
            if from_stats_std:
                std = torch.index_select(std, dim=0, index=indices)

        return {
            "mean": mean,
            "std": std,
            "band_count": mean.shape[0],
            "patch_count": stats["patch_count"],
            "dtype": stats["dtype"],
        }

    def _process_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Process a single WebDataset sample.

        Expected sample structure:
        {
            "__key__": "sample_key",
            "image_patch.npy": numpy_array,
            "label_patch.npy": numpy_array,
            "metadata.json": metadata_dict
        }
        """
        # Extract data
        image = torch.from_numpy(sample["image_patch.npy"]).float()
        label = torch.from_numpy(sample["label_patch.npy"]).long()
        metadata = sample["metadata.json"]

        # Select bands before normalization
        image = manage_bands(image, self.band_indices)

        # Apply sensor-specific normalization
        image = normalization(image)

        # Prepare output based on model type
        if self.model_type == "clay":
            out = self._prepare_clay_output(image, label, metadata, sample["__key__"])
        elif self.model_type == "dofa":
            out = self._prepare_dofa_output(image, label, metadata, sample["__key__"])
        else:
            out = self._prepare_generic_output(
                image,
                label,
                metadata,
                sample["__key__"],
            )
        for key in GEO_KEYS:
            arr = sample.get(f"{key}.npy")
            if arr is None:
                continue
            t = torch.from_numpy(arr).float().reshape(1, *arr.shape[-2:])
            out[key] = t / 255.0
        return out

    def _prepare_clay_output(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        metadata: dict[str, Any],
        key: str,
    ) -> dict[str, Any]:
        """Prepare output in CLAY format."""
        # Extract temporal information
        datetime_str = metadata["metadata"].get("datetime", "0.0")
        time_tensor = self._encode_temporal(datetime_str)
        # Extract spatial information
        lat = metadata["metadata"].get("coordinates_lat", 0.0)
        lon = metadata["metadata"].get("coordinates_lon", 0.0)
        latlon_tensor = self._encode_spatial(lat, lon)
        return {
            "image": image,
            "mask": label,
            "platform": self.sensor_name,
            "time": time_tensor,
            "latlon": latlon_tensor,
            "image_name": key,
            "mean": self.norm_stats["mean"],
            "std": self.norm_stats["std"],
        }

    def _prepare_dofa_output(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        metadata: dict[str, Any],
        key: str,
    ) -> dict[str, Any]:
        """Prepare output in DOFA format."""
        wavelengths = self._extract_wavelengths(metadata)
        return {
            "image": image,
            "mask": label,
            "platform": self.sensor_name,
            "image_name": key,
            "wavelengths": wavelengths,
            "mean": self.norm_stats["mean"],
            "std": self.norm_stats["std"],
        }

    def _prepare_generic_output(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        metadata: dict[str, Any],
        key: str,
    ) -> dict[str, Any]:
        """Prepare unified output with all metadata."""
        return {
            "image": image,
            "mask": label,
            "platform": self.sensor_name,
            "image_name": key,
            "metadata": metadata,
            "mean": self.norm_stats["mean"],
            "std": self.norm_stats["std"],
        }

    def _encode_temporal(self, datetime_str: str) -> torch.Tensor:
        """Encode temporal information using sine/cosine cyclical encoding."""
        try:
            # Handle UTC 'Z' suffix
            if datetime_str.endswith("Z"):
                datetime_str = datetime_str[:-1] + "+00:00"

            dt = datetime.fromisoformat(datetime_str)

            # Week of year (1-52 or 53)
            week = dt.isocalendar().week
            hour = dt.hour

            # Convert to radians for cyclical encoding
            week_rad = (week / 52.0) * 2 * math.pi
            hour_rad = (hour / 24.0) * 2 * math.pi

            # Encode as sin/cos
            week_sin = math.sin(week_rad)
            week_cos = math.cos(week_rad)
            hour_sin = math.sin(hour_rad)
            hour_cos = math.cos(hour_rad)

            return torch.tensor(
                [week_sin, week_cos, hour_sin, hour_cos],
                dtype=torch.float32,
            )

        except Exception as e:  # noqa: BLE001
            logger.warning("Error parsing datetime: %s %s", datetime_str, e)
            return torch.zeros(4, dtype=torch.float32)

    def _encode_spatial(self, lat: float, lon: float) -> torch.Tensor:
        """Encode spatial (lat/lon) using sine/cosine cyclical encoding."""
        try:
            # Convert degrees to radians
            lat_rad = math.radians(lat)
            lon_rad = math.radians(lon)

            # Encode as sin/cos
            lat_sin = math.sin(lat_rad)
            lat_cos = math.cos(lat_rad)
            lon_sin = math.sin(lon_rad)
            lon_cos = math.cos(lon_rad)

            return torch.tensor(
                [lat_sin, lat_cos, lon_sin, lon_cos],
                dtype=torch.float32,
            )

        except Exception as e:  # noqa: BLE001
            logger.warning("Error parsing coordinates: %s %s %s", lat, lon, e)
            return torch.zeros(4, dtype=torch.float32)

    def _extract_wavelengths(self, metadata: dict[str, Any]) -> torch.Tensor:
        """Extract wavelength information for DOFA."""
        wavelengths_keys = self.wavelength_keys or [
            "red_wavelength",
            "green_wavelength",
            "blue_wavelength",
            "nir_wavelength",
        ]

        # Filter wavelength_keys by band_indices if specified
        if self.band_indices is not None:
            wavelengths_keys = [wavelengths_keys[i] for i in self.band_indices]

        try:
            meta = metadata["metadata"]

            wavelengths = [
                float(meta[band]) for band in wavelengths_keys if band in meta
            ]

            cache_key = f"{self.sensor_name}_{'_'.join(wavelengths_keys)}"

            if cache_key not in self.wavelengths_cache:
                self.wavelengths_cache[cache_key] = torch.tensor(
                    wavelengths,
                    dtype=torch.float32,
                )

            return self.wavelengths_cache[cache_key]

        except Exception as e:  # noqa: BLE001
            logger.warning("Error extracting wavelengths: %s", e)
            return torch.tensor([0.0] * len(wavelengths_keys), dtype=torch.float32)

    def _select(self, dataset: wds.WebDataset) -> wds.WebDataset:
        if not self.key_allowlist:
            return dataset
        allowed = self.key_allowlist
        return dataset.select(lambda sample: sample["__key__"] in allowed)

    def _resample(self, dataset: wds.WebDataset) -> wds.WebDataset:
        return dataset

    def build_web_dataset(self) -> wds.WebDataset:
        """Create optimized WebDataset pipeline for HPC."""
        shard_list = sorted(self.shard_paths)

        if len(shard_list) == 0:
            logger.warning(
                "No shards available for %s %s",
                self.sensor_name,
                self.split,
                )
            return None

        if self.split == "trn":
            dataset = wds.WebDataset(
                urls=shard_list,
                resampled=True,
                shardshuffle=False,
                nodesplitter=None,
                workersplitter=None,
                empty_check=False,
                seed=self.seed,
            )
            dataset = self._select(dataset)
            dataset = self._resample(dataset).shuffle(self.shuffle_buffer)
        else:
            dataset = wds.WebDataset(
                urls=shard_list,
                shardshuffle=False,
                nodesplitter=wds.split_by_node,
                workersplitter=wds.split_by_worker,
                empty_check=False,
            )
            dataset = self._select(dataset)
        return (
            dataset.decode(handler=wds.warn_and_continue)
            .map(self._process_sample, handler=self.map_handler)
            .batched(
                self.batch_size,
                collation_fn=_collate_geo,
                partial=self.split != "trn",
            )
        )


class InstanceShardedDataset(ShardedDataset):
    """Instance shards: semantic + instance ID map + per-id class table."""

    map_handler = staticmethod(wds.reraise_exception)

    def __init__(  # noqa: PLR0913
        self,
        *args: Any,  # noqa: ANN401
        patches_csv: str | Path | None = None,
        fragment_px: int = 30,
        max_instances: int = 512,
        target_rare_frac: float | None = 0.3,
        max_site_frac: float | None = 0.15,
        max_boost: float = 4.0,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Init; computes train repeat weights from patches.csv."""
        super().__init__(*args, **kwargs)
        self.fragment_px = fragment_px
        self.max_instances = max_instances
        self.sample_weights = None
        if self.split == "trn" and patches_csv is not None:
            rows = pd.read_csv(patches_csv)
            self.sample_weights = compute_sample_weights(
                rows[rows["split"] == "trn"],
                target_rare_frac=target_rare_frac,
                max_site_frac=max_site_frac,
                max_boost=max_boost,
                name=self.sensor_name,
            )

    def _resample(self, dataset: wds.WebDataset) -> wds.WebDataset:
        return dataset.compose(self._repeat) if self.sample_weights else dataset

    def _repeat(self, src: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        worker = get_worker_info()
        wid = worker.id if worker else 0
        dist = torch.distributed
        rank = dist.get_rank() if dist.is_initialized() else 0
        rng = random.Random(f"{self.seed}-{rank}-{wid}")  # noqa: S311
        for sample in src:
            w = self.sample_weights[sample["__key__"]]
            for _ in range(int(w) + (rng.random() < w - int(w))):
                yield dict(sample)

    def _process_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        key = sample["__key__"]
        entries = sample["instances.json"]
        max_id = max((d["id"] for d in entries), default=0)
        if max_id > self.max_instances:
            msg = f"{key}: instance id {max_id} > max_instances={self.max_instances}"
            raise ValueError(msg)

        out = super()._process_sample(
            {**sample, "label_patch.npy": sample["semantic.npy"]},
        )
        semantic = out["mask"].view(1, *out["mask"].shape[-2:])
        instance = torch.from_numpy(sample["instance.npy"].astype(np.int32))[None]
        instance[instance == INSTANCE_IGNORE] = -1

        size = self.max_instances + 1
        inst_class = torch.full((size,), -1, dtype=torch.long)
        inst_truncated = torch.zeros(size, dtype=torch.bool)
        drop = []
        for d in entries:
            if d["truncated"] and d["area_px"] < self.fragment_px:
                drop.append(d["id"])
                continue
            inst_class[d["id"]] = d["class_id"]
            inst_truncated[d["id"]] = d["truncated"]
        if drop:
            frag = torch.isin(instance, torch.tensor(drop, dtype=torch.int32))
            instance[frag] = -1
            semantic[frag] = SEMANTIC_IGNORE

        out.update(
            mask=semantic,
            instance=instance,
            inst_class=inst_class,
            inst_truncated=inst_truncated,
        )
        return out
