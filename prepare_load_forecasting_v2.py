"""Finetune TimesFM 2.0 on load forecasting CSV data.

This script consumes the combined CSV exported by
`examples/prepare_load_forecasting_v2.py` (columns: timestamp, load_kwh,
location_id, ...). It builds sliding-window datasets per location, and runs the
TimesFM finetuning utilities shipped in `v1/`.

Example usage (from repository root):
  PYTHONPATH=v1/src python v1/examples/finetune_load_forecasting_timesfm2.py \
      --csv load_forecasting_all_locations.csv \
      --location-ids 101 203 \
      --context-length 168 \
      --horizon-length 24 \
      --epochs 5 \
      --output-dir v1_finetuned_models \
      --save-name finetuned.pt

Resume or continue training from a previous checkpoint:
  PYTHONPATH=v1/src python v1/examples/finetune_load_forecasting_timesfm2.py \
      --csv load_forecasting_all_locations.csv \
      --local-model v1_finetuned_models/finetuned.pt \
      --output-dir v1_finetuned_models \
      --save-name finetuned_v2.pt

Dependencies:
  pip install -e v1[torch]  # see v1/README.md for full setup instructions.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch.utils.data import Dataset

from finetuning.finetuning_torch import FinetuningConfig, TimesFMFinetuner
from timesfm import TimesFm, TimesFmCheckpoint, TimesFmHparams
from timesfm.pytorch_patched_decoder import PatchedTimeSeriesDecoder, TimesFMConfig
from timesfm.timesfm_base import freq_map


class LoadForecastingDataset(Dataset):
  """Torch dataset for load forecasting sliding windows."""

  def __init__(self, contexts: np.ndarray, futures: np.ndarray, freq_type: int):
    if contexts.size == 0 or futures.size == 0:
      raise ValueError("Datasets must have at least one window.")
    self.contexts = contexts.astype(np.float32, copy=False)
    self.futures = futures.astype(np.float32, copy=False)
    self.freq_type = freq_type

  def __len__(self) -> int:
    return self.contexts.shape[0]

  def __getitem__(self, idx: int):
    context = torch.from_numpy(self.contexts[idx])
    target = torch.from_numpy(self.futures[idx])
    padding = torch.zeros_like(context)
    freq = torch.tensor([self.freq_type], dtype=torch.long)
    return context, padding, freq, target


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Finetune TimesFM 2.0 on load forecasting CSV data.")
  parser.add_argument("--csv", type=Path, required=True, help="Path to load_forecasting_all_locations.csv.")
  parser.add_argument(
      "--location-ids",
      type=int,
      nargs="+",
      help="Optional list of location IDs to include. Defaults to all locations in the CSV.",
  )
  parser.add_argument("--context-length", type=int, default=168, help="Number of past steps per window.")
  parser.add_argument("--horizon-length", type=int, default=24, help="Forecast steps per window.")
  parser.add_argument("--train-fraction", type=float, default=0.8, help="Fraction of windows for training (0-1).")
  parser.add_argument("--epochs", type=int, default=10, help="Number of finetuning epochs.")
  parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
  parser.add_argument("--learning-rate", type=float, default=1e-4, help="Optimizer learning rate.")
  parser.add_argument("--weight-decay", type=float, default=1e-2, help="Optimizer weight decay.")
  parser.add_argument(
      "--freq-type",
      type=int,
      choices=[0, 1, 2],
      help="Override frequency type mapping. If omitted we infer it from timestamps.",
  )
  parser.add_argument(
      "--repo-id",
      type=str,
      default="google/timesfm-2.0-500m-pytorch",
      help="Hugging Face repo id for the base TimesFM 2.0 checkpoint.",
  )
  parser.add_argument(
      "--local-model",
      type=Path,
      help="Optional path to a local checkpoint (.safetensors or .pt/.pth) to start from instead of downloading.",
  )
  parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--use-quantile-loss", action="store_true", help="Enable quantile loss during finetuning.")
  parser.add_argument("--use-wandb", action="store_true", help="Log metrics to Weights & Biases.")
  parser.add_argument("--wandb-project", type=str, default="timesfm-finetuning")
  parser.add_argument(
      "--output-dir",
      type=Path,
      default=Path("finetuned_timesfm"),
      help="Directory to write the finetuned checkpoint and training history.",
  )
  parser.add_argument("--save-name", type=str, default="timesfm_finetuned.pt", help="Filename for the saved model.")
  return parser.parse_args()


def infer_frequency_type(timestamps: pd.Series) -> int:
  """Infer TimesFM frequency type from pandas timestamps."""
  freq_str = pd.infer_freq(timestamps.sort_values())
  if freq_str is None:
    diffs = timestamps.sort_values().diff().dropna()
    if diffs.empty:
      raise ValueError("Unable to infer frequency from timestamps.")
    freq_str = pd.tseries.frequencies.to_offset(diffs.mode().iloc[0]).freqstr
  return freq_map(freq_str)


def sliding_windows(values: np.ndarray, window: int) -> np.ndarray:
  """Return all contiguous windows of given size."""
  return np.lib.stride_tricks.sliding_window_view(values, window)


def prepare_datasets(
    df: pd.DataFrame,
    context_length: int,
    horizon_length: int,
    train_fraction: float,
    freq_type: int,
) -> Tuple[LoadForecastingDataset, LoadForecastingDataset, List[Tuple[int, int, int]]]:
  """Build train/validation datasets and report sample counts per location."""
  if not 0.0 < train_fraction < 1.0:
    raise ValueError("train_fraction must be between 0 and 1.")

  total_window = context_length + horizon_length
  train_contexts: List[np.ndarray] = []
  train_targets: List[np.ndarray] = []
  val_contexts: List[np.ndarray] = []
  val_targets: List[np.ndarray] = []
  summaries: List[Tuple[int, int, int]] = []

  for location_id, group in df.groupby("location_id"):
    values = (
        group.sort_values("timestamp")["load_kwh"].astype(np.float32).to_numpy()
    )
    if len(values) < total_window:
      continue

    windows = sliding_windows(values, total_window)
    contexts = windows[:, :context_length].copy()
    futures = windows[:, context_length:].copy()
    num_windows = contexts.shape[0]
    if num_windows < 2:
      continue

    split_idx = max(int(num_windows * train_fraction), 1)
    if split_idx >= num_windows:
      split_idx = num_windows - 1

    train_contexts.append(contexts[:split_idx])
    train_targets.append(futures[:split_idx])
    val_contexts.append(contexts[split_idx:])
    val_targets.append(futures[split_idx:])
    summaries.append((location_id, split_idx, num_windows - split_idx))

  if not train_contexts or not val_contexts:
    raise ValueError("Insufficient data to build training/validation datasets. "
                     "Check context/horizon lengths and selected locations.")

  train_dataset = LoadForecastingDataset(
      contexts=np.concatenate(train_contexts, axis=0),
      futures=np.concatenate(train_targets, axis=0),
      freq_type=freq_type,
  )
  val_dataset = LoadForecastingDataset(
      contexts=np.concatenate(val_contexts, axis=0),
      futures=np.concatenate(val_targets, axis=0),
      freq_type=freq_type,
  )
  return train_dataset, val_dataset, summaries


def load_pretrained_model(
    repo_id: str,
    local_model: Path | None,
) -> Tuple[PatchedTimeSeriesDecoder, TimesFMConfig]:
  """Load TimesFM 2.0 patched decoder weights."""
  backend = "gpu" if torch.cuda.is_available() else "cpu"
  hparams = TimesFmHparams(
      backend=backend,
      per_core_batch_size=32,
      horizon_len=128,
      num_layers=50,
      use_positional_embedding=False,
      context_len=2048,
  )

  if local_model:
    suffix = local_model.suffix.lower()
    if suffix == ".safetensors":
      tfm_config = TimesFMConfig()
      model = PatchedTimeSeriesDecoder(tfm_config)
      checkpoint = load_file(str(local_model))
    else:
      bundle = torch.load(str(local_model), map_location="cpu")
      if isinstance(bundle, dict) and "model_state_dict" in bundle:
        checkpoint = bundle["model_state_dict"]
        model_config = bundle.get("model_config")
      else:
        checkpoint = bundle
        model_config = None
      if model_config:
        tfm_config = TimesFMConfig(**model_config)
      else:
        tfm_config = TimesFMConfig()
      model = PatchedTimeSeriesDecoder(tfm_config)
  else:
    tfm = TimesFm(
        hparams=hparams,
        checkpoint=TimesFmCheckpoint(huggingface_repo_id=repo_id),
    )
    tfm_config = tfm._model_config
    snapshot_path = Path(snapshot_download(repo_id))
    checkpoint_path = snapshot_path / "torch_model.ckpt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = PatchedTimeSeriesDecoder(tfm_config)

  model.load_state_dict(checkpoint)
  return model, tfm_config


def main() -> None:
  args = parse_args()
  output_dir = args.output_dir
  output_dir.mkdir(parents=True, exist_ok=True)

  df = pd.read_csv(args.csv, parse_dates=["timestamp"])
  if "load_kwh" not in df.columns or "location_id" not in df.columns:
    raise ValueError("CSV must contain 'load_kwh' and 'location_id' columns.")

  df = df.sort_values(["location_id", "timestamp"]).dropna(subset=["load_kwh", "location_id"])
  df["location_id"] = df["location_id"].astype(str).str.strip()
  df = df[df["location_id"] != ""]

  try:
    numeric_ids = pd.to_numeric(df["location_id"], errors="raise")
    df["location_id"] = numeric_ids.astype(int)
    filter_ids = args.location_ids
  except (ValueError, TypeError):
    df["location_id"] = df["location_id"].astype(str)
    filter_ids = [str(location_id) for location_id in args.location_ids] if args.location_ids else None
    if args.location_ids:
      args.location_ids = filter_ids

  if filter_ids:
    df = df[df["location_id"].isin(filter_ids)]
    if df.empty:
      raise ValueError("No rows matched the provided location IDs.")

  freq_type = args.freq_type
  if freq_type is None:
    first_location = df["location_id"].iloc[0]
    freq_type = infer_frequency_type(df[df["location_id"] == first_location]["timestamp"])

  if pd.api.types.is_numeric_dtype(df["location_id"]):
    all_locations = sorted(df["location_id"].unique().tolist())
  else:
    all_locations = sorted(df["location_id"].astype(str).unique().tolist(), key=str)
  if not all_locations:
    raise ValueError("No location IDs found after filtering.")

  model, tfm_config = load_pretrained_model(args.repo_id, args.local_model)

  print(f"Finetuning on {len(all_locations)} location(s).")

  if hasattr(tfm_config, "horizon_len") and args.horizon_length > tfm_config.horizon_len:
    raise ValueError(
        f"Horizon {args.horizon_length} exceeds model horizon_len {tfm_config.horizon_len}."
    )
  max_context = getattr(tfm_config, "context_len", None)
  if max_context is not None and args.context_length > max_context:
    raise ValueError(
        f"Context length {args.context_length} exceeds model context_len {max_context}."
    )

  patch_len = getattr(tfm_config, "patch_len", None)
  if patch_len:
    if args.context_length < patch_len:
      raise ValueError(
          f"Context length {args.context_length} must be at least the model patch length {patch_len}."
      )
    if args.context_length % patch_len != 0:
      aligned_context = (args.context_length // patch_len) * patch_len
      if aligned_context < patch_len:
        raise ValueError(
            f"Context length {args.context_length} must be an integer multiple of patch length {patch_len}."
        )
      print(
          f"Adjusting context length from {args.context_length} to {aligned_context} "
          f"to align with patch length {patch_len}."
      )
      args.context_length = aligned_context

  config = FinetuningConfig(
      batch_size=args.batch_size,
      num_epochs=args.epochs,
      learning_rate=args.learning_rate,
      weight_decay=args.weight_decay,
      freq_type=freq_type,
      device=args.device,
      use_quantile_loss=args.use_quantile_loss,
      use_wandb=args.use_wandb,
      wandb_project=args.wandb_project,
  )

  def save_checkpoint(path: Path, history) -> None:
    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "finetuning_config": asdict(config),
        "training_history": history,
        "args": vars(args),
    }
    try:
      checkpoint_payload["model_config"] = asdict(tfm_config)
    except TypeError:
      pass
    torch.save(checkpoint_payload, path)

  try:
    train_dataset, val_dataset, summaries = prepare_datasets(
        df=df,
        context_length=args.context_length,
        horizon_length=args.horizon_length,
        train_fraction=args.train_fraction,
        freq_type=freq_type,
    )
  except ValueError as exc:
    raise RuntimeError(f"Unable to prepare datasets: {exc}") from exc

  print("Dataset summary (location_id, train_windows, val_windows):")
  for location_id, train_windows, val_windows in summaries:
    print(f"  {location_id}: train={train_windows}, val={val_windows}")
  print(f"Total train windows: {len(train_dataset)}")
  print(f"Total val windows: {len(val_dataset)}")
  print(f"Using frequency type: {freq_type}")

  finetuner = TimesFMFinetuner(model, config)
  try:
    history = finetuner.finetune(train_dataset=train_dataset, val_dataset=val_dataset)
  except torch.cuda.OutOfMemoryError as exc:
    device_desc = str(config.device)
    if "cuda" not in device_desc:
      raise
    print("Encountered CUDA OOM during training. Emptying cache and retrying on CPU...")
    torch.cuda.empty_cache()
    config.device = "cpu"
    config.distributed = False
    model.to("cpu")
    finetuner = TimesFMFinetuner(model, config)
    history = finetuner.finetune(train_dataset=train_dataset, val_dataset=val_dataset)

  final_path = output_dir / Path(args.save_name)
  save_checkpoint(final_path, history)
  print(f"\nSaved checkpoint to {final_path}")


if __name__ == "__main__":
  main()
