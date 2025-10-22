"""Finetune TimesFM 2.0 on load forecasting CSV data.

This script consumes the combined CSV exported by
`examples/prepare_load_forecasting_v2.py` (columns: timestamp, load_kwh,
location_id, ...). It builds sliding-window datasets per location, and runs the
TimesFM finetuning utilities shipped in `v1/`.

Example usage (from repository root):
  PYTHONPATH=v1/src python v1/examples/finetune_load_forecasting_timesfm2.py

Override parameters or use a custom config:
  PYTHONPATH=v1/src python v1/examples/finetune_load_forecasting_timesfm2.py \
      --config my_finetune_config.json

Manually specify parameters without a config:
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

By default the script looks for `finetune_load_forecasting_timesfm2.json` next to
this file and loads parameters from it.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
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


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


class LoadForecastingDataset(Dataset):
  """Memory-efficient dataset that slices windows on demand."""

  def __init__(
      self,
      series: List[np.ndarray],
      offsets: np.ndarray,
      context_length: int,
      horizon_length: int,
      freq_type: int,
  ):
    if offsets.size == 0:
      raise ValueError("Dataset must have at least one window.")
    self.series = series
    self.offsets = offsets.astype(np.int32, copy=False)
    self.context_length = context_length
    self.horizon_length = horizon_length
    self.freq_type = freq_type

  def __len__(self) -> int:
    return self.offsets.shape[0]

  def __getitem__(self, idx: int):
    series_idx, start = self.offsets[idx]
    values = self.series[int(series_idx)]
    start = int(start)
    context_slice = values[start:start + self.context_length]
    target_slice = values[start + self.context_length:start + self.context_length + self.horizon_length]
    context = torch.from_numpy(context_slice)
    target = torch.from_numpy(target_slice)
    padding = torch.zeros_like(context)
    freq = torch.tensor([self.freq_type], dtype=torch.long)
    return context, padding, freq, target


def parse_args() -> argparse.Namespace:
  default_config_path = Path(__file__).with_suffix(".json")
  config_parser = argparse.ArgumentParser(add_help=False)
  config_parser.add_argument(
      "--config",
      type=Path,
      default=default_config_path if default_config_path.exists() else None,
      help="Path to JSON file containing parameter values. Defaults to a config "
           "with the same base name as this script if present.",
  )
  config_args, remaining = config_parser.parse_known_args()

  parser = argparse.ArgumentParser(
      description="Finetune TimesFM 2.0 on load forecasting CSV data.",
      parents=[config_parser],
  )
  parser.add_argument("--csv", type=Path, required=False, help="Path to load_forecasting_all_locations.csv.")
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
  option_actions = {
      action.dest: action
      for action in parser._actions
      if action.dest != argparse.SUPPRESS and action.option_strings
  }

  config_cli: List[str] = []
  if config_args.config is not None:
    config_path = config_args.config
    if not config_path.exists():
      raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
      data = json.load(handle)
    if not isinstance(data, dict):
      raise ValueError(f"Config file must contain a JSON object. Got: {type(data).__name__}")

    for raw_key, raw_value in data.items():
      dest = raw_key.replace("-", "_")
      if dest == "config":
        continue
      action = option_actions.get(dest)
      if action is None:
        known_keys = ", ".join(sorted(option_actions))
        raise ValueError(f"Unknown config key '{raw_key}'. Known keys: {known_keys}")

      option = action.option_strings[0]
      if isinstance(action, argparse._StoreTrueAction):
        if raw_value:
          config_cli.append(option)
      elif isinstance(action, argparse._StoreFalseAction):
        if not raw_value:
          config_cli.append(option)
      elif isinstance(action, (argparse._StoreAction,)):
        if action.nargs in (None,):
          config_cli.extend([option, str(raw_value)])
        elif action.nargs in ("+", "*"):
          if not isinstance(raw_value, (list, tuple)):
            raise ValueError(f"Config value for '{raw_key}' must be a list.")
          config_cli.append(option)
          config_cli.extend(str(item) for item in raw_value)
        elif action.nargs == "?":
          if raw_value is None:
            continue
          config_cli.extend([option, str(raw_value)])
        else:
          raise ValueError(f"Unsupported nargs '{action.nargs}' for option '{raw_key}'.")
      else:
        raise ValueError(f"Unsupported action type for '{raw_key}'.")

  args = parser.parse_args(config_cli + remaining)
  args.config = config_args.config
  print(f"args========================={args}")
  if args.csv is None:
    raise ValueError("CSV path must be provided via --csv or the config file.")

  return args


def infer_frequency_type(timestamps: pd.Series) -> int:
  """Infer TimesFM frequency type from pandas timestamps."""
  freq_str = pd.infer_freq(timestamps.sort_values())
  if freq_str is None:
    diffs = timestamps.sort_values().diff().dropna()
    if diffs.empty:
      raise ValueError("Unable to infer frequency from timestamps.")
    freq_str = pd.tseries.frequencies.to_offset(diffs.mode().iloc[0]).freqstr
  return freq_map(freq_str)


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
  series_values: List[np.ndarray] = []
  train_offsets: List[np.ndarray] = []
  val_offsets: List[np.ndarray] = []
  summaries: List[Tuple[int, int, int]] = []

  for location_id, group in df.groupby("location_id", sort=False):
    values = group.sort_values("timestamp")["load_kwh"].astype(np.float32).to_numpy()
    if values.size < total_window:
      continue

    num_windows = values.size - total_window + 1
    if num_windows < 2:
      continue

    split_idx = max(int(num_windows * train_fraction), 1)
    if split_idx >= num_windows:
      split_idx = num_windows - 1

    series_idx = len(series_values)
    series_values.append(values)

    train_count = split_idx
    val_count = num_windows - split_idx

    train_offsets.append(
        np.column_stack(
            (
                np.full(train_count, series_idx, dtype=np.int32),
                np.arange(train_count, dtype=np.int32),
            )
        )
    )
    val_offsets.append(
        np.column_stack(
            (
                np.full(val_count, series_idx, dtype=np.int32),
                np.arange(split_idx, num_windows, dtype=np.int32),
            )
        )
    )
    summaries.append((location_id, split_idx, num_windows - split_idx))

  if not train_offsets or not val_offsets:
    raise ValueError("Insufficient data to build training/validation datasets. "
                     "Check context/horizon lengths and selected locations.")

  train_indices = np.concatenate(train_offsets, axis=0)
  val_indices = np.concatenate(val_offsets, axis=0)

  train_dataset = LoadForecastingDataset(
      series=series_values,
      offsets=train_indices,
      context_length=context_length,
      horizon_length=horizon_length,
      freq_type=freq_type,
  )
  val_dataset = LoadForecastingDataset(
      series=series_values,
      offsets=val_indices,
      context_length=context_length,
      horizon_length=horizon_length,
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
  if args.config:
    print(f"Loaded parameters from config file: {args.config}")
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

  # def save_checkpoint(path: Path, history) -> None:
  #   checkpoint_payload = {
  #       "model_state_dict": model.state_dict(),
  #       "finetuning_config": asdict(config),
  #       "training_history": history,
  #       "args": vars(args),
  #   }
  #   try:
  #     checkpoint_payload["model_config"] = asdict(tfm_config)
  #   except TypeError:
  #     pass
  #   torch.save(checkpoint_payload, path)
  
  def save_checkpoint(path: Path, history=None):
    # Save normal training info
    checkpoint_payload = {
        "finetuning_config": asdict(config),
        "training_history": history,
        "args": vars(args),
    }
    try:
        checkpoint_payload["model_config"] = asdict(tfm_config)
    except TypeError:
        pass

    # Save both the state_dict and the full model object
    torch.save({
        "full_model": model,                # complete model object
        "checkpoint_data": checkpoint_payload,
    }, path)
    print(f"Saved full fine-tuned model to {path}")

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

  del df

  active_locations = {location_id for location_id, _, _ in summaries}
  print(f"Finetuning on {len(active_locations)} location(s).")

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
