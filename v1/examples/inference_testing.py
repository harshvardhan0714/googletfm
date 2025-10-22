# # from finetune_load_forecasting_timesfm2 import load_pretrained_model
# from types import SimpleNamespace
# print("importing libraries")
# from finetuning.finetuning_torch import FinetuningConfig, TimesFMFinetuner
# from timesfm import TimesFm, TimesFmCheckpoint, TimesFmHparams
# from timesfm.pytorch_patched_decoder import PatchedTimeSeriesDecoder, TimesFMConfig
# from timesfm.timesfm_base import freq_map
# import torch
# from timesfm import TimesFm
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# torch.set_float32_matmul_precision("high")
# print("import successful")

# args = SimpleNamespace(
#     config="/workspace/project/mohit/google_tm/timesfm/v1/examples/finetune_load_forecasting_timesfm2.json",
#     csv="/workspace/project/mohit/google_tm/timesfm/load_forecasting_all_locations2.csv",
#     location_ids=None,
#     context_length=192,
#     horizon_length=128,
#     train_fraction=0.8,
#     epochs=5,
#     batch_size=1600,
#     learning_rate=0.0001,
#     weight_decay=0.01,
#     freq_type=None,
#     repo_id="google/timesfm-2.0-500m-pytorch",
#     local_model="/workspace/project/mohit/google_tm/timesfm/v1_finetuned_models/timesfm_finetuned.pt",  # ✅ your local checkpoint
#     device="cuda",
#     use_quantile_loss=False,
#     use_wandb=False,
#     wandb_project="timesfm-finetuning",
#     output_dir="workspace/project/mohit/google_tm/timesfm/v1_finetuned_models",
#     save_name="timesfm_finetuned.pt"

# )

# backend = "gpu" if torch.cuda.is_available() else "cpu"
# print("backend:", backend)
# hparams = TimesFmHparams(
#   backend=backend,
#   per_core_batch_size=32,
#   horizon_len=128,
#   num_layers=50,
#   use_positional_embedding=False,
#   context_len=2048,
# )
# checkpoint = torch.load(args.output_dir + "/timesfm_finetuned.pt", weights_only=False)
# print(type(checkpoint),checkpoint.keys())

# # Wrap checkpoint into TimesFmCheckpoint object
# # ts_checkpoint = TimesFmCheckpoint(
# #     model_state_dict=checkpoint['model_state_dict'],
# #     hparams=hparams,
# #     # optionally include other fields if needed
# # )
# # Load the model directly from the checkpoint path
# checkpoint_path = args.output_dir + "/timesfm_finetuned.pt"
# # ts_checkpoint = TimesFmCheckpoint.from_file(checkpoint_path)

# model = TimesFm(hparams=hparams)
# # model = TimesFm(hparams=hparams, checkpoint=ts_checkpoint)  # <-- pass path here
# checkpoint = torch.load(checkpoint_path, weights_only=True)
# model.load_state_dict(checkpoint)
# model.eval()
# # Initialize model with checkpoint
# # model = TimesFm(hparams=hparams, checkpoint=ts_checkpoint)
# # model.load_state_dict(checkpoint['model_state_dict'])
# # model.eval()


# df = pd.read_parquet("/workspace/project/harsh/load_forecasting/data/transformed_data_final_1.parquet")
# # df = df[df["building_id"] == 0].copy()
# dff = df[df['location_id']=='305030100002'].copy()
# dff.sort_values('Clock',inplace=True)

# point_forecast, quantile_forecast = model.forecast(
#     horizon=240,
#     inputs=[
#         dff["KWh"][-500:],
#         # np.linspace(0, 1, 100),
#         # np.sin(np.linspace(0, 20, 67)),
#     ],  # Two dummy inputs
# )

# print(point_forecast)  # (2, 12)
# print(quantile_forecast)  # (2, 12, 10): mean, then 10th to 90th quantiles.

# plt.figure(figsize=(10, 6))
# plt.plot(range(len(dff["KWh"][-500:])), dff["KWh"][-500:], color='red', label='Actual Power')
# # Plot predicted values in blue
# start = len(dff["KWh"][-500:])
# end = start + len(point_forecast[0])
# # Plot forecasted values
# plt.plot(range(start,end), point_forecast[0], color='blue', label='Predicted Power')


# plt.xlabel('Time')
# plt.ylabel('load')
# plt.title('forecast')
# plt.legend()
# plt.tight_layout()
# plt.show()
# plt.savefig("forecast_plot.png")
# print("✅ Plot saved as forecast_plot.png")


