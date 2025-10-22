# print("start")
# import torch, pathlib
# from timesfm.pytorch_patched_decoder import PatchedTimeSeriesDecoder, TimesFMConfig
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# from timesfm import TimesFm

# print("imported")
# repo_id="google/timesfm-2.0-500m-pytorch",
# checkpoint_path="workspace/project/mohit/google_tm/timesfm/v1_finetuned_models/timesfm_finetuned.pt"

# torch.serialization.add_safe_globals([pathlib.PosixPath])

# # tfm_config = TimesFMConfig()

# # model = PatchedTimeSeriesDecoder(tfm_config)

# # Load checkpoint
# checkpoint = torch.load(checkpoint_path, map_location="cpu")
# # checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
# print(checkpoint.keys())


# # Reconstruct model config
# if "model_config" in checkpoint:
#     tfm_config = TimesFMConfig(**checkpoint["model_config"])
# else:
#     # fallback: default config (less ideal)
#     tfm_config = TimesFMConfig()

# # Initialize model with saved config
# base_model = PatchedTimeSeriesDecoder(tfm_config)
# base_model.load_state_dict(checkpoint["model_state_dict"])
# print("loaded checkpoint")
# model = TimesFm(model=base_model)

# model.eval()
# print("Finetuned model loaded successfully.")

# df = pd.read_csv(r"/workspace/project/mohit/google_tm/timesfm/load_forecasting_all_locations2.csv")
# # df = pd.read_parquet("/workspace/project/harsh/load_forecasting/data/transformed_data_final_1.parquet")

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



# import torch

# checkpoint_path = r"/workspace/project/mohit/google_tm/timesfm/workspace/project/mohit/google_tm/timesfm/v1_finetuned_models/timesfm_finetuned.pt"

# bundle = torch.load(checkpoint_path, map_location="cpu")
# model = bundle["full_model"]

# model.eval()
# print("Loaded fine-tuned model successfully!")

# # Example inference
# import torch
# x = torch.randn(1, model.config.context_len)
# with torch.no_grad():
#     output = model(x)
# print(output)



import torch
torch.cuda.empty_cache()