import torch
from cinema.examples.inference.segmentation_sax import run as run_segmentation_sax

if __name__ == "__main__":
    # Ensure you have a GPU, otherwise use 'cpu'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trained_dataset = "acdc"
    view = "sax"
    seed = 0
    # Load the model
#     model = ConvUNetR.from_finetuned(
#     repo_id="mathpluscode/CineMA",
#     model_filename=f"finetuned/segmentation/{trained_dataset}_{view}/{trained_dataset}_{view}_{seed}.safetensors",
#     config_filename=f"finetuned/segmentation/{trained_dataset}_{view}/config.yaml"
# )
#     model.eval()
#     model.to(device)
    # output = model.run(dummy_input)
    # print(f"Output shape: {output.shape}")
    run_segmentation_sax(trained_dataset, 0, device, torch.float32)