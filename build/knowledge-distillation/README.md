# Knowledge Distillation Pipeline

This is the initial pipeline for training the parent student model using knowledge distillation on the CineMA model

## Enviroment Variables

```
CINEMA_DATA_DIR = "~/.cache/cinema_datasets/" # sets path for datasets used by the CineMA model defaults to cache directory

# optional
HF_TOKEN = "..." # if you are downloading the datasets direct from hugging face this enables higher rate limits for download
```

