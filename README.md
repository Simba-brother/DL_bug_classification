## Dataset

| File | Description |
| --- | --- |
| `dataset.csv` | Full dataset. |
| `dataset_nocode.csv` | Dataset with code snippets removed. |

Each sample contains the post text together with its category label, where the label is one of six classes: `model`, `tensor`, `training`, `gpu`, `api`, and `Others`.

## Experiments

The main entry point is `train_berts.py`.

### Configuration

Before running the code, set the following options:

- `exp_data_dir`: an absolute path to the directory where experiment results are stored.
- `NOCODE`: dataset selection.
  - `True`: use `dataset_nocode.csv`.
  - `False`: use `dataset.csv`.

### Settings in `main()`

- `experiment_setting`
  - `"seed_5_repeat_3"`: the dataset is randomly split 5 times and each split is trained 3 times, giving 15 repeated experiments in total.
- `dataset_split_method`
  - `random`: random split.
  - `time`: split in chronological order.
- `model_name`: the backbone model, one of `sobert`, `codebert`, `robert`, `longformer`, or `codeT5`.

### Run

```bash
python train_berts.py
```

Since our model is based on SOBERT, you first need to download SOBERT from the provided [URL](https://figshare.com/s/7f80db836305607b89f3).

## Requirements

- torch == 2.13.0+cu132
- torchvision == 0.28.0+cu132
- transformers == 4.41.2
