## Dataset

| File | Description |
| --- | --- |
| `dataset.csv` | Full dataset. |
| `dataset_nocode.csv` | Dataset with code snippets removed. |

Each sample contains the post text together with its category label, where the label is one of six classes: `model`, `tensor`, `training`, `gpu`, `api`, and `Others`.

The time-split dataset is provided under `reconstruct_dataset/time/`:

| File | Description |
| --- | --- |
| `reconstruct_dataset/time/trainval_dataset.csv` | Training and validation split. |
| `reconstruct_dataset/time/test_dataset.csv` | Test split. |

For RQ3, the script for removing words and phrases from the dataset is provided in `construct_remove_datasets.py`.

## Experiments

The main entry point is `train_berts.py`.

The implementations of the TF-IDF and Word2Vec baselines are provided in `train_tfidf_word2vec.py`.

The script for sending API requests to the LLM baselines is provided in `llm.py`.

### Configuration

Before running the code, set the following options in the `if __name__ == "__main__":` block of `train_berts.py`:

- `exp_data_dir`: an absolute path to the directory where experiment results are stored.
- `NOCODE`: dataset selection.
  - `True`: use `dataset_nocode.csv`.
  - `False`: use `dataset.csv`.

Set the following options in the `main()` function of `train_berts.py`:

- `dataset_split_method`: dataset splitting strategy.
  - `random`: random split.
  - `time`: time split.
- `model_name`: the backbone model, one of `sobert`, `codebert`, `roberta`, or `codeT5`.

### Run

```bash
python train_berts.py
```

## Download

The pretrained backbone models and the original dataset are available on [Google Drive](https://drive.google.com/file/d/1WFKmH9_02F_-9Fq2ucb8MEVY22TXUBw-/view?usp=drive_link).

After downloading and extracting the archive, place the `basemodels` and `posts_600` folders in the root directory of this project.

## Requirements

- `torch==2.13.0+cu132`
- `torchvision==0.28.0+cu132`
- `transformers==4.41.2`