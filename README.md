# Explainable Transfer Learning for Steel Surface Defect Classification

Code for my paper "Explainable Transfer Learning for Steel Surface Defect Classification".

This is a university project.

[[Paper]](paper/paper.pdf) [[Weights]](https://github.com/dohyunkjuly/steel-defect-classification/releases) [[Web prototype]](web/)

![Grad-CAM of ConvNeXt-Tiny on one test image per class](assets/gradcam_convnext_tiny.png)

Grad-CAM heatmaps of ConvNeXt-Tiny on one test image per class. The white boxes are the labelled defects.

## Introduction

This project classifies six types of steel surface defects on the NEU-DET dataset (1,800 images).
I compare a small CNN trained from scratch with two ImageNet-pretrained models, EfficientNetV2-S and ConvNeXt-Tiny.

Besides accuracy, I look at:

- frozen, partial and full fine-tuning of the pretrained models
- four augmentation strengths
- robustness to noise, blur, low contrast, darker images and JPEG compression
- whether Grad-CAM and SHAP heatmaps point at the labelled defect boxes
- a web prototype that classifies an image and shows the heatmap

Every model is trained on three seeds (42, 123, 2026), each with its own stratified 70/15/15 split.

## Results

Test set, mean ± std over the three seeds. Latency is one image on the training GPU.

| Model | Accuracy | Macro-F1 | Latency (ms) | Size (MB) | Params (M) |
|---|---|---|---|---|---|
| Custom CNN | 0.9864 ± 0.0092 | 0.9864 ± 0.0093 | 0.38 | 4.5 | 1.18 |
| EfficientNetV2-S | 0.9951 ± 0.0035 | 0.9950 ± 0.0035 | 4.00 | 77.8 | 20.19 |
| ConvNeXt-Tiny | 0.9914 ± 0.0063 | 0.9914 ± 0.0063 | 1.77 | 106.2 | 27.82 |

Fine-tuning strategy (macro-F1):

| Model | Frozen | Partial | Full |
|---|---|---|---|
| EfficientNetV2-S | 0.8936 ± 0.0125 | 0.9803 ± 0.0125 | 0.9950 ± 0.0035 |
| ConvNeXt-Tiny | 0.9790 ± 0.0142 | 1.0000 ± 0.0000 | 0.9914 ± 0.0063 |

Robustness (macro-F1 averaged over the five corruptions, and the average accuracy drop):

| Model | Clean | Severity 1 | Severity 2 | Severity 3 | Avg accuracy drop |
|---|---|---|---|---|---|
| Custom CNN | 0.9864 | 0.7706 | 0.5102 | 0.3310 | 0.3930 |
| EfficientNetV2-S | 0.9950 | 0.7362 | 0.6189 | 0.4863 | 0.3431 |
| ConvNeXt-Tiny | 0.9914 | 0.8603 | 0.6445 | 0.4213 | 0.3094 |

Heatmaps against the labelled boxes (60 test images of seed 42, 10 per class). SHAP samples randomly, the row below is one run with `--shap-seed 42`:

| Method | Model | Inside-box ratio | Pointing hit rate |
|---|---|---|---|
| Grad-CAM | Custom CNN | 0.5111 | 0.8333 |
| Grad-CAM | EfficientNetV2-S | 0.3992 | 0.6667 |
| Grad-CAM | ConvNeXt-Tiny | 0.5280 | 0.4333 |
| SHAP | ConvNeXt-Tiny | 0.4458 | 0.5000 |

The files behind these tables (metrics, training history, confusion matrix and test predictions of every run) are in [results/](results/), together with the paper's [tables](results/tables) and [figures](results/figures).

## Preparation

### Installation

```bash
git clone https://github.com/dohyunkjuly/steel-defect-classification.git
cd steel-defect-classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch 2.12 and timm 1.0.27.

### Dataset

Download NEU-DET (for example from [Kaggle](https://www.kaggle.com/datasets/rdsunday/neu-urface-defect-database)) and put it under `data/NEU-DET`:

```
data/NEU-DET/
  IMAGES/        crazing_1.jpg ...
  ANNOTATIONS/   crazing_1.xml ...
```

Other folder layouts also work, the images are found by file name. The scripts that read the dataset also take `--data-root /path/to/NEU-DET`.

The splits used in the paper are in [data/splits](data/splits). `python -m tools.make_splits` rebuilds the same files from the dataset.

### Pretrained models

| File | Model | Seed | Test accuracy |
|---|---|---|---|
| `custom_cnn_seed42.pt` (in this repo) | Custom CNN | 42 | 0.9963 |
| [custom_cnn_seed123.pt](https://github.com/dohyunkjuly/steel-defect-classification/releases/download/v1.0/custom_cnn_seed123.pt) | Custom CNN | 123 | 0.9889 |
| [custom_cnn_seed2026.pt](https://github.com/dohyunkjuly/steel-defect-classification/releases/download/v1.0/custom_cnn_seed2026.pt) | Custom CNN | 2026 | 0.9741 |
| [efficientnetv2_s_seed123.pt](https://github.com/dohyunkjuly/steel-defect-classification/releases/download/v1.0/efficientnetv2_s_seed123.pt) | EfficientNetV2-S | 123 | 1.0000 |
| [convnext_tiny_seed42.pt](https://github.com/dohyunkjuly/steel-defect-classification/releases/download/v1.0/convnext_tiny_seed42.pt) | ConvNeXt-Tiny | 42 | 1.0000 |

Put the files in `pretrained/`. The results of all 39 runs are in `results/`.

## Demo

```bash
python demo.py --image samples/scratches_100.jpg
python demo.py --image samples/inclusion_101.jpg --model convnext_tiny --weights pretrained/convnext_tiny_seed42.pt
```

Prints the class probabilities and saves the image next to its Grad-CAM heatmap in `demo_output.png`.

## Evaluation

```bash
python test.py --model convnext_tiny --weights pretrained/convnext_tiny_seed42.pt --seed 42
```

`--seed` picks the split. A checkpoint should be tested on the split of its own seed, otherwise some test images were in its training set.

## Training

```bash
python main.py --config configs/main_comparison.yaml        # 3 models x 3 seeds
python main.py --config configs/augmentation_ablation.yaml  # ConvNeXt-Tiny, 4 augmentation policies
python main.py --config configs/finetuning_ablation.yaml    # frozen / partial / full
```

One run only:

```bash
python main.py --config configs/main_comparison.yaml --models custom_cnn --seeds 42
```

Output goes to `runs/<config name>/<model>__<augmentation>__<strategy>__seed<seed>/` with `best.pt`, `metrics.json`, `history.csv`, `confusion_matrix.csv` and `test_predictions.csv`.
Finished runs are skipped when the command is started again.

Training uses AdamW, ReduceLROnPlateau and early stopping on the validation macro-F1 (patience 15, at most 80 epochs). Mixed precision is used on a GPU.

## Robustness and explainability

```bash
python -m tools.eval_robustness --weights-dir pretrained
python -m tools.eval_gradcam --weights-dir pretrained
python -m tools.eval_shap --weights-dir pretrained
```

`--weights-dir` can also be a training output folder such as `runs/main_model_comparison`. Models without a checkpoint for the seed are skipped.

## Tables and figures

```bash
python -m tools.make_tables     # results/tables
python -m tools.make_figures    # results/figures
```

Both read the saved files in `results/`. Use `--results runs` to build them from your own runs instead.

## Web prototype

A small game in FastAPI and Next.js: you guess the defect, then the model does, and you see where it looked.
See [web/](web/) for how to run it.

![Web prototype](assets/reveal.png)

## License

[MIT](LICENSE). The NEU-DET dataset belongs to its authors (K. Song and Y. Yan, Northeastern University).
