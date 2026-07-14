# Deep Learning — FMI Assignments

This repository contains my practical work for the FMI Deep Learning course. I used the assignments to compare transfer learning for image classification with sequence models for text.

## Homework 1: playing-card classification

The task is to classify card images into 53 classes. I fine-tuned pretrained **ResNet18** and **EfficientNet-B0** models instead of training a convolutional network from zero.

I chose transfer learning because the dataset is much smaller than ImageNet, while low-level visual features such as edges, shapes and textures are still useful. The main difficulty was that many classes differ only by a small suit symbol or number. Data augmentation helped, but too much cropping or rotation could also remove the details that separate two cards.

Saved notebook results:

- ResNet18: **92.83% test accuracy**;
- EfficientNet-B0: up to **97.36% validation accuracy** in the saved run.

## Homework 2: Emojify

The second assignment maps short sentences to emoji classes. It starts with averaged pretrained GloVe vectors as a baseline and then uses an **LSTM** model.

The averaged-vector model is simple and can generalize to words that were not present in the small training set. The LSTM is useful because it can preserve word order instead of reducing the whole sentence to one average vector. The difficult part was working with a very small dataset and keeping tokenization, unknown words and tensor shapes consistent.

## Repository structure

```text
hw1/Assignment_Image_Classification.ipynb  assignment description/setup
hw1/main.ipynb                             my ResNet/EfficientNet experiments
hw1/resnet18-f37072fd.pth                  saved model weights
hw2/Assignment_Sequence_Models.ipynb       GloVe and LSTM assignment
requirements.txt                           exported development environment
```

## How to run

The notebooks were developed with Kaggle downloads and GPU/Apple Silicon acceleration. Google Colab is the easiest option: upload a notebook, add your Kaggle API token when requested and run the cells in order.

For a minimal local setup:

```bash
git clone https://github.com/Darmanchev/deeplearning-fmi.git
cd deeplearning-fmi
python -m venv .venv
source .venv/bin/activate
pip install jupyter torch torchvision pandas numpy matplotlib kaggle
jupyter notebook
```

`hw1/main.ipynb` currently selects `mps` directly. Change the device to `cuda` or `cpu` when running on another machine.

## Current status and next steps

Both assignments and their saved outputs are present. The current `requirements.txt` is a full environment export with many unrelated packages and CUDA-specific versions, so it is not yet a clean reproducible setup. I would replace it with minimal dependencies, make device selection automatic, move repeated training code into functions, save the best checkpoint by validation loss and add final test metrics for every compared model.
