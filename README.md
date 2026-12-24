# PS-TTA-OCR

This repository contains the official implementation of the paper submitted to *Expert Systems with Applications*:

> **Prototype-guided tuning and reliability-aware test-time adaptation for robust optical character recognition on manufacturing equipment displays**

## Repository structure

```
├── src/
│   ├── module/
│   │   ├── dataloader.py           # Dataset loading and preprocessing
│   │   ├── model.py                # Prototypical network with a ResNet-18 backbone
│   │   ├── pgat.py                 # Prototype-guided adversarial tuning (PGAT)
│   │   └── durat.py                # Reliability-aware test-time adaptation (DuRAT)
│   ├── train.py                    # Pre-deployment tuning using PGAT
│   └── evaluate.py                 # Test-time adaptation and evaluation using DuRAT
└── README.md
```

## Experimental workflow

1. Prepare RGB digit crops resized to 64 × 64 pixels. Estimate channel-wise normalization statistics from the labeled target set and apply them to both the labeled set and the test stream.
2. Load the source-pretrained model and fixed source prototypes. Run PGAT on the labeled target set.
3. Initialize DuRAT from the checkpoint of 2. In the main experiments, each shuffled minibatch contains up to 64 samples. Perform five adaptation steps before predicting the labels of the current minibatch. Carry the updated parameters forward to the next minibatch.

## Data and model availability

The trained model weights and datasets are not uploaded due to file size limits and are available upon reasonable request.

The KAMP and SevenSeg datasets are publicly available at the following links:

- [KAMP](https://www.kamp-ai.kr/aidataDetail?AI_SEARCH=&page=1&DATASET_SEQ=1&DISPLAY_MODE_SEL=CARD&EQUIP_SEL=&GUBUN_SEL=&FILE_TYPE_SEL=&WDATE_SEL=)
- [SevenSeg](https://universe.roboflow.com/labmonitor/7-segment-digit-number-display)

The Oven dataset are collected in-house and is available upon reasonable request.
