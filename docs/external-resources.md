# External resources ledger (rule 4)

Every resource beyond the organizer dataset must be declared in the final report. Add a row the first time a resource is used.

| Name | Type (data / model / package) | Source URL | License | How it is used | First used (date, experiment) |
|---|---|---|---|---|---|
| shapely 2.2 | package | https://pypi.org/project/shapely/ | BSD-3-Clause | polygon geometry in the local scorer | 2026-11-15, split-and-scorer |
| numpy 2.5 | package | https://pypi.org/project/numpy/ | BSD-3-Clause | arrays | 2026-11-15, split-and-scorer |
| opencv-python-headless 5.0 | package | https://pypi.org/project/opencv-python-headless/ | Apache-2.0 | image I/O, contours, minAreaRect | 2026-11-15, split-and-scorer |
| pillow 13.0 | package | https://pypi.org/project/pillow/ | MIT-CMU | image I/O | 2026-11-15, split-and-scorer |
| pytest 9.2 (dev) | package | https://pypi.org/project/pytest/ | MIT | scorer tests | 2026-11-15, split-and-scorer |
| torch 2.15 | package | https://pypi.org/project/torch/ | BSD-3-Clause | training and inference | 2026-11-15, yolo v1 |
| ultralytics 8.4 | package | https://pypi.org/project/ultralytics/ | AGPL-3.0 | YOLO-seg training and inference (telemetry disabled) | 2026-11-15, yolo v1 |
| YOLO11s-seg COCO weights (yolo11s-seg.pt) | model | https://github.com/ultralytics/assets/releases | AGPL-3.0 | pretrained initialization of the module segmenter | 2026-11-15, yolo v1 |
| bert-score 0.3.12 | package | https://pypi.org/project/bert-score/ | MIT | local F1_TEXT estimate (platform settings) | 2026-11-15, split-and-scorer |
| transformers 4.57.6 | package | https://pypi.org/project/transformers/ | Apache-2.0 | backend for bert-score | 2026-11-15, split-and-scorer |
| bert-base-chinese | model | https://huggingface.co/google-bert/bert-base-chinese | Apache-2.0 | local F1_TEXT estimate only (same model as the platform scorer) | 2026-11-15, split-and-scorer |
| Google Colab (GPU runtime) + Google Drive | service | https://colab.research.google.com | Google terms of service | EO YOLO and ConvNeXt training (the IR YOLO weights used in the final pipeline were trained locally on Apple MPS on 2026-11-15); data kept in the team's private Drive under the NDA | 2026-11-16, colab migration |
| google-colab-cli 0.8.0 (`colab`) | tool | https://github.com/googlecolab/google-colab-cli | Apache-2.0 | drives Colab GPU sessions from the terminal (create VM, upload code, run training, download results); not part of the shipped pipeline | 2026-11-16, colab migration |
| scikit-learn 1.9.1 | package | https://pypi.org/project/scikit-learn/ | BSD-3-Clause | IR hotspot module classifier on relative intensity features (logistic regression, C 0.1, balanced) | 2026-11-17, hotspot-features |
| Official baseline code (aicup_pv_baseline: PRB-FPN/YOLOv7 code, reason/ describe+snap) | code | organizer-provided (AIdea data tab) | prb/: GPL-3.0; rest per organizer | PRB inference on test EO/IR, root-cause prompt builder and snap | 2026-11-20, v5 |
| PRB-FPN-CSP official weights (prb/runs/train/pv/weights/best.pt) | model | organizer-provided | per organizer | main module/anomaly detector (not retrained) | 2026-11-20, v5 |
| Qwen2.5-0.5B-Instruct, organizer SFT weights (weights/qwen_reason) | model | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct (base) | Apache-2.0 | root-cause text generation (greedy, snap) | 2026-11-20, v5 |
| ConvNeXt-Tiny ImageNet-1K weights (torchvision DEFAULT) | model | https://pytorch.org/vision/stable/models.html | BSD-3-Clause | init of 6-channel crop classifiers (EO crack, IR hotspot) | 2026-11-20, v4 |
| torchvision 0.29.2 | package | https://pypi.org/project/torchvision/ | BSD-3-Clause | ConvNeXt model and weights | 2026-11-20, v4 |
