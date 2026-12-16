# Team weights

Download (Google Drive, public): https://drive.google.com/drive/folders/19DYWgVa2R7JbFeP-Xz86O8vp49Hp_2fX?usp=sharing
The Drive folder is the `weights/` folder itself. Put the files under `weights/` with the layout below.
Check each file with `shasum -a 256 <file>` (macOS) or `sha256sum <file>` (Linux).

| File | Size (bytes) | SHA-256 | Trained on |
|---|---|---|---|
| weights/yolo/v1_EO_fold1/weights/best.pt | 20537380 | `8d6cf14cf8c4f4ddaba4220eee216d54dff81e862da5e818f82ad1ff043e5fb3` | Colab T4, 40 epochs, 1024 px, train folds 0+2 |
| weights/yolo/v1_EO_fold1/args.yaml | - | (training config, kept with the weights) | |
| weights/yolo/v1_IR_fold2/weights/best.pt | 101432380 | `2be54e44a8c93097a54b0c28e3e1cd05e29e1ba3e61c1c15a88e2e2aadde959a` | Apple M5 MPS, best of epochs 1-48 (epoch 12), 640 px, train folds 0+1 |
| weights/yolo/v1_IR_fold2/args.yaml | - | (training config, kept with the weights) | |
| weights/crop_clf/EO_convnext_tiny/fold0_best.pt | 111369607 | `6cb4d5b3f389eded1619152d7e42b132eb51265caa610264242a5ea3b69136b5` | Colab T4, 15 epochs per fold |
| weights/crop_clf/EO_convnext_tiny/fold1_best.pt | 111369607 | `4601cef2d3fc14992605921501ffe2041e010f183c89a845e28b8c03a19cccff` | Colab T4, 15 epochs per fold |
| weights/crop_clf/EO_convnext_tiny/fold2_best.pt | 111369607 | `f456e2139c61adaca17c0b9aeb8230959f5bfe0fdc5e3550afc0324692150541` | Colab T4, 15 epochs per fold |
| weights/crop_clf/IR_convnext_tiny/fold0_best.pt | 111369607 | `862b3bff2da9846ead0fa063d1f20a301c2ef57283cbd3bb0157edc00f2dce46` | Colab T4, 15 epochs per fold |
| weights/crop_clf/IR_convnext_tiny/fold1_best.pt | 111369607 | `800cc237b47416dc00859532a06ff5dee2dfcbd0a5646e59d324efedc1f41673` | Colab T4, 15 epochs per fold |
| weights/crop_clf/IR_convnext_tiny/fold2_best.pt | 111369607 | `4c73e7c0a6872c6777f01bcc966073a2f482235db7c4ce8a54a934b2d79623cd` | Colab T4, 15 epochs per fold |
| weights/crop_clf/EO_convnext_tiny/summary.json | 206 | `aadd3672b703d67467029d1845845e090b1011cc6ba304d113e9d56f0f3edf0a` | Colab T4, 15 epochs per fold |
| weights/crop_clf/IR_convnext_tiny/summary.json | 206 | `4de7e94c2a07f23c96639d0f5666fba5a7fe5f956ebdc866fdfe6ded407dc845` | Colab T4, 15 epochs per fold |

The IR logistic-regression model is small and lives in the repository: `configs/hotspot_clf_v2.json`.
The official PRB-FPN-CSP and Qwen2.5-0.5B SFT weights come with the official baseline (AIdea data tab). They are not redistributed here.
