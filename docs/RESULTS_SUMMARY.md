# What the experiments show

The task is three-class semantic segmentation. The classes are background, transparent things and transparent stuff. Public benchmark results use an audited Trans10K v1 split with 4,990 training images, 999 validation images and 4,428 test images. Each main model was trained for 20 epochs with seed 42.

| Model | Boundary supervision | Teacher distillation | Validation mIoU | Test mIoU |
|---|---|---|---:|---:|
| S0 | No | No | 87.283% | 87.478% |
| S1 | Yes | No | 88.410% | 87.586% |
| S2 | No | Yes | 87.720% | 87.474% |
| S3 | Yes | Yes | 88.106% | 87.689% |

S1 was selected by validation performance. S3 has the slightly higher test score. The S1–S0 test difference is about 0.108 percentage points in this run. Full-precision values and conditions are in `results/final/results.json`. The actual recorded training configurations are in `configs/measured/`; they include the selected distillation temperature 2 and KL weight 0.25. The initial search configurations remain in `configs/`.

The student uses MobileNetV3-Large and 64-channel multiscale fusion. Boundary supervision adds a training-only head, weighted by 0.2. The teacher is SegFormer-B2 and is not exported to the board.

The S1 short live test processed 273 frames in about 20.04 seconds, approximately 13.62 application FPS. Mean GPU inference was 15.60 ms. These measurements have different scopes and are not interchangeable. The video contains slowed recorded sections for explanation and is not itself the timing benchmark.

V4 is a later camera adaptation from S1, trained on partial interior rectangles in three images for 300 steps. Its encoder is unchanged. It updates the last decoder refinement and classifier. Four new recordings, 480 frames in total, were retained for qualitative comparison. The outputs are close in some scenes and opaque-background errors remain. These unlabelled clips provide examples of behaviour rather than a new whole-image accuracy score. Evidence is in `results/camera/`.
