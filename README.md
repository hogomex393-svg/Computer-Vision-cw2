# Team 10 · Lightweight Transparent Object Segmentation

We segment transparent regions pixel by pixel and display their masks over a USB camera image. The working system runs locally on a **Jetson Xavier NX 16GB** using **TensorRT FP32**. Cups are shown in green; glass installations such as windows are shown in orange.

**Start here:** [complete submission ZIP](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_sourcecode.zip), [demonstration video](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_demo.mp4), [five-minute live script](presentation/Team10_Live_Demo_Script.docx). [中文说明](README_zh.md).

The complete source ZIP contains the code, S1/V4 runtime models and narration assets. The final film is a separate submission file. A Git clone contains the source and final film; download and extract the [runtime models ZIP](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_runtime_models.zip) into the repository root before inference.

![Project cover](media/cover.png)

## Try the model on a computer

Use the tested host Python 3.13 environment. The pinned CPU dependencies are separate from the Jetson environment.

```bash
python -m venv .venv
# Activate .venv, then run:
python -m pip install -r requirements-cpu.txt
python project.py demo --model models/S1_384.onnx --source demo/images --out artifacts/cpu_preview
```

The output is written to `artifacts/cpu_preview`. Add `--show` for an OpenCV window. For V4 replace the model path with `adaptation/partial-occlusion-region-v4/S1_occlusion_region_v4_384.onnx`.

## Run the camera on Xavier NX

Use the board's existing Python with TensorRT, PyCUDA and OpenCV. Build and numerically check an engine on that same board:

```bash
bash deployment/build_jetson.sh s1
bash deployment/run_live.sh s1
```

Use `v4` instead of `s1` for the experimental camera-adapted model. Close one camera window before opening another. [Board setup and laptop viewer](docs/XAVIER_NX.md) explains the environment and the optional browser interface.

## What changed in the model

The student combines MobileNetV3-Large with a lightweight multiscale decoder. We study a training-only boundary loss and output distillation from SegFormer-B2. S0–S3 form the controlled ablation. V4 is a separate partial-label adaptation for real camera scenes.

| Version | Meaning | Test mIoU |
|---|---|---:|
| S0 | Student baseline | 87.478% |
| S1 | Boundary supervision | 87.586% |
| S2 | Distillation | 87.474% |
| S3 | Boundary supervision and distillation | 87.689% |

S1 was selected using validation results. In a short S1 camera test the full application processed **13.62 FPS**; mean GPU inference was **15.60 ms**. V4 is demonstrated as a scene-adaptation candidate, with remaining background and occlusion errors. [Experiment details and measured outcomes](docs/RESULTS_SUMMARY.md).

## Where the code is

| Location | Purpose |
|---|---|
| `models.py`, `learning.py`, `data.py` | Model definition and training |
| `project.py`, `configs/` | Audit, training and evaluation commands |
| `runtime.py`, `nano.py` | Shared preprocessing and TensorRT execution |
| `deployment/` | USB camera application and portable launchers |
| `adaptation/` | Partial labels, V4 fitting and diagnostic utilities |
| `frontend/` | Optional laptop browser viewer |
| `results/final/`, `results/jetson/` | Saved experiment and hardware evidence |
| `video-production/` | Remotion code with bilingual narration timing |
| `media/`, `presentation/` | Final film and live speaking script |

For full training see [host reproduction](docs/TRAINING_GUIDE.md). The public dataset is [Trans10K v1](https://xieenze.github.io/projects/TransLAB/TransLAB.html); the dataset and installed environments are not bundled.

## Rebuild the narrated film

For video rendering, download [the recorded input](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_recorded_input.mp4) and save it as `video-production/public/demo_video.mp4`.

```bash
cd video-production
npm ci
npm run render
```

The renderer was used on Windows with Chrome and Node 24. Adjust the browser path in `render-narrated.cjs` on another system. English narration uses the selected Katie voice; English captions appear above Chinese captions. The final film is approximately 4 minutes 8 seconds. [On-site demonstration sequence](docs/LIVE_DEMO.md).

## Team

| Member | Contribution | Main work |
|---|---:|---|
| Zhou Yuxi | 33.3% | Physical deployment and system demonstration |
| Chen Yuxi | 33.3% | Physical deployment and camera evaluation |
| Zhou Siyu | 33.3% | Model testing and adjustment |

Contributions are equal; the percentages are displayed to one decimal place. Earlier planning documents are retained for traceability; this README and the Xavier NX instructions describe the final submission.
