# Running on the Jetson Xavier NX

The physical project device is a Jetson Xavier NX 16GB with L4T R35.6.4, Python 3.8.10 and TensorRT 8.5.2.2. The retained `nano.py` filename comes from the original project plan; the measured deployment uses Xavier NX. Existing `JETSON.md` is the historical Nano plan.

Use the board's existing TensorRT, PyCUDA and OpenCV bindings. The host training requirements are not Jetson requirements. TensorRT engine files must be rebuilt on the target board; the package therefore includes ONNX models and numerical references rather than copied engines.

From the extracted submission root, using the board's already working Python environment:

```bash
python3 -c "import tensorrt, pycuda.driver, cv2, numpy; print(tensorrt.__version__)"
bash deployment/build_jetson.sh s1
bash deployment/run_live.sh s1
```

If dependencies are in a virtual environment, set `PYTHON=/path/to/working/python` before the bash command. The new launchers resolve paths relative to the project directory and do not overwrite the existing `~/cw2` launchers on the board.

For the experimental V4 view:

```bash
bash deployment/build_jetson.sh v4
bash deployment/run_live.sh v4
```

Close the first camera window with Q or Esc before opening another. `--device /dev/video0` explicitly chooses a UVC capture node; omitting it searches UVC nodes. `bash deployment/run_live.sh preview` displays raw capture. `--seconds 20 --headless` is available for a short recorded-metrics run; it does not record a video. Logs are written below `nx_results/`.

The board-side desktop application shows input and overlay side by side. The optional laptop viewer can be started on the board with:

```bash
python3 frontend/web_ui.py --host 192.168.55.1 --engine artifacts/jetson/s1/S1_384_fp32.engine
```

With USB device networking connected, open `http://192.168.55.1:8765` on the laptop and select USB input. The desktop camera program must be closed first. This viewer uses the existing local device network; no cloud inference is involved.

FP32 passed the saved numerical alignment check. FP16 failed that check and is not the submitted runtime choice. Historical evidence is in `results/jetson/`. The refactored launch paths are syntax-checked on the host; target hardware must be present to run these commands again.
