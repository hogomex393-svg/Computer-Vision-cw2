# Team 10 透明物体分割提交版

项目在 Jetson Xavier NX 16GB 上处理 USB 摄像头画面，逐像素区分透明物件与玻璃设施，并在原图上叠加结果。绿色表示透明物件，橙色表示透明设施。

## 交给老师的内容

[完整源码包](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_sourcecode.zip) 解压后包含 S1 与 V4 模型，可按根目录 README 运行。演示视频单独提交为 `Team10_demo.mp4`，GitHub 仓库中的副本位于 `media/Team10_demo.mp4`。现场英文讲解稿在 `presentation/Team10_Live_Demo_Script.docx`，每人一页，附中文动作提示。

如果直接克隆 GitHub，先把 [运行模型包](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_runtime_models.zip) 解压到仓库根目录。完整源码 ZIP 已经含有这些模型，不需要重复下载。

## 最短运行路径

电脑上先按英文 README 安装 CPU 依赖，再运行：

```bash
python project.py demo --model models/S1_384.onnx --source demo/images --out artifacts/cpu_preview
```

Jetson 上使用已有的兼容环境：

```bash
bash deployment/build_jetson.sh s1
bash deployment/run_live.sh s1
```

要看 V4，把 `s1` 换成 `v4`。同时只打开一个相机程序。[板端与电脑浏览器界面说明](docs/XAVIER_NX.md)。

## 研究结果怎么理解

S0–S3 是边界监督与知识蒸馏的四组受控实验。S1 按验证集成绩选择，测试 mIoU 约 87.586%，S3 的测试分数略高。V4 是后续少量实拍局部标签适配，不属于这四组正式消融，也没有在所有新场景里稳定优于 S1。

实际平台是 Xavier NX。旧文件名 `nano.py` 沿用项目最初命名，它提供共享 TensorRT 功能，不表示最终在 Nano 上测得这些指标。13.62 FPS 来自 S1 的短时摄像头测试，15.60 ms 是纯 GPU 推理耗时。[结果说明](docs/RESULTS_SUMMARY.md)。

源码包包含视频制作代码与旁白素材。重制视频时需要另下载[原始录屏输入](https://github.com/hogomex393-svg/Computer-Vision-cw2/releases/download/team10-submission-2026-11-28/Team10_recorded_input.mp4)，保存到 `video-production/public/demo_video.mp4`。进入 `video-production` 后运行 `npm ci` 和 `npm run render`。

明天无需讲完整视频。按[五分钟现场流程](docs/LIVE_DEMO.md)展示杯子，再讲同源对比，最后展示窗户和板卡即可。组员分工与代码导航见[英文首页](README.md)。
