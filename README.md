# Android YOLO

An end-to-end computer-vision project that fine-tunes **YOLOv5n on KITTI**, exports the trained detector to **INT8 TensorFlow Lite**, and runs it inside an **Android camera application**.

The point of the project is the full path from training to on-device inference rather than model training alone.

## Pipeline

```mermaid
flowchart LR
    D[KITTI 2D detection data]
    T[YOLOv5n fine-tuning]
    V[Validation]
    E[INT8 TFLite export]
    A[Android assets]
    I[TensorFlow Lite inference]
    C[Camera detections + tracking]

    D --> T --> V --> E --> A --> I --> C
```

## What this project demonstrates

- preparing KITTI annotations for a YOLO training pipeline
- fine-tuning a COCO-pretrained YOLOv5n detector
- monitoring training with experiment tooling
- validating and exporting the trained model
- INT8 TensorFlow Lite packaging for mobile inference
- integrating a custom detector and class set into an Android application
- running live camera detection with selectable CPU / GPU / NNAPI execution

## Model

**Base model:** YOLOv5n pretrained on COCO  
**Dataset:** KITTI 2D object detection  
**Training:** 155 epochs, batch size 16  
**Mobile artifact:** `best-int8.tflite`  
**Input size:** 640 × 640

The Android artifact is configured for these custom classes:

```text
Car
Pedestrian
Van
Cyclist
Truck
Tram
Person_sitting
```

The exported INT8 model is stored directly in:

```text
android/app/src/main/assets/best-int8.tflite
```

## Training workflow

The complete experimentation path is captured in:

[`yolov5/YOLO_setup.ipynb`](yolov5/YOLO_setup.ipynb)

It covers dataset preparation, training, validation, and export.

Training was run on a GPU-enabled environment and monitored with experiment tooling.

![Training process](media/desktop_recording.ogv.gif)

## Android inference

The Android application loads the TensorFlow Lite detector from the app assets and runs object detection on camera frames.

The inference path:

1. reads a camera frame
2. transforms it to the detector input size
3. runs TensorFlow Lite inference
4. filters detections by confidence
5. maps boxes back to the preview coordinate system
6. feeds accepted detections into the on-screen tracker

The application exposes runtime choices for:

- CPU
- GPU
- NNAPI
- inference thread count

This makes the repository useful not only as a training exercise, but also as an example of adapting a vision model for constrained client-side inference.

## Verify the Android detector

The [Android detector workflow](.github/workflows/android.yml) checks the assets, builds both APKs and runs the CPU tests on an API 28 x86_64 emulator for pull requests that touch the Android project or its fixtures.

From the repository root, run the offline checks with Python 3. They verify the model and test image checksums and compare the seven Android labels against the numbered classes in [kitti.yaml](yolov5/kitti.yaml).

```sh
python3 android/verify_assets.py -v
```

For the legacy Android build, use JDK 8 with the checked-in Gradle 5.4.1 wrapper. Set `ANDROID_HOME` to an Android SDK containing platform 28, Build Tools 28.0.3 and platform-tools. Install SDK packages with a current SDK Manager before switching to JDK 8. The first build needs network access to resolve dependencies.

```sh
cd android
sh gradlew --no-daemon :app:assembleDebug :app:assembleDebugAndroidTest
adb devices
sh gradlew --no-daemon :app:connectedDebugAndroidTest
```

The connected tests need an Android device or emulator (API 28 is a useful baseline). They run on CPU without opening a camera. They check the label order, RGB quantization, class-wise suppression and repeated inference through `DetectorFactory`. The YOLOv5 [bus example](yolov5/data/images/bus.jpg) is a smoke-test input in the test APK. Detection counts on it do not measure KITTI accuracy.

The INT8 export exposes **UINT8** tensors to Java. Input is RGB `[1, 640, 640, 3]` with scale 1/255 and zero point 0. Output is `[1, 25200, 12]` with four box coordinates, objectness and seven class scores per candidate.

### Measure CPU latency on a device

From `android/`, run the optional timing test with a single device attached. Keep the screen on and let the device cool between runs.

```sh
sh gradlew --no-daemon :app:connectedDebugAndroidTest \
  -Pandroid.testInstrumentationRunnerArguments.class=org.tensorflow.lite.examples.detection.DetectorTest#benchmarkCpu \
  -Pandroid.testInstrumentationRunnerArguments.benchmark=true
adb logcat -d -s YoloBenchmark:I | tail -n 1
```

Use the timestamp to check that the log line belongs to this run. Record the device, Android API level, commit and reported median and p95 in milliseconds. The test warms up five times and measures 30 calls to `recognizeImage` on one CPU thread in the debug APK. This includes RGB conversion, inference and postprocessing. Image loading, resizing, camera capture and display are outside the timed interval.

## Project scope and attribution

The project connects KITTI preparation, YOLOv5n fine-tuning, INT8 export and the Android adapter for the seven KITTI classes. The training and export tools under [yolov5/](yolov5/) come from [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5). See the [vendored license](yolov5/LICENSE). The camera, tracking and inference code builds on the TensorFlow Lite object detection example. The TensorFlow source files retain their Apache 2.0 notices.

Relevant code:

- [`DetectorActivity.java`](android/app/src/main/java/org/tensorflow/lite/examples/detection/DetectorActivity.java)
- [`DetectorFactory.java`](android/app/src/main/java/org/tensorflow/lite/examples/detection/tflite/DetectorFactory.java)
- [`customclasses.txt`](android/app/src/main/assets/customclasses.txt)

## Repository structure

```text
.
├── android/                    # Android/TensorFlow Lite application
│   └── app/src/main/
│       ├── assets/             # exported model + labels
│       └── java/               # detector, camera and tracking code
├── media/                      # training visualization
├── yolov5/
│   ├── YOLO_setup.ipynb       # data → train → validate → export workflow
│   └── ...                    # YOLOv5 training/export code
└── README.md
```

## Current limitations

This 2023 portfolio project uses a legacy Android stack.

- CI does not run training or test the camera, GPU or NNAPI on physical devices.
- There is no committed benchmark comparing latency, memory, and detection quality before vs. after quantization.
- The media artifact shows the training workflow; a polished on-device demo recording is not currently included.

## Stack

**ML/CV:** Python, PyTorch, YOLOv5, KITTI  
**Deployment:** TensorFlow Lite, INT8 quantization  
**Mobile:** Android, Java  
**Experimentation:** Jupyter, TensorBoard / Weights & Biases
