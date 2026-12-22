/*
 * Copyright 2020 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.tensorflow.lite.examples.detection;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.RectF;
import android.os.Build;
import android.os.SystemClock;
import android.util.Log;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import org.junit.After;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.examples.detection.env.Utils;
import org.tensorflow.lite.examples.detection.tflite.Classifier.Recognition;
import org.tensorflow.lite.examples.detection.tflite.DetectorFactory;
import org.tensorflow.lite.examples.detection.tflite.YoloV5Classifier;

/** Checks the packaged KITTI model independently of camera hardware and permissions. */
@RunWith(AndroidJUnit4.class)
public class DetectorTest {
  private static final String MODEL = "best-int8.tflite";
  private static final String[] LABELS = {
    "Car", "Pedestrian", "Van", "Cyclist", "Truck", "Tram", "Person_sitting"
  };
  private final AssetManager assets =
      InstrumentationRegistry.getInstrumentation().getTargetContext().getAssets();
  private YoloV5Classifier detector;
  private Bitmap image;

  @After
  public void tearDown() {
    if (detector != null) detector.close();
    if (image != null) image.recycle();
  }

  @Test
  public void modelAndLabelsMatchKittiExport() throws IOException {
    try (BufferedReader labels = new BufferedReader(
        new InputStreamReader(assets.open("customclasses.txt"), "UTF-8"))) {
      for (String expected : LABELS) assertEquals(expected, labels.readLine());
      assertEquals(-1, labels.read());
    }
    try (Interpreter model = new Interpreter(Utils.loadModelFile(assets, MODEL))) {
      assertEquals(1, model.getInputTensorCount());
      assertEquals(1, model.getOutputTensorCount());
      assertArrayEquals(new int[] {1, 640, 640, 3}, model.getInputTensor(0).shape());
      assertArrayEquals(new int[] {1, 25200, 5 + LABELS.length}, model.getOutputTensor(0).shape());
      assertEquals(DataType.UINT8, model.getInputTensor(0).dataType());
      assertEquals(DataType.UINT8, model.getOutputTensor(0).dataType());
      assertEquals(1f / 255, model.getInputTensor(0).quantizationParams().getScale(), 1e-8f);
      assertEquals(0, model.getInputTensor(0).quantizationParams().getZeroPoint());
      assertTrue(model.getOutputTensor(0).quantizationParams().getScale() > 0);
    }
  }

  private void loadExample() throws IOException {
    detector = DetectorFactory.getDetector(assets, MODEL);
    assertEquals(640, detector.getInputSize());
    // The sample is in the test APK, while the detector and labels are in the target APK.
    try (InputStream stream =
        InstrumentationRegistry.getInstrumentation().getContext().getAssets().open("bus.jpg")) {
      Bitmap original = BitmapFactory.decodeStream(stream);
      assertNotNull(original);
      image = Bitmap.createScaledBitmap(original, 640, 640, true);
      if (original != image) original.recycle();
    }
  }

  @Test
  public void factoryRunsTwiceOnTheSameImage() throws IOException {
    loadExample();
    List<Recognition> first = detector.recognizeImage(image);
    List<Recognition> second = detector.recognizeImage(image);
    assertTrue("No detections from the bundled model on bus.jpg", !first.isEmpty());
    assertEquals(first.size(), second.size());
    for (int i = 0; i < first.size(); i++) {
      Recognition result = first.get(i);
      assertEquals(LABELS[result.getDetectedClass()], result.getTitle());
      assertTrue(result.getConfidence() > detector.getObjThresh() && result.getConfidence() <= 1.01f);
      RectF box = result.getLocation();
      assertTrue(box.left >= 0 && box.top >= 0 && box.right <= 640 && box.bottom <= 640);
      assertTrue(box.width() > 0 && box.height() > 0);
      assertEquals(result.getTitle(), second.get(i).getTitle());
      assertEquals(result.getConfidence(), second.get(i).getConfidence(), 1e-5f);
      assertEquals(box, second.get(i).getLocation());
    }
  }

  @Test
  public void benchmarkCpu() throws IOException {
    assumeTrue("true".equals(InstrumentationRegistry.getArguments().getString("benchmark")));
    loadExample();
    detector.setNumThreads(1);
    for (int i = 0; i < 5; i++) detector.recognizeImage(image);
    long[] samples = new long[30];
    for (int i = 0; i < samples.length; i++) {
      long start = SystemClock.elapsedRealtimeNanos();
      detector.recognizeImage(image);
      samples[i] = SystemClock.elapsedRealtimeNanos() - start;
    }
    Arrays.sort(samples);
    Log.i("YoloBenchmark", String.format(Locale.US,
        "%s %s API=%d model=%s CPU threads=1 warmup=5 n=30 median_ms=%.2f p95_ms=%.2f",
        Build.MANUFACTURER, Build.MODEL, Build.VERSION.SDK_INT, MODEL,
        (samples[14] + samples[15]) / 2e6, samples[28] / 1e6));
  }
}
