package org.tensorflow.lite.examples.detection.tflite;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.RectF;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.tensorflow.lite.examples.detection.tflite.Classifier.Recognition;

@RunWith(AndroidJUnit4.class)
public class ClassifierTest {
  private YoloV5Classifier detector;

  @Before
  public void setUp() throws IOException {
    detector = DetectorFactory.getDetector(
        InstrumentationRegistry.getInstrumentation().getTargetContext().getAssets(),
        "best-int8.tflite");
  }

  @After
  public void tearDown() {
    if (detector != null) detector.close();
  }

  @Test
  public void allRgbValuesRoundTripThroughTheBundledInputScale() {
    Bitmap frame = Bitmap.createBitmap(640, 640, Bitmap.Config.ARGB_8888);
    try {
      for (int i = 0; i <= 255; i++) frame.setPixel(i, 0, Color.rgb(i, 255 - i, 127));
      ByteBuffer bytes = detector.convertBitmapToByteBuffer(frame);
      for (int i = 0; i <= 255; i++) {
        assertEquals(i, bytes.get() & 255);
        assertEquals(255 - i, bytes.get() & 255);
        assertEquals(127, bytes.get() & 255);
      }
    } finally {
      frame.recycle();
    }
  }

  @Test(expected = IllegalArgumentException.class)
  public void rejectsWrongBitmapHeight() {
    Bitmap frame = Bitmap.createBitmap(640, 639, Bitmap.Config.ARGB_8888);
    try {
      detector.convertBitmapToByteBuffer(frame);
    } finally {
      frame.recycle();
    }
  }

  @Test(expected = IOException.class)
  public void reportsMissingModelAsInitializationFailure() throws IOException {
    YoloV5Classifier.create(
        InstrumentationRegistry.getInstrumentation().getTargetContext().getAssets(),
        "missing.tflite", "file:///android_asset/customclasses.txt", true, 640);
  }

  @Test(expected = IOException.class)
  public void rejectsUnknownModelBeforeLookingUpLabels() throws IOException {
    DetectorFactory.getDetector(
        InstrumentationRegistry.getInstrumentation().getTargetContext().getAssets(),
        "unrecognized.tflite");
  }

  @Test
  public void suppressionKeepsTheBestBoxForEachClass() {
    RectF box = new RectF(10, 10, 30, 30);
    ArrayList<Recognition> boxes = new ArrayList<>();
    Recognition car = new Recognition("1", "Car", 0.9f, box, 0);
    Recognition tram = new Recognition("2", "Tram", 0.8f, box, 5);
    boxes.add(new Recognition("3", "Car", 0.5f, box, 0));
    boxes.add(tram);
    boxes.add(car);
    ArrayList<Recognition> result = detector.nms(boxes);
    assertEquals(2, result.size());
    assertTrue(result.contains(car));
    assertTrue(result.contains(tram));
  }
}
