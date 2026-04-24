/*
 *
 * Copyright 2026 MC_Coder (mccoderdev)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */

package net.mccoder.ftvision.detector;

import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;

public class Peak {

    public int x, y;
    public float value;

    public Peak(int x, int y, float value) {
        this.x = x;
        this.y = y;
        this.value = value;
    }

    public static List<Peak> findLocalMaxima(Mat heatmapFloat, float threshold) {
        int rows = heatmapFloat.rows();
        int cols = heatmapFloat.cols();
        int size = rows * cols;

        // 1. Pull entire Mat into a float[] (FAST)
        float[] data = new float[size];
        heatmapFloat.get(0, 0, data);

        // 2. Dilate using OpenCV (still fast)
        Mat dilated = new Mat();
        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
        Imgproc.dilate(heatmapFloat, dilated, kernel);

        float[] dil = new float[size];
        dilated.get(0, 0, dil);

        // 3. Local maxima detection on raw arrays (FAST)
        List<Peak> peaks = new ArrayList<>();

        for (int i = 0; i < size; i++) {
            float v = data[i];
            if (v == dil[i] && v > threshold) {
                int y = i / cols;
                int x = i % cols;
                peaks.add(new Peak(x, y, v));
            }
        }

        return peaks;
    }

}
