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
