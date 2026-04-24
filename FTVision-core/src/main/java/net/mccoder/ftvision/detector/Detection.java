package net.mccoder.ftvision.detector;

import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;

public class Detection {
    public int cx, cy;
    public float radius;
    public float circularity;
    public float area;

    public Detection(int cx, int cy, float radius, float circularity, float area) {
        this.cx = cx;
        this.cy = cy;
        this.radius = radius;
        this.circularity = circularity;
        this.area = area;
    }

    public static List<Detection> detectBalls(Mat heatmap8U, float minCircularity, float minArea) {
        List<Detection> detections = new ArrayList<>();

        // 1. Threshold the heatmap
        Mat thresh = new Mat();
        Imgproc.threshold(heatmap8U, thresh, 0, 255,
                Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU);

        // 2. Find contours
        List<MatOfPoint> contours = new ArrayList<>();
        Imgproc.findContours(thresh, contours, new Mat(),
                Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

        for (MatOfPoint contour : contours) {
            double area = Imgproc.contourArea(contour);
            if (area < minArea) continue;   // filter tiny noise

            // 3. Fit minimum enclosing circle
            Point center = new Point();
            float[] radius = new float[1];
            Imgproc.minEnclosingCircle(new MatOfPoint2f(contour.toArray()), center, radius);

            // 4. Compute circularity
            double perimeter = Imgproc.arcLength(new MatOfPoint2f(contour.toArray()), true);
            if (perimeter == 0) continue;

            float circularity = (float)(4 * Math.PI * area / (perimeter * perimeter));

            if (circularity < minCircularity) continue;

            // 5. Add detection
            detections.add(new Detection(
                    (int)center.x,
                    (int)center.y,
                    radius[0],
                    circularity,
                    (float)area
            ));
        }

        return detections;
    }
}
