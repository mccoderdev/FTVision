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

package net.mccoder.ftvision.processors;

import org.firstinspires.ftc.robotcore.external.Telemetry;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.openftc.easyopencv.OpenCvPipeline;

import java.util.ArrayList;
import java.util.List;

public class ColorScanner extends OpenCvPipeline {

    private int rows;
    private int cols;

    private Mat purpleMask;

    @Deprecated
    public Point firstBall = null;

    public boolean detectsBall = false;
    private List<Point> detectedPoints = new ArrayList<>();

    private long lastDetectionTime = 0;
    private Point predictedLocation = null;

    public boolean canDetect = false;

    final int minXPosition;
    final int minYPosition;

    public Point detection;

    public ColorScanner(int minXPosition, int minYPosition) {
        this.minXPosition = minXPosition;
        this.minYPosition = minYPosition;
    }

    @Override
    public void init(Mat image) {
        rows = image.rows();
        cols = image.cols();

        purpleMask = Mat.zeros(rows, cols, CvType.CV_8UC1);
    }

    Mat dilate_kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(18, 18));

    @Override
    public Mat processFrame(Mat input) {
        isolatePurple(input);
        fillMask(purpleMask);

        Imgproc.dilate(purpleMask, purpleMask, dilate_kernel);

        List<MatOfPoint> contours = new ArrayList<>();
        Imgproc.findContours(
                purpleMask,
                contours,
                new Mat(),
                Imgproc.RETR_EXTERNAL,
                Imgproc.CHAIN_APPROX_SIMPLE
        );

        Mat output = new Mat();
        input.copyTo(output);
        //Imgproc.cvtColor(output, output, Imgproc.COLOR_GRAY2BGR);

        List<Point> points = new ArrayList<>();

        // process each blob separately
        for (MatOfPoint contour : contours) {
            // skip very small contours that can't be a ball
            if (contour.size().area() < 10) {
                continue;
            }

            Rect region = Imgproc.boundingRect(contour);

            points.add(new Point(region.x, region.y + ((double) region.height / 2)));
        }

        // if we get any points, we see a ball!
        detectsBall = !points.isEmpty();

        //if (!canPredictVelocity() && detectsBall && System.currentTimeMillis() - lastDetectionTime > 5) {
            Point leftPoint = new Point(10000, 10000);
            for (Point p : points) {
                if (p.x < leftPoint.x && p.x < minXPosition && p.y > minYPosition) {
                    leftPoint = p;
                }
            }

            if (leftPoint.x != 10000 && leftPoint.y != 10000) {
                detection = leftPoint;
                //detectedPoints.add(leftPoint);
                //lastDetectionTime = System.currentTimeMillis();
            }
        //}

        //Point point = new Point(10000, 10000);
        for (Point p : points) {
            if (p.x < minXPosition && p.y > minYPosition) {
                Imgproc.circle(output, p, 10, new Scalar(255, 0, 0), -1);
            } else {
                Imgproc.circle(output, p, 10, new Scalar(0, 255, 0), -1);
            }

            /*if (p.x < point.x) {
                point = p;
            }*/
        }

        /*if (point.x != 10000 && point.y != 10000) {
            //Imgproc.circle(output, point, 10, new Scalar(255, 0, 0), -1);
            firstBall = point;
        } else {
            firstBall = null;
        }*/

        if (predictedLocation != null) {
            Imgproc.circle(output, predictedLocation, 20, new Scalar(255, 255, 0), -1);
        }

        return output;
    }

    public boolean canPredictVelocity() {
        // we need twenty points to get an accurate velocity
        return canDetect && detectedPoints.size() >= 5;
    }

    public LocationWithVelocity predictVelocityAndLocation(int milliseconds) {
        //if (predictedLocation != null) return predictedLocation;
        if (!canPredictVelocity()) return null; // don't call this early :)

        List<Double> velocitiesX = new ArrayList<>();
        List<Double> velocitiesY = new ArrayList<>();

        for (int index = 1; index < detectedPoints.size(); index++) {
            Point previous = detectedPoints.get(index - 1);
            Point current = detectedPoints.get(index);

            velocitiesX.add(current.x - previous.x);
            velocitiesY.add(current.y - previous.y);
        }

        int velocityX = velocitiesX.stream().mapToInt(Double::intValue).sum() / velocitiesX.size();
        int velocityY = velocitiesY.stream().mapToInt(Double::intValue).sum() / velocitiesY.size();

        //telemetry.addData("Velocity X", velocityX);
        //telemetry.addData("Velocity Y", velocityY);

        // last position
        Point lastPoint = detectedPoints.get(detectedPoints.size() - 1);

        predictedLocation =  new Point(
            lastPoint.x + (velocityX * ((double) milliseconds / 5)),
            lastPoint.y + (velocityY * ((double) milliseconds / 5))
        );
        return new LocationWithVelocity(velocityX, velocityY, predictedLocation);
    }

    // masking code
    private static int computePercentileByte(byte[] data, int percentile) {
        int[] hist = new int[256];
        for (byte b : data) hist[b & 0xFF]++;

        int total = data.length;
        int target = (int) (total * (percentile / 100.0));

        int cumulative = 0;
        for (int i = 0; i < 256; i++) {
            cumulative += hist[i];
            if (cumulative >= target) return i;
        }
        return 255;
    }

    Mat isolatePurple_hsv = new Mat();
    List<Mat> isolatePurple_hsvCh = new ArrayList<>(3);
    Mat isolatePurple_kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));

    private void isolatePurple(Mat img) {
        // Convert to HSV
        Imgproc.cvtColor(img, isolatePurple_hsv, Imgproc.COLOR_BGR2HSV);

        // Split HSV

        Core.split(isolatePurple_hsv, isolatePurple_hsvCh);

        byte[] H = new byte[rows * cols];
        byte[] S = new byte[rows * cols];
        byte[] V = new byte[rows * cols];

        isolatePurple_hsvCh.get(0).get(0, 0, H);
        isolatePurple_hsvCh.get(1).get(0, 0, S);
        isolatePurple_hsvCh.get(2).get(0, 0, V);

        // Split BGR
        List<Mat> bgr = new ArrayList<>(3);
        Core.split(img, bgr);

        byte[] B = new byte[rows * cols];
        byte[] G = new byte[rows * cols];
        byte[] R = new byte[rows * cols];

        bgr.get(0).get(0, 0, B);
        bgr.get(1).get(0, 0, G);
        bgr.get(2).get(0, 0, R);

        // Adaptive thresholds
        int satThresh = Math.max(3, computePercentileByte(S, 5));
        int valThresh = Math.max(5, computePercentileByte(V, 5));

        byte[] out = new byte[rows * cols];

        for (int i = 0; i < out.length; i++) {
            int h = H[i] & 0xFF;
            int s = S[i] & 0xFF;
            int v = V[i] & 0xFF;

            int b = B[i] & 0xFF;
            int g = G[i] & 0xFF;
            int r = R[i] & 0xFF;

            boolean hueOk = (h >= 90 && h <= 160);
            boolean satOk = s >= satThresh;
            boolean valOk = v >= valThresh;
            boolean rbOk = (r >= g + 18) && (b >= g + 18);

            if (hueOk && satOk && valOk && rbOk) {
                out[i] = (byte) 255;
            }
        }

        purpleMask.put(0, 0, out);

        Imgproc.morphologyEx(purpleMask, purpleMask, Imgproc.MORPH_OPEN, isolatePurple_kernel);
    }

    private void fillMask(Mat mask) {
        // initial fill
        _fillMask(mask);

        // fill the holes in the mask
        _fillMaskHoles(mask);
    }

    Mat _fillMask_kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(5, 5));
    private void _fillMask(Mat mask) {
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, _fillMask_kernel);
    }

    private void _fillMaskHoles(Mat mask) {
        int w = mask.width();
        int h = mask.height();

        // Create padded image for flood fill
        Mat padded = new Mat(h + 2, w + 2, CvType.CV_8UC1, new Scalar(0));

        // Copy mask into padded region
        mask.copyTo(padded.submat(1, h + 1, 1, w + 1));

        // Flood fill from (0,0) on padded image
        Imgproc.floodFill(
                padded,
                new Mat(),          // no mask needed
                new Point(0, 0),    // seed point
                new Scalar(255)     // fill color
        );

        // Extract flood-filled region (remove padding)
        Mat flood = padded.submat(1, h + 1, 1, w + 1);

        // Invert flood-filled image
        Mat floodInv = new Mat();
        Core.bitwise_not(flood, floodInv);

        // Combine original mask with inverted flood to fill holes
        Core.bitwise_or(mask, floodInv, mask);
    }

    /*Mat _fillMaskHoles_inverted = new Mat();
    Mat _fillMaskHoles_labels = new Mat();
    Mat _fillMaskHoles_stats = new Mat();
    Mat _fillMaskHoles_centroids = new Mat();

    private void _fillMaskHoles(Mat mask) {
        // invert the mask
        Core.bitwise_not(mask, _fillMaskHoles_inverted);

        // label connected components in the new inverted mask
        int numLabels = Imgproc.connectedComponentsWithStats(
            _fillMaskHoles_inverted,        // input binary image (8UC1)
            _fillMaskHoles_labels,     // output label matrix (32S)
            _fillMaskHoles_stats,      // output stats matrix
            _fillMaskHoles_centroids,  // output centroids matrix
            8           // connectivity
        );

        // fill holes
        int height = mask.height();
        int width = mask.width();

        for (int i = 1; i < numLabels; i++) {  // skip background label 0
            int x = (int) _fillMaskHoles_stats.get(i, Imgproc.CC_STAT_LEFT)[0];
            int y = (int) _fillMaskHoles_stats.get(i, Imgproc.CC_STAT_TOP)[0];
            int wi = (int) _fillMaskHoles_stats.get(i, Imgproc.CC_STAT_WIDTH)[0];
            int hi = (int) _fillMaskHoles_stats.get(i, Imgproc.CC_STAT_HEIGHT)[0];
            int area = (int) _fillMaskHoles_stats.get(i, Imgproc.CC_STAT_AREA)[0];

            boolean touchesBorder =
                    (x == 0) ||
                            (y == 0) ||
                            (x + wi == width) ||
                            (y + hi == height);

            if (!touchesBorder) {
                // Fill all pixels where labels == i
                for (int row = 0; row < height; row++) {
                    for (int col = 0; col < width; col++) {
                        if ((int) _fillMaskHoles_labels.get(row, col)[0] == i) {
                            mask.put(row, col, 255);
                        }
                    }
                }
            }
        }
    }*/
}
