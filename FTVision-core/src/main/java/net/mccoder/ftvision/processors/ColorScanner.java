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

import net.mccoder.ftvision.transform.Vec2;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.openftc.easyopencv.OpenCvPipeline;

import java.util.ArrayList;
import java.util.List;

public class ColorScanner extends OpenCvPipeline {

    // image size
    private int rows;
    private int cols;
    public ScanDirection scanDirection;

    // working variables
    private Mat purpleMask;

    public ColorDetection detection;

    // debugging
    /// This variable enables features that may lag the pipeline during competition.
    /// If you plan to record a video, this must be enabled.
    public boolean isDebug = false;

    Mat __debug_box1;
    Mat __debug_box2;
    Mat __debug_box3;
    Mat __debug_box4;
    Mat __debug_row1;
    Mat __debug_row2;
    Mat __debug_output;
    Mat frame_output;

    public ColorScanner(ScanDirection scanDirection) {
        this.scanDirection = scanDirection;
    }

    @Override
    public void init(Mat image) {
        rows = image.rows();
        cols = image.cols();

        purpleMask = Mat.zeros(rows, cols, CvType.CV_8UC1);

        __debug_box1 = new Mat(rows, cols, CvType.CV_8UC3);
        __debug_box2 = new Mat(rows, cols, CvType.CV_8UC3);
        __debug_box3 = new Mat(rows, cols, CvType.CV_8UC3);
        __debug_box4 = new Mat(rows, cols, CvType.CV_8UC3);

        __debug_row1 = new Mat(rows, cols * 2, CvType.CV_8UC3);
        __debug_row2 = new Mat(rows, cols * 2, CvType.CV_8UC3);

        __debug_output = new Mat(rows * 2, cols * 2, CvType.CV_8UC3);
        frame_output = new Mat(rows, cols, CvType.CV_8UC3);
    }

    Mat dilate_kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(18, 18));

    @Override
    public Mat processFrame(Mat input) {
        long time = System.currentTimeMillis();

        isolateArtifacts(input);
        fillMask(purpleMask);

        // fill in any holes that could mess up our scanner
        Imgproc.dilate(purpleMask, purpleMask, dilate_kernel);

        // get left-most pixel
        Vec2 point = findPixel(purpleMask);
        detection = new ColorDetection(point, time);

        if (isDebug) {
            // debug only

            // strip the alpha channel, we don't care about that
            Imgproc.cvtColor(input, __debug_box1, Imgproc.COLOR_BGRA2BGR);
            __debug_box1.copyTo(__debug_box2);

            Imgproc.cvtColor(purpleMask, __debug_box3, Imgproc.COLOR_GRAY2BGR);
            Imgproc.cvtColor(purpleMask, __debug_box4, Imgproc.COLOR_GRAY2BGR);

            if (point != null) {
                Imgproc.circle(__debug_box2, new Point(point.x, point.y), 3, new Scalar(255, 0, 0), -1);
                Imgproc.circle(__debug_box4, new Point(point.x, point.y), 3, new Scalar(255, 0, 0), -1);
            }

            // make final picture
            Core.hconcat(List.of(__debug_box1, __debug_box2), __debug_row1);
            Core.hconcat(List.of(__debug_box3, __debug_box4), __debug_row2);
            Core.vconcat(List.of(__debug_row1, __debug_row2), __debug_output);

            Imgproc.resize(__debug_output, frame_output, new Size(cols, rows));
        } else {
            // small visualization
            input.copyTo(frame_output);

            if (point != null) {
                Imgproc.circle(frame_output, new Point(point.x, point.y), 3, new Scalar(255, 0, 0), -1);
            }
        }

        return frame_output;

        /*Mat output = new Mat();
        input.copyTo(output);

        if (point != null) {
            Imgproc.circle(output, new Point(point.x, point.y), 3, new Scalar(255, 0, 0), -1);
        }

        return output;*/
    }

    // scanning code
    public Vec2 findPixel(Mat mask) {
        switch (scanDirection) {
            case Left:
                return findLeftMost(mask);
            case Right:
                return findRightMost(mask);
        }

        // we should never get here!
        return null;
    }

    public Vec2 findLeftMost(Mat mask) {
        // get entire image once
        byte[] buffer = new byte[rows * cols];
        mask.get(0, 0, buffer);

        // scan columns first
        for (int x = 0; x < cols; x++) {
            // scan rows next
            for (int y = 0; y < rows; y++) {
                int idx = y * cols + x;

                if ((buffer[idx] & 0xFF) != 0) {
                    return new Vec2(x, y);
                }
            }
        }

        return null; // no white pixel found
    }

    public Vec2 findRightMost(Mat mask) {
        // get entire image once
        byte[] buffer = new byte[rows * cols];
        mask.get(0, 0, buffer);

        // scan columns first
        for (int x = cols - 1; x >= 0; x--) {
            // scan rows next
            for (int y = 0; y < rows; y++) {
                int idx = y * cols + x;

                if ((buffer[idx] & 0xFF) != 0) {
                    return new Vec2(x, y);
                }
            }
        }

        return null; // no white pixel found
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

    Mat isolateArtifacts_hsv = new Mat();
    List<Mat> isolateArtifacts_theeCh = new ArrayList<>(3);
    Mat isolateArtifacts_kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));

    private void isolateArtifacts(Mat img) {
        // Convert to HSV
        Imgproc.cvtColor(img, isolateArtifacts_hsv, Imgproc.COLOR_BGR2HSV);

        // Split HSV
        Core.split(isolateArtifacts_hsv, isolateArtifacts_theeCh);

        byte[] H = new byte[rows * cols];
        byte[] S = new byte[rows * cols];
        byte[] V = new byte[rows * cols];

        isolateArtifacts_theeCh.get(0).get(0, 0, H);
        isolateArtifacts_theeCh.get(1).get(0, 0, S);
        isolateArtifacts_theeCh.get(2).get(0, 0, V);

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

            // purple
            boolean purpleHueOk = (h >= 90 && h <= 160);
            boolean purpleSatOk = s >= satThresh;
            boolean purpleValOk = v >= valThresh;
            boolean purpleRbOk  = (r >= g + 18) && (b >= g + 18);
            boolean isPurple = purpleHueOk && purpleSatOk && purpleValOk && purpleRbOk;

            // green
            boolean greenHueOkay = (h >= 45 && h <= 90);
            boolean greenSatOkay = s >= 80;
            boolean greenValOkay = v >= 50;
            boolean greenRbOkay  = (g > r + 20) && (g > b + 20);
            boolean isGreen = greenHueOkay && greenSatOkay && greenValOkay && greenRbOkay;

            if (isPurple || isGreen) {
                out[i] = (byte) 255;
            }
        }

        purpleMask.put(0, 0, out);

        Imgproc.morphologyEx(purpleMask, purpleMask, Imgproc.MORPH_OPEN, isolateArtifacts_kernel);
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
}
