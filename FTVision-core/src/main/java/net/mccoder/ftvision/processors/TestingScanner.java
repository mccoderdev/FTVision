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

import static org.firstinspires.ftc.robotcore.external.BlocksOpModeCompanion.hardwareMap;

import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;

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
import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.List;

public class TestingScanner extends OpenCvPipeline {

    public static final int MODEL_MASK_SIZE = 80;
    private Interpreter model;
    private ByteBuffer inputBuffer;
    private float[][] output = new float[1][4];

    private int rows;
    private int cols;

    private Mat purpleMask;

    @Override
    public void init(Mat image) {
        // load the model
        try {
            AssetManager assetManager = hardwareMap.appContext.getAssets();
            AssetFileDescriptor fileDescriptor = assetManager.openFd("model.tflite");

            FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
            FileChannel fileChannel = inputStream.getChannel();

            long startOffset = fileDescriptor.getStartOffset();
            long declaredLength = fileDescriptor.getDeclaredLength();

            MappedByteBuffer modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);

            model = new Interpreter(modelBuffer);

            // Allocate input buffer (int8 model → 1 byte per pixel)
            inputBuffer = ByteBuffer.allocateDirect(MODEL_MASK_SIZE * MODEL_MASK_SIZE);
            inputBuffer.order(ByteOrder.nativeOrder());

        } catch (Exception exception) {
            throw new RuntimeException("Failed to find model: " + exception);
        }

        rows = image.rows();
        cols = image.cols();

        purpleMask = Mat.zeros(rows, cols, CvType.CV_8UC1);
    }

    @Override
    public Mat processFrame(Mat input) {
        isolatePurple(input);
        fillMask(purpleMask);

        // get contours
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

        // process each blob separately
        for (MatOfPoint contour : contours) {
            // skip very small contours that can't be a ball
            if (contour.size().area() < 50) {
                continue;
            }

            // get region of interest (ROI)
            Rect roi = Imgproc.boundingRect(contour);

            // expand ROI to add a small border
            Rect expanded = expandRect(roi, 8, input.size());

            // crop the mask and image to our ROI
            Mat maskROI = purpleMask.submat(expanded);
            Mat imageROI = input.submat(expanded);

            // tmp
            Imgproc.rectangle(
                    output,
                    expanded,
                    new Scalar(0, 0, 255),
                    2
            );

            return processRegion(imageROI, maskROI);
        }

        return purpleMask;
    }

    // processing functions
    Mat processRegion_gray = new Mat();
    Mat processRegion_blur = new Mat();
    Mat processRegion_sharp = new Mat();
    Mat processRegion_gradientX = new Mat();
    Mat processRegion_gradientY = new Mat();
    Mat processRegion_gradient = new Mat();
    Mat processRegion_gradientColor = new Mat();
    Mat processRegion_maskKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(17, 17));
    Mat processRegion_maskBorder = new Mat();
    Mat processRegion_distance = new Mat();
    Mat processRegion_foreground = new Mat();
    Mat processRegion_background = new Mat();
    Mat processRegion_unknown = new Mat();
    Mat processRegion_markers = new Mat();
    Mat processRegion_tempMask = new Mat();

    private Mat processRegion(Mat region, Mat mask) {
        // we already have the mask, so we don't need to isolate it!

        // run edge detection
        Imgproc.cvtColor(region, processRegion_gray, Imgproc.COLOR_BGR2GRAY);

        Imgproc.GaussianBlur(processRegion_gray, processRegion_blur, new Size(5, 5), 0);

        Core.addWeighted(processRegion_gray, 1.8, processRegion_blur, -0.9, 0, processRegion_sharp);

        Imgproc.Sobel(processRegion_sharp, processRegion_gradientX, CvType.CV_32F, 1, 0, 3);
        Imgproc.Sobel(processRegion_sharp, processRegion_gradientY, CvType.CV_32F, 0, 1, 3);

        Core.magnitude(processRegion_gradientX, processRegion_gradientY, processRegion_gradient);
        Core.normalize(processRegion_gradient, processRegion_gradient, 0, 255, Core.NORM_MINMAX);

        // convert gradient to uint8
        processRegion_gradient.convertTo(processRegion_gradient, CvType.CV_8UC1);

        Imgproc.cvtColor(processRegion_gradient, processRegion_gradientColor, Imgproc.COLOR_GRAY2BGR);

        // isolate the mask to what we actually care about
        Imgproc.dilate(mask, processRegion_maskBorder, processRegion_maskKernel, new Point(-1, -1), 1);

        Core.bitwise_and(processRegion_gradient, processRegion_maskBorder, processRegion_gradient);

        // find the foreground
        Imgproc.distanceTransform(mask, processRegion_distance, Imgproc.DIST_L2, 5);

        Core.MinMaxLocResult mm = Core.minMaxLoc(processRegion_distance);
        double threshVal = 0.65 * mm.maxVal;

        Imgproc.threshold(processRegion_distance, processRegion_foreground, threshVal, 255, Imgproc.THRESH_BINARY);
        processRegion_foreground.convertTo(processRegion_foreground, CvType.CV_8U);

        // find the background and unknown region
        Imgproc.dilate(mask, processRegion_background, new Mat(), new Point(-1, -1), 3);

        Core.subtract(processRegion_background, processRegion_foreground, processRegion_unknown);

        // run watershed
        int numLabels = Imgproc.connectedComponents(processRegion_foreground, processRegion_markers);

        Core.add(processRegion_markers, Scalar.all(1), processRegion_markers);

        Core.compare(processRegion_unknown, new Scalar(255), processRegion_tempMask, Core.CMP_EQ);
        processRegion_markers.setTo(new Scalar(0), processRegion_tempMask);


        Imgproc.watershed(processRegion_gradientColor, processRegion_markers);

        // TODO: do something with `processRegion_markers`
        return overlayMarkers(region, processRegion_markers);
    }

    public static Mat overlayMarkers(Mat image, Mat markers) {
        Mat overlay = image.clone();

        // Find max label
        Core.MinMaxLocResult mm = Core.minMaxLoc(markers);
        int maxLabel = (int) mm.maxVal;

        // Temporary mask
        Mat mask = new Mat(markers.size(), CvType.CV_8UC1);

        for (int label = 2; label <= maxLabel; label++) {

            // mask = (markers == label)
            Core.compare(markers, new Scalar(label), mask, Core.CMP_EQ);

            // Choose alternating colors
            Scalar c = (label % 2 == 0)
                    ? new Scalar(0, 0, 255)   // red
                    : new Scalar(0, 255, 0);  // green

            // Create a solid color image
            Mat color = new Mat(image.size(), image.type(), c);

            // Blend only where mask == 255
            color.copyTo(overlay, mask);  // fast masked copy
        }

        return overlay;
    }

    // helper functions
    private static Rect expandRect(
            Rect rect,
            int padding,
            Size bounds
    ) {
        int x = Math.max(0, rect.x - padding);
        int y = Math.max(0, rect.y - padding);
        int width = Math.min((int) bounds.width - x, rect.width + (padding * 2));
        int height = Math.min((int) bounds.height - y, rect.height + (padding * 2));
        return new Rect(x, y, width, height);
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
