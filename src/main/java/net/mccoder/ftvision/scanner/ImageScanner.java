package net.mccoder.ftvision.scanner;

import org.opencv.core.*;
import org.opencv.imgproc.CLAHE;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class ImageScanner {

    private static int computePercentileByte(byte[] data, int percentile) {
        int[] hist = new int[256];
        for (byte b : data) hist[b & 0xFF]++;

        int total = data.length;
        int target = (int)(total * (percentile / 100.0));

        int cumulative = 0;
        for (int i = 0; i < 256; i++) {
            cumulative += hist[i];
            if (cumulative >= target) return i;
        }
        return 255;
    }

    public static Mat isolatePurpleFast(Mat img) {
        int rows = img.rows();
        int cols = img.cols();

        Mat mask = Mat.zeros(rows, cols, CvType.CV_8UC1);

        // Convert to HSV
        Mat hsv = new Mat();
        Imgproc.cvtColor(img, hsv, Imgproc.COLOR_BGR2HSV);

        // Split HSV
        List<Mat> hsvCh = new ArrayList<>(3);
        Core.split(hsv, hsvCh);

        byte[] H = new byte[rows * cols];
        byte[] S = new byte[rows * cols];
        byte[] V = new byte[rows * cols];

        hsvCh.get(0).get(0, 0, H);
        hsvCh.get(1).get(0, 0, S);
        hsvCh.get(2).get(0, 0, V);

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
                out[i] = (byte)255;
            }
        }

        mask.put(0, 0, out);

        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, kernel);

        return mask;
    }

    private Mat fillMask(Mat mask) {
        // initial fill
        _fillMask(mask);

        // fill the holes in the mask
        return _fillMaskHoles(mask);
    }

    private void _fillMask(Mat mask) {
        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(5, 5));
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, kernel);
    }

    private Mat _fillMaskHoles(Mat mask) {
        // invert the mask
        Mat inverted = new Mat();
        Core.bitwise_not(mask, inverted);

        // label connected components in the new inverted mask
        Mat labels = new Mat();
        Mat stats = new Mat();
        Mat centroids = new Mat();

        int numLabels = Imgproc.connectedComponentsWithStats(
            inverted,        // input binary image (8UC1)
            labels,     // output label matrix (32S)
            stats,      // output stats matrix
            centroids,  // output centroids matrix
            8           // connectivity
        );

        // create the new output mask
        Mat filled = new Mat();
        mask.copyTo(filled);

        // fill holes
        int height = mask.height();
        int width = mask.width();

        for (int i = 1; i < numLabels; i++) {  // skip background label 0
            int x = (int) stats.get(i, Imgproc.CC_STAT_LEFT)[0];
            int y = (int) stats.get(i, Imgproc.CC_STAT_TOP)[0];
            int wi = (int) stats.get(i, Imgproc.CC_STAT_WIDTH)[0];
            int hi = (int) stats.get(i, Imgproc.CC_STAT_HEIGHT)[0];
            int area = (int) stats.get(i, Imgproc.CC_STAT_AREA)[0];

            boolean touchesBorder =
                (x == 0) ||
                    (y == 0) ||
                    (x + wi == width) ||
                    (y + hi == height);

            if (!touchesBorder) {
                // Fill all pixels where labels == i
                for (int row = 0; row < height; row++) {
                    for (int col = 0; col < width; col++) {
                        if ((int) labels.get(row, col)[0] == i) {
                            filled.put(row, col, 255);
                        }
                    }
                }
            }
        }

        return filled;
    }

    public static Mat overlayMarkers(Mat image, Mat markers) {
        Mat overlay = image.clone();

        // Get unique labels
        Mat unique = new Mat();
        Core.sort(markers.reshape(1, 1), unique, Core.SORT_ASCENDING);

        int prev = Integer.MIN_VALUE;
        int colorIndex = 0;

        for (int i = 0; i < unique.cols(); i++) {
            int label = (int) unique.get(0, i)[0];

            if (label == prev) continue; // skip duplicates
            prev = label;

            if (label <= 1) continue;

            // Choose alternating colors
            Scalar c = (colorIndex % 2 == 0)
                ? new Scalar(0, 0, 255)   // red
                : new Scalar(0, 255, 0);  // green
            colorIndex++;

            // Build mask for this label
            Mat mask = new Mat(markers.size(), CvType.CV_8UC1);
            mask.setTo(new Scalar(0));

            for (int r = 0; r < markers.rows(); r++) {
                for (int col = 0; col < markers.cols(); col++) {
                    if ((int) markers.get(r, col)[0] == label) {
                        mask.put(r, col, 255);
                    }
                }
            }

            // Blend: overlay = 0.6*overlay + 0.4*c where mask==255
            for (int r = 0; r < overlay.rows(); r++) {
                for (int col = 0; col < overlay.cols(); col++) {
                    if (((int) mask.get(r, col)[0] & 0xFF) == 255) {
                        double[] pix = overlay.get(r, col);
                        pix[0] = 0.6 * pix[0] + 0.4 * c.val[0];
                        pix[1] = 0.6 * pix[1] + 0.4 * c.val[1];
                        pix[2] = 0.6 * pix[2] + 0.4 * c.val[2];
                        overlay.put(r, col, pix);
                    }
                }
            }
        }

        return overlay;
    }

    public static Mat increaseContrast(Mat img) {
        // Convert to LAB
        Mat lab = new Mat();
        Imgproc.cvtColor(img, lab, Imgproc.COLOR_BGR2Lab);

        // Split channels
        List<Mat> labChannels = new ArrayList<>(3);
        Core.split(lab, labChannels);
        Mat L = labChannels.get(0);
        Mat A = labChannels.get(1);
        Mat B = labChannels.get(2);

        // CLAHE on L-channel
        CLAHE clahe = Imgproc.createCLAHE(2.0, new Size(8, 8));
        Mat L2 = new Mat();
        clahe.apply(L, L2);

        // Merge enhanced L with original A/B
        List<Mat> merged = Arrays.asList(L2, A, B);
        Mat limg = new Mat();
        Core.merge(merged, limg);

        // Convert back to BGR
        Mat enhanced = new Mat();
        Imgproc.cvtColor(limg, enhanced, Imgproc.COLOR_Lab2BGR);

        return enhanced;
    }

    public Mat processImage(Mat image) {
        Mat tmpImage = new Mat();
        Imgproc.GaussianBlur(image, tmpImage, new Size(5, 5), 0);

        Mat firstMask = isolatePurpleFast(tmpImage);
        Mat mask = fillMask(firstMask);

        // mask the regions we know a ball is in
        Mat maskedRegion = new Mat();
        Core.bitwise_and(image, image, maskedRegion, mask);

        // find all edges
        Mat gray = increaseContrast(image);
        Imgproc.cvtColor(gray, gray, Imgproc.COLOR_BGR2GRAY);

        Mat blur = new Mat();
        Imgproc.GaussianBlur(gray, blur, new Size(5, 5), 0);

        Mat sharp = new Mat();
        Core.addWeighted(gray, 1.8, blur, -0.9, 0, sharp);

        // run sobel
        Mat gx = new Mat();
        Mat gy = new Mat();
        Imgproc.Sobel(sharp, gx, CvType.CV_32F, 1, 0, 5);
        Imgproc.Sobel(sharp, gy, CvType.CV_32F, 0, 1, 5);

        // normalize the output
        Mat grad = new Mat();
        Core.magnitude(gx, gy, grad);

        Core.normalize(grad, grad, 0, 255, Core.NORM_MINMAX);
        grad.convertTo(grad, CvType.CV_8UC1);

        Mat gradColor = new Mat();
        Imgproc.cvtColor(grad, gradColor, Imgproc.COLOR_GRAY2BGR);

        // find the foreground
        // 1. Distance transform (output is CV_32F)
        Mat dist = new Mat();
        Imgproc.distanceTransform(mask, dist, Imgproc.DIST_L2, 3);

        Mat dist8u = new Mat();
        Core.normalize(dist, dist8u, 0, 255, Core.NORM_MINMAX);
        dist8u.convertTo(dist8u, CvType.CV_8UC1);
        //Mat clipped = new Mat();
        //Core.min(dist, new Scalar(20), clipped);  // cap DT radius at 20

        /*Mat dist8u = new Mat();
        //distBoosted.convertTo(dist8u, CvType.CV_8UC1, 255.0 / 20.0);
        Mat boosted = new Mat();
        Core.multiply(dist, new Scalar(3.0), boosted);  // boost small values

// Soft clip
        Core.min(boosted, new Scalar(20), boosted);

// Scale to 8-bit
        boosted.convertTo(dist8u, CvType.CV_8UC1, 255.0 / 20.0);


        // 2. Compute threshold value = 0.65 * max(dist)
        /*Core.MinMaxLocResult mm = Core.minMaxLoc(dist);
        double threshVal = 0.65 * mm.maxVal;

        // 3. Threshold the float matrix
        Mat fgFloat = new Mat();
        Imgproc.threshold(dist, fgFloat, threshVal, 255, Imgproc.THRESH_BINARY);*/

        Mat fgFloat = new Mat();
        Imgproc.threshold(dist8u, fgFloat, 0, 255, Imgproc.THRESH_BINARY | Imgproc.THRESH_OTSU);

        // 4. Convert to uint8 (Python's .astype(np.uint8))
        Mat fg = new Mat();
        fgFloat.convertTo(fg, CvType.CV_8UC1);

        // find background and unknown region
        Mat bg = new Mat();
        Imgproc.dilate(mask, bg, new Mat(), new Point(-1, -1), 3);

        Mat unknown = new Mat();
        Core.subtract(bg, fg, unknown);

        // run watershed
        Mat markers = new Mat();
        int numLabels = Imgproc.connectedComponents(fg, markers);

        Core.add(markers, Scalar.all(1), markers);

        for (int r = 0; r < markers.rows(); r++) {
            for (int c = 0; c < markers.cols(); c++) {
                if ((unknown.get(r, c)[0] == 255)) {
                    markers.put(r, c, 0);
                }
            }
        }

        Imgproc.watershed(gradColor, markers);

        Mat visual = overlayMarkers(image, markers);

        Mat output = new Mat();
        Core.hconcat(List.of(
            visual,
            asDisplay(fg),
            asDisplay(dist)
        ), output);

        return output;
    }

    private static Mat asDisplay(Mat input) {
        Mat tmp1 = new Mat();
        Core.normalize(input, tmp1, 0, 255, Core.NORM_MINMAX);

        Mat output = new Mat();
        tmp1.convertTo(output, CvType.CV_8UC1);

        Imgproc.cvtColor(output, output, Imgproc.COLOR_GRAY2BGR);

        return output;
    }

    private static Mat asDisplayDist(Mat input) {
        Mat clipped = new Mat();
        Core.min(input, new Scalar(20), clipped);  // cap at 20

        Mat output = new Mat();
        clipped.convertTo(output, CvType.CV_8UC1, 255.0 / 20.0);

        Imgproc.cvtColor(output, output, Imgproc.COLOR_GRAY2BGR);
        return output;
    }

}
