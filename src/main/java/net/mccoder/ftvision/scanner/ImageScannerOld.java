package net.mccoder.ftvision.scanner;

import net.mccoder.ftvision.types.RegionRect;
import net.mccoder.ftvision.types.Vec2;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class ImageScannerOld {

    public static final int CELL_SIZE = 24;

    public Mat processImage(Mat image) {
        // first, we must convert the image into a bunch of cells
        int rows = image.width() / CELL_SIZE;
        int columns = image.height() / CELL_SIZE;

        HashMap<Vec2, Mat> cells = new HashMap<>();

        for (int row = 0; row < rows + 1; row++) {
            for (int column = 0; column < columns + 1; column++) {
                Rect rect = new Rect(
                    column * CELL_SIZE, // Actually the Y
                    row * CELL_SIZE, // Actually the X
                    CELL_SIZE,
                    CELL_SIZE
                );

                // add the cell
                cells.put(new Vec2(column, row), boundingSubmat(image, rect));
            }
        }

        // now, we will process each cell to find the amount of purple
        // in each
        Map<Vec2, Double> cellPercents = new HashMap<>();

        cells.forEach((position, cell) -> {
            cellPercents.put(position, findPurplePercentage(cell));
        });

        // keep only the cells that show any hint of purple
        HashMap<Vec2, Boolean> showCells = new HashMap<>();

        cellPercents.forEach((position, percent) -> {
            showCells.put(position, percent >= 1.0);
        });

        // now, we need to expand the cells to ensure we capture every
        // cell that may contain a ball
        expandNeighbors(showCells);

        // next, we need to locate the balls
        List<RegionRect> scanRegions = locateBalls(showCells, columns, rows);

        Mat output = new Mat();
        image.copyTo(output);

        for (RegionRect region : scanRegions) {
            Imgproc.rectangle(
                output,
                new Point(region.x1, region.y1),
                new Point(region.x2, region.y2),
                new Scalar(0, 255, 255),
                1
            );
        }

        // now, process each region
        for (RegionRect region : scanRegions) {
            Mat regionMat = boundingSubmat(image, region);

            if (regionMat == null || regionMat.size().empty()) {
                continue;
            }

            processRegion(region, regionMat, output);
        }

        return output;
    }

    private static int computePercentile(Mat channel, int percentile) {
        int rows = channel.rows();
        int cols = channel.cols();
        int total = rows * cols;

        byte[] data = new byte[total];
        channel.get(0, 0, data);

        int[] hist = new int[256];
        for (int i = 0; i < total; i++) {
            hist[(data[i] & 0xFF)]++;
        }

        int thresholdCount = (int)(total * (percentile / 100.0));
        int cumulative = 0;

        for (int i = 0; i < 256; i++) {
            cumulative += hist[i];
            if (cumulative >= thresholdCount) {
                return i;
            }
        }

        return 255;
    }

    public static Mat isolatePurple(Mat img) {
        int rows = img.rows();
        int cols = img.cols();

        // Convert to HSV
        Mat hsv = new Mat();
        Imgproc.cvtColor(img, hsv, Imgproc.COLOR_BGR2HSV);

        // Split HSV channels
        List<Mat> hsvChannels = new ArrayList<>(3);
        Core.split(hsv, hsvChannels);
        Mat H = hsvChannels.get(0);
        Mat S = hsvChannels.get(1);
        Mat V = hsvChannels.get(2);

        // --- 1. Hue mask (fast, fixed range) ---
        Mat hueMask = new Mat();
        Core.inRange(H, new Scalar(90), new Scalar(175), hueMask);

        // --- 2. Compute adaptive saturation threshold (10th percentile) ---
        int satThresh = computePercentile(S, 10);
        satThresh = Math.max(satThresh, 8);

        Mat satMask = new Mat();
        Core.compare(S, new Scalar(satThresh), satMask, Core.CMP_GE);

        // --- 3. Compute adaptive value threshold (10th percentile) ---
        int valThresh = computePercentile(V, 10);
        valThresh = Math.max(valThresh, 10);

        Mat valMask = new Mat();
        Core.compare(V, new Scalar(valThresh), valMask, Core.CMP_GE);

        // --- 4. R/B dominance over G (ratio test) ---
        List<Mat> bgr = new ArrayList<>(3);
        Core.split(img, bgr);
        Mat B = bgr.get(0);
        Mat G = bgr.get(1);
        Mat R = bgr.get(2);

        Mat Rf = new Mat();
        Mat Gf = new Mat();
        Mat Bf = new Mat();
        R.convertTo(Rf, CvType.CV_32F);
        G.convertTo(Gf, CvType.CV_32F);
        B.convertTo(Bf, CvType.CV_32F);

        Mat Gscaled = new Mat();
        Core.multiply(Gf, new Scalar(1.12), Gscaled);

        Mat rOk = new Mat();
        Mat bOk = new Mat();
        Core.compare(Rf, Gscaled, rOk, Core.CMP_GT);
        Core.compare(Bf, Gscaled, bOk, Core.CMP_GT);

        Mat rbMask = new Mat();
        Core.bitwise_and(rOk, bOk, rbMask);

        // --- 5. Combine all masks ---
        Mat mask1 = new Mat();
        Core.bitwise_and(hueMask, satMask, mask1);

        Mat mask2 = new Mat();
        Core.bitwise_and(mask1, valMask, mask2);

        Mat finalMask = new Mat();
        Core.bitwise_and(mask2, rbMask, finalMask);

        // Convert to 0/255
        Imgproc.threshold(finalMask, finalMask, 0, 255, Imgproc.THRESH_BINARY);

        // --- 6. Morphological cleanup ---
        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
        Imgproc.morphologyEx(finalMask, finalMask, Imgproc.MORPH_OPEN, kernel, new Point(-1, -1), 1);

        return finalMask;
    }

    private void processRegion(
        RegionRect regionRect,
        Mat region,
        Mat finalOutput // tmp
    ) {
        Mat mask = isolatePurple(region);

        Mat mask1 = new Mat();
        Imgproc.cvtColor(mask, mask1, Imgproc.COLOR_GRAY2BGR);

        overlayMat(finalOutput, mask1, new Vec2(regionRect.x1, regionRect.y1));
    }

    public static Mat boundingSubmat(Mat img, RegionRect regionRect) {
        return boundingSubmat(img, new Rect(
            regionRect.x1,
            regionRect.y1,
            regionRect.x2 - regionRect.x1,
            regionRect.y2 - regionRect.y1
        ));
    }

    public static Mat boundingSubmat(Mat img, Rect rect) {
        int x = Math.max(0, rect.x);
        int y = Math.max(0, rect.y);
        int w = Math.min(rect.width,  img.cols() - x);
        int h = Math.min(rect.height, img.rows() - y);

        if (w <= 0 || h <= 0) {
            return new Mat(); // empty Mat, like Python would return empty slice
        }

        return img.submat(new Rect(x, y, w, h));
    }

    private List<RegionRect> locateBalls(
        Map<Vec2, Boolean> showCells,
        int grid_width,
        int grid_height
    ) {
        // build a binary grid
        Mat grid = Mat.zeros(grid_width + 1, grid_height + 1, CvType.CV_8UC1);

        for (Map.Entry<Vec2, Boolean> entry : showCells.entrySet()) {
            if (entry.getValue()) {
                Vec2 pos = entry.getKey();
                grid.put(pos.y, pos.x, 1);
            }
        }

        // find connected components
        Mat labels = new Mat();
        int numLabels = Imgproc.connectedComponents(grid, labels);

        List<RegionRect> rects = new ArrayList<>();

        // convert to rectangles
        for (int label = 1; label < numLabels; label++) {
            int minX = Integer.MAX_VALUE;
            int maxX = Integer.MIN_VALUE;
            int minY = Integer.MAX_VALUE;
            int maxY = Integer.MIN_VALUE;

            boolean found = false;

            // search for the label
            for (int y = 0; y < labels.rows(); y++) {
                for (int x = 0; x < labels.cols(); x++) {
                    if ((int) labels.get(y, x)[0] == label) {
                        found = true;
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
                }
            }

            if (found) {
                rects.add(new RegionRect(minX * CELL_SIZE, minY * CELL_SIZE, (maxX + 1) * CELL_SIZE, (maxY + 1) * CELL_SIZE));
            }
        }

        return rects;
    }

    private void expandNeighbors(Map<Vec2, Boolean> showCells) {
        for (Map.Entry<Vec2, Boolean> entry : showCells.entrySet()) {
            int neighbors = 0;

            for (Vec2 neighbor : entry.getKey().getNeighbors()) {
                if (showCells.getOrDefault(neighbor, false)) {
                    neighbors++;
                }
            }

            if (neighbors >= 2) {
                entry.setValue(true);
            }
        }
    }

    private double findPurplePercentage(Mat cell) {
        // TODO: remove a lot of the Mat creations to make it faster!
        if (cell == null || cell.size().empty()) {
            return 0.0;
        }

        int width = cell.rows();
        int height = cell.cols();
        int total = width * height;

        // convert to HSV
        Mat hsv = new Mat();
        Imgproc.cvtColor(cell, hsv, Imgproc.COLOR_BGR2HSV);

        // HSV threshold
        Mat hsvMask = new Mat();
        Core.inRange(
            hsv,
            new Scalar(110, 18, 25),
            new Scalar(155, 255, 255),
            hsvMask
        );

        // Check R-G and B-G
        List<Mat> bgr = new ArrayList<>();
        Core.split(cell, bgr);
        Mat B = bgr.get(0);
        Mat G = bgr.get(1);
        Mat R = bgr.get(2);

        Mat RminusG = new Mat();
        Mat BminusG = new Mat();
        Core.subtract(R, G, RminusG);
        Core.subtract(B, G, BminusG);

        // run checks
        Mat rOkay = new Mat();
        Mat bOkay = new Mat();
        Core.compare(RminusG, new Scalar(20), rOkay, Core.CMP_GE);
        Core.compare(BminusG, new Scalar(20), bOkay, Core.CMP_GE);

        Mat rbMask = new Mat();
        Core.bitwise_and(rOkay, bOkay, rbMask);

        // combine masks to get the final result
        Mat finalMask = new Mat();
        Core.bitwise_and(hsvMask, rbMask, finalMask);

        // count pixels
        int purpleCount = Core.countNonZero(finalMask);

        return (double) purpleCount / total;
    }

    private void overlayMat(
        Mat output,
        Mat input,
        Vec2 position
    ) {
        int x = position.x;
        int y = position.y;
        int width = input.cols();
        int height = input.rows();

        if (x + width <= output.cols() && y + height <= output.rows()) {
            Rect roi = new Rect(x, y, width, height);
            Mat subMatInBase = new Mat(output, roi);

            input.copyTo(subMatInBase);
        }
    }

}
