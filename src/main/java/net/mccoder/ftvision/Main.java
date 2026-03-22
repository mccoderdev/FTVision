package net.mccoder.ftvision;

import net.mccoder.ftvision.scanner.ImageScanner;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.highgui.HighGui;
import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.VideoWriter;
import org.opencv.videoio.Videoio;

public class Main {
    public static void main(String[] args) {
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);

        VideoCapture videoCapture = new VideoCapture(0, Videoio.CAP_DSHOW);
        videoCapture.set(Videoio.CAP_PROP_FRAME_WIDTH, 1280 / 2);
        videoCapture.set(Videoio.CAP_PROP_FRAME_HEIGHT, 720 / 2);
        videoCapture.set(Videoio.CAP_PROP_FPS, 30);
        videoCapture.set(Videoio.CAP_PROP_FOURCC, VideoWriter.fourcc('M', 'J', 'P', 'G'));
        videoCapture.set(Videoio.CAP_PROP_AUTO_EXPOSURE, 0.25); // manual mode
        videoCapture.set(Videoio.CAP_PROP_EXPOSURE, 0);        // adjust as needed
        videoCapture.set(Videoio.CAP_PROP_GAIN, 0);

        if (!videoCapture.isOpened()) {
            System.err.println("Failed to open camera!");
            return;
        }

        Mat frame = new Mat();

        HighGui.namedWindow("Original");
        HighGui.namedWindow("Output");

        ImageScanner imageScanner = new ImageScanner();

        while (true) {
            if (videoCapture.read(frame)) {
                HighGui.imshow("Original", frame);

                Mat processed = imageScanner.processImage(frame);
                HighGui.imshow("Output", processed);

                int key = HighGui.waitKey(30);
                if (key == 27) { // Q key
                    break;
                }
            } else {
                System.err.println("Failed to read frame!");
                break;
            }
        }

        videoCapture.release();
        HighGui.destroyAllWindows();
        System.exit(0);
    }
}