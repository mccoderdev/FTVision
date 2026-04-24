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

import com.qualcomm.robotcore.hardware.HardwareMap;

import net.mccoder.ftvision.detector.Peak;

import org.firstinspires.ftc.robotcore.external.Telemetry;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.openftc.easyopencv.OpenCvPipeline;
import org.tensorflow.lite.Interpreter;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;

public class MLScanner extends OpenCvPipeline {

    private Interpreter interpreter;
    private float[][][][] inputBuffer = new float[1][1][96][128];
    private float[][][][] outputBuffer = new float[1][1][96][128];
    //float[][][][] heat = outputBuffer = new float[1][1][96][128];

    public MLScanner(HardwareMap hardwareMap, Telemetry telemetry) throws RuntimeException {
        // load the model
        try {
            File file = new File("/sdcard/FIRST/ftvision/model.tflite");

            InputStream inputStream = new FileInputStream(file);
            byte[] modelBytes = new byte[inputStream.available()];
            inputStream.read(modelBytes);

            ByteBuffer byteBuffer = ByteBuffer.allocateDirect(modelBytes.length);
            byteBuffer.order(ByteOrder.nativeOrder());
            byteBuffer.put(modelBytes);

            interpreter = new Interpreter(byteBuffer);

            int[] shape = interpreter.getOutputTensor(0).shape();
            telemetry.addData("TFLite output shape: ", Arrays.toString(shape));
        } catch (Exception exception) {
            throw new RuntimeException("Failed to load the ML model: " + exception);
            //telemetry.addLine("The machine learning model was loaded properly! DO NOT RUN THIS OPMODE!");
        }

        telemetry.update();
    }

    Mat processFrame_gray = new Mat();
    Mat processFrame_resized = new Mat();
    Mat processFrame_sobelX = new Mat();
    Mat processFrame_sobelY = new Mat();
    Mat processFrame_sobel = new Mat();
    Mat processFrame_heatmap = new Mat(96, 128, CvType.CV_32F);
    byte[] imageData = new byte[96 * 128];
    float[] heatData = new float[96 * 128];

    @Override
    public Mat processFrame(Mat input) {
        if (interpreter == null) return input;

        // first, we must change the input frame to grayscale and make it 128x96
        Imgproc.cvtColor(input, processFrame_gray, Imgproc.COLOR_RGB2GRAY);

        Imgproc.resize(processFrame_gray, processFrame_resized, new Size(128, 96));

        Imgproc.Sobel(processFrame_resized, processFrame_sobelX, CvType.CV_32F, 1, 0, 3);
        Imgproc.Sobel(processFrame_resized, processFrame_sobelY, CvType.CV_32F, 0, 1, 3);

        Core.magnitude(processFrame_sobelX, processFrame_sobelY, processFrame_sobel);
        Core.normalize(processFrame_sobel, processFrame_sobel, 0, 255, Core.NORM_MINMAX);
        processFrame_sobel.convertTo(processFrame_sobel, CvType.CV_8U);

        // add image to the input buffer
        processFrame_sobel.get(0, 0, imageData);

        for (int y = 0; y < 96; y++) {
            for (int x = 0; x < 128; x++) {
                float pixel = imageData[y * 128 + x];
                inputBuffer[0][0][y][x] = pixel;
            }
        }

        // run inference
        interpreter.run(inputBuffer, outputBuffer);

        // 1) copy logits → sigmoid → heatmap
        int idx = 0;
        for (int y = 0; y < 96; y++) {
            for (int x = 0; x < 128; x++) {
                float logit = outputBuffer[0][0][y][x];
                float s = (float)(1.0 / (1.0 + Math.exp(-logit)));  // sigmoid
                heatData[idx++] = s;
            }
        }

        processFrame_heatmap.put(0, 0, heatData);
        //processFrame_heatmap.convertTo(processFrame_heatmap, CvType.CV_8U);

        // peak detection
        Mat output = new Mat();
        input.copyTo(output);

        /*List<Detection> detections = Detection.detectBalls(processFrame_heatmap, 0.55f, 0.20f);
        for (Detection peak : detections) {
            int x = (int)(((float) peak.cx) * 2.5);
            int y = (int)(((float) peak.cy) * 2.5);

            Imgproc.circle(output, new Point(x, y), 10, new Scalar(0, 0, 255), 3);
        }*/

        List<Peak> peaks = Peak.findLocalMaxima(processFrame_heatmap, 0.2f);
        for (Peak peak : peaks) {
            int x = (int)(((float) peak.x) * 2.5);
            int y = (int)(((float) peak.y) * 2.5);

            Imgproc.circle(output, new Point(x, y), 10, new Scalar(0, 0, 255), 3);
        }

// 2) normalize 0–255
        /*Core.normalize(processFrame_heatmap, processFrame_heatmap, 0, 255, Core.NORM_MINMAX);

        Mat heat8 = new Mat();
        processFrame_heatmap.convertTo(heat8, CvType.CV_8UC1);*/

        return output;
    }
}
