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

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.openftc.easyopencv.OpenCvPipeline;

public class SobelScanner extends OpenCvPipeline {

    Mat gray = new Mat();
    Mat blur = new Mat();
    Mat sharp = new Mat();
    Mat gradientX = new Mat();
    Mat gradientY = new Mat();
    Mat gradient = new Mat();

    @Override
    public Mat processFrame(Mat input) {
        Imgproc.cvtColor(input, gray, Imgproc.COLOR_BGR2GRAY);

        // TODO: trim to exclude areas outside the field

        Imgproc.GaussianBlur(gray, blur, new Size(5, 5), 0);

        Core.addWeighted(gray, 1.8, blur, -0.9, 0, sharp);

        Imgproc.Sobel(sharp, gradientX, CvType.CV_32F, 1, 0, 5);
        Imgproc.Sobel(sharp, gradientY, CvType.CV_32F, 0, 1, 5);

        Core.magnitude(gradientX, gradientY, gradient);
        Core.normalize(gradient, gradient, 0, 255, Core.NORM_MINMAX);

        // convert gradient to uint8
        gradient.convertTo(gradient, CvType.CV_8UC1);

        return gradient;
    }
}
