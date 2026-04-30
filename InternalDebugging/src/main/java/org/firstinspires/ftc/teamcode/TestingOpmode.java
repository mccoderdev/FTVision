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

package org.firstinspires.ftc.teamcode;

import com.qualcomm.robotcore.eventloop.opmode.LinearOpMode;
import com.qualcomm.robotcore.eventloop.opmode.TeleOp;

import net.mccoder.ftvision.processors.ColorScanner;
import net.mccoder.ftvision.processors.CoreScanner;
import net.mccoder.ftvision.processors.MLScanner;
import net.mccoder.ftvision.processors.SobelScanner;
import net.mccoder.ftvision.transform.Transformer;
import net.mccoder.ftvision.transform.Vec2;

import org.firstinspires.ftc.robotcore.external.hardware.camera.WebcamName;
import org.firstinspires.ftc.robotcore.external.hardware.camera.controls.ExposureControl;
import org.firstinspires.ftc.robotcore.external.hardware.camera.controls.GainControl;
import org.firstinspires.ftc.vision.VisionPortal;
import org.opencv.core.Point;
import org.openftc.easyopencv.OpenCvCamera;
import org.openftc.easyopencv.OpenCvCameraFactory;
import org.openftc.easyopencv.OpenCvCameraRotation;
import org.openftc.easyopencv.OpenCvWebcam;

import java.util.concurrent.TimeUnit;

@TeleOp(name = "TestingOpmode", group = "Linear OpMode")
public class TestingOpmode extends LinearOpMode {

    @Override
    public void runOpMode() {
        int cameraMonitorViewId = hardwareMap.appContext
                .getResources()
                .getIdentifier("cameraMonitorViewId", "id", hardwareMap.appContext.getPackageName());

        OpenCvWebcam camera = OpenCvCameraFactory.getInstance()
                .createWebcam(
                        hardwareMap.get(WebcamName.class, "Webcam 1"), cameraMonitorViewId);

        //camera.setPipeline(new MLScanner(hardwareMap, telemetry));
        Transformer transformer = new Transformer(
            320,
            240,
            60,
            45,
            39.0,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f
        );
        ColorScanner scanner = new ColorScanner();
        camera.setPipeline(scanner);

        camera.openCameraDeviceAsync(new OpenCvCamera.AsyncCameraOpenListener()
        {
            @Override
            public void onOpened()
            {
                ExposureControl exposureControl = camera.getExposureControl();
                exposureControl.setMode(ExposureControl.Mode.Manual);
                exposureControl.setExposure(120000, TimeUnit.MICROSECONDS);

                GainControl gainControl = camera.getGainControl();
                gainControl.setGain(30);

                camera.startStreaming(320, 240, OpenCvCameraRotation.UPRIGHT);
            }

            @Override
            public void onError(int errorCode)
            {

            }
        });

        waitForStart();
        scanner.canDetect = true;

        while (opModeIsActive()) {
            if (scanner.canPredictLocation()) {
                // ask for the prediction
                Point prediction =  scanner.predictLocation(telemetry, 60);
                telemetry.addData("Prediction", prediction);

                Vec2 position = transformer.calculatePosition(
                    new Vec2(prediction.x, prediction.y),
                    0.0f,
                    0.0f,
                    0.0f
                );

                telemetry.addData("Predicted Location", position);
            } else {
                telemetry.addLine("Cannot make prediction...");
            }

            telemetry.update();
            //sleep(100);
        }

        /*VisionPortal.Builder builder = new VisionPortal.Builder();

        builder.setCamera(BuiltinCameraDirection.BACK);
        builder.addProcessor(coreScanner);
        builder.setCameraResolution(new Size(544, 288));
        visionPortal = builder.build();

        waitForStart();

        while (opModeIsActive()) {
            sleep(50);
        }*/
    }
}
