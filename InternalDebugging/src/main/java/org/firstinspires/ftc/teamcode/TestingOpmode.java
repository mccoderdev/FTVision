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

import net.mccoder.ftvision.processors.ColorDetection;
import net.mccoder.ftvision.processors.ColorScanner;
import net.mccoder.ftvision.processors.ScanDirection;

import org.firstinspires.ftc.robotcore.external.hardware.camera.WebcamName;
import org.firstinspires.ftc.robotcore.external.hardware.camera.controls.ExposureControl;
import org.firstinspires.ftc.robotcore.external.hardware.camera.controls.GainControl;
import org.openftc.easyopencv.OpenCvCamera;
import org.openftc.easyopencv.OpenCvCameraFactory;
import org.openftc.easyopencv.OpenCvCameraRotation;
import org.openftc.easyopencv.OpenCvWebcam;

import java.util.ArrayDeque;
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
        ColorScanner scanner = new ColorScanner(ScanDirection.Left);
        scanner.isDebug = true;

        camera.setPipeline(scanner);

        camera.openCameraDeviceAsync(new OpenCvCamera.AsyncCameraOpenListener()
        {
            @Override
            public void onOpened()
            {
                ExposureControl exposureControl = camera.getExposureControl();
                exposureControl.setMode(ExposureControl.Mode.Manual);
                exposureControl.setExposure(30000, TimeUnit.MICROSECONDS);

                GainControl gainControl = camera.getGainControl();
                gainControl.setGain(30);

                camera.startStreaming(
                        320,
                        240,
                        OpenCvCameraRotation.UPRIGHT
                );
            }

            @Override
            public void onError(int errorCode)
            {

            }
        });

        waitForStart();

        ArrayDeque<ColorDetection> detections = new ArrayDeque<>();
        boolean seesBall = false;
        while (opModeIsActive()) {
            if (scanner.detection.point != null) {
                seesBall = true;
                detections.addLast(scanner.detection);
            } else {
                seesBall = false;
            }

            while (detections.size() > 3) detections.removeFirst();

            // get velocity
            if (seesBall) {
                ColorDetection a = detections.getFirst();
                ColorDetection b = detections.getLast();

                double dt = (b.time - a.time) / 1e9;
                double vx = (b.point.x - a.point.x) / dt;
                double vy = (b.point.y - a.point.y) / dt;

                telemetry.addData("Velocity X", vx);
                telemetry.addData("Velocity Y", vy);
            } else {
                telemetry.addLine("No ball is in the frame!");
            }

            telemetry.update();
        }

        /*waitForStart();
        scanner.canDetect = true;

        ElapsedTime timer = new ElapsedTime();

        float pitch = 10.0f;
        float verticalFov = 35.0f;

        while (opModeIsActive()) {
            /*if (scanner.canPredictVelocity()) {
                // ask for the prediction
                LocationWithVelocity prediction =  scanner.predictVelocityAndLocation(60);
                telemetry.addData("Prediction", prediction.prediction);
                telemetry.addData("Velocity X", prediction.velX);
                telemetry.addData("Velocity Y", prediction.velY);

                Vec2 position = transformer.calculatePosition(
                    new Vec2(prediction.prediction.x, prediction.prediction.y),
                    0.0f,
                    0.0f,
                    0.0f
                );

                telemetry.addData("Predicted Location", position);
            } else {
                telemetry.addLine("Cannot make prediction...");
            }*

            Transformer transformer = new Transformer(
                    320,
                    240,
                    60,
                    verticalFov,
                    39.0,
                    pitch,
                    0.0f,
                    0.0f,
                    0.0f,
                    0.0f
            );

            if (scanner.detection != null) {
                Vec2 position = transformer.calculatePosition(
                        new Vec2(scanner.detection.x, scanner.detection.y),
                        0.0f,
                        0.0f,
                        0.0f
                );

                telemetry.addData("Predicted Location", position);
            }

            telemetry.addData("Pitch", pitch);

            telemetry.update();

            if (timer.milliseconds() > 70 && gamepad1.dpad_up) {
                pitch += 1.0f;
                timer.reset();
            }

            if (timer.milliseconds() > 70 && gamepad1.dpad_down) {
                pitch -= 1.0f;
                timer.reset();
            }

            if (timer.milliseconds() > 100 && gamepad1.dpad_right) {
                verticalFov += 1.0f;
                timer.reset();
            }

            if (timer.milliseconds() > 100 && gamepad1.dpad_left) {
                verticalFov -= 1.0f;
                timer.reset();
            }
        }*/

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
