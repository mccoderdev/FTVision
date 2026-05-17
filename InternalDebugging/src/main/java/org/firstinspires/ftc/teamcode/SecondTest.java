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

import net.mccoder.ftvision.FTVision;
import net.mccoder.ftvision.processors.ScanDirection;

import org.firstinspires.ftc.robotcore.external.hardware.camera.controls.ExposureControl;
import org.firstinspires.ftc.robotcore.external.hardware.camera.controls.GainControl;
import org.openftc.easyopencv.OpenCvCameraRotation;

import java.util.concurrent.TimeUnit;

@TeleOp(name = "SecondTest", group = "Linear OpMode")
public class SecondTest extends LinearOpMode {
    @Override
    public void runOpMode() {
        FTVision ftVision = new FTVision(
            hardwareMap,
            "Webcam 1",
            camera -> {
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
            },
            ScanDirection.Right
        );

        ftVision.scanner.isDebug = true;

        waitForStart();

        while (opModeIsActive()) {
            sleep(50);
        }
    }
}
