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

package net.mccoder.ftvision;

import com.qualcomm.robotcore.hardware.HardwareMap;

import net.mccoder.ftvision.processors.ColorScanner;
import net.mccoder.ftvision.processors.ScanDirection;

import org.firstinspires.ftc.robotcore.external.hardware.camera.WebcamName;
import org.openftc.easyopencv.OpenCvCamera;
import org.openftc.easyopencv.OpenCvCameraFactory;
import org.openftc.easyopencv.OpenCvWebcam;

import java.util.function.Consumer;

public class FTVision {

    public OpenCvWebcam camera;
    public ColorScanner scanner;

    /// Creates a new color scanner.
    ///
    /// This class uses biased camera types, so it may not be suitable for
    /// all FTC teams. If you cannot use this class, you will have to manually
    /// create the pipeline and camera handle using EasyOpenCV.
    public FTVision(HardwareMap hardwareMap, String cameraName, Consumer<OpenCvWebcam> cameraSettings, ScanDirection scanDirection) {
        scanner = new ColorScanner(scanDirection);

        int cameraMonitorViewId = hardwareMap.appContext
                .getResources()
                .getIdentifier("cameraMonitorViewId", "id", hardwareMap.appContext.getPackageName());

        camera = OpenCvCameraFactory.getInstance()
                .createWebcam(hardwareMap.get(WebcamName.class, cameraName), cameraMonitorViewId);

        camera.setPipeline(scanner);

        camera.openCameraDeviceAsync(new OpenCvCamera.AsyncCameraOpenListener()
        {
            @Override
            public void onOpened()
            {
                cameraSettings.accept(camera);
            }

            @Override
            public void onError(int errorCode)
            {
                // TODO: add error handler
            }
        });
    }

}
