package net.mccoder.ftvision.transform;

public class Transformer {
    // Image constants
    private final int frameWidth;
    private final int frameHeight;

    // Camera constants
    private final double horizontalFovDeg;
    private final double verticalFovDeg;
    private final double camHeight;       // cm above floor
    private final double camPitchDeg;     // down-positive
    private final double camYawOffsetDeg; // left-positive, relative to robot
    private final double camRollDeg;      // currently unused
    private final double camOffsetX;      // cm, forward from robot center
    private final double camOffsetY;      // cm, left from robot center

    private final double cx;
    private final double cy;

    public Transformer(
            int frameWidth,
            int frameHeight,
            double horizontalFovDeg,
            double verticalFovDeg,
            double camHeight,
            double camPitchDeg,
            double camYawOffsetDeg,
            double camRollDeg,
            double camOffsetX,
            double camOffsetY
    ) {
        this.frameWidth = frameWidth;
        this.frameHeight = frameHeight;
        this.horizontalFovDeg = horizontalFovDeg;
        this.verticalFovDeg = verticalFovDeg;
        this.camHeight = camHeight;
        this.camPitchDeg = camPitchDeg;
        this.camYawOffsetDeg = camYawOffsetDeg;
        this.camRollDeg = camRollDeg;
        this.camOffsetX = camOffsetX;
        this.camOffsetY = camOffsetY;

        this.cx = frameWidth / 2.0;
        this.cy = frameHeight / 2.0;
    }

    // Rotate around Z (yaw), then around Y (pitch)
    private static Vec3 rotateYawPitch(Vec3 v, double yaw, double pitch) {
        // yaw around Z (CCW, +Y left)
        double cy = Math.cos(yaw);
        double sy = Math.sin(yaw);
        double x1 =  cy * v.x - sy * v.y;
        double y1 =  sy * v.x + cy * v.y;
        double z1 =  v.z;

        // pitch around Y (nose up positive; we’ll pass -pitch for down-positive)
        double cp = Math.cos(pitch);
        double sp = Math.sin(pitch);
        double x2 =  cp * x1 + sp * z1;
        double y2 =  y1;
        double z2 = -sp * x1 + cp * z1;

        return new Vec3(x2, y2, z2);
    }

    public Vec2 calculatePosition(
            Vec2 point,
            double robotX,
            double robotY,
            double robotRotation   // radians, CCW, 0 = +X field
    ) {
        // 1. Pixel → angles in camera image
        double normX = (point.x - cx) / frameWidth;   // -0.5 .. 0.5
        double normY = (point.y - cy) / frameHeight;  // -0.5 .. 0.5

        double angleX = Math.toRadians(normX * horizontalFovDeg); // left/right
        double angleY = Math.toRadians(normY * verticalFovDeg);   // up/down

        // 2. Ray in camera frame (OpenCV-style: X right, Y down, Z forward)
        Vec3 rayCam = new Vec3(
                -Math.tan(angleX),    // right
                -Math.tan(angleY),    // down
                1.0                  // forward
        ).normalize();

        // 3. Convert camera frame → robot frame before mount rotation
        // Robot frame: X forward, Y left, Z up
        // Mapping: forward = Zc, left = -Xc, up = -Yc
        Vec3 rayRobotBase = new Vec3(
                rayCam.z,        // forward
                -rayCam.x,       // left
                -rayCam.y        // up
        ).normalize();

        // 4. Apply camera yaw offset and pitch (down-positive)
        double yawOffset = Math.toRadians(camYawOffsetDeg);   // left-positive
        double pitchDown = Math.toRadians(camPitchDeg);       // down-positive
        // rotateYawPitch uses pitch as nose-up positive → pass -pitchDown
        Vec3 rayRobot = rotateYawPitch(rayRobotBase, yawOffset, -pitchDown);

        // 5. Ray-floor intersection (floor Z=0, camera at Z=camHeight)
        // P(t) = (camOffsetX, camOffsetY, camHeight) + t * rayRobot
        // Z(t) = 0 → camHeight + t * rayRobot.z = 0
        double t = -camHeight / rayRobot.z;

        double hitX_robot = camOffsetX + t * rayRobot.x; // forward from robot center
        double hitY_robot = camOffsetY + t * rayRobot.y; // left from robot center

        // Flip forward axis: our math ended up with -X as forward
        hitX_robot = -hitX_robot;

        // 6. Rotate from robot frame to field frame
        double cosR = Math.cos(robotRotation);
        double sinR = Math.sin(robotRotation);

        double fieldX = robotX + hitX_robot * cosR - hitY_robot * sinR;
        double fieldY = robotY + hitX_robot * sinR + hitY_robot * cosR;

        return new Vec2(fieldX, fieldY);
    }
}

/*public class Transformer {
    // Image constants
    private final int frameWidth;
    private final int frameHeight;

    // Camera constants
    private final double horizontalFovDeg;
    private final double verticalFovDeg;
    private final double camHeight;
    private final double camPitchDeg; // pitch
    private final double camYawOffsetDeg; // yaw offset from the rest of the robot
    private final double camRollDeg; // roll
    private final double camOffsetX; // how far it is away from the center
    private final double camOffsetY;

    // robot position is not a constant

    private final double cx;
    private final double cy;

    /// Creates a new transformer
    public Transformer(int frameWidth, int frameHeight, double horizontalFovDeg, double verticalFovDeg, double camHeight, double camPitchDeg, double camYawOffsetDeg, double camRollDeg, double camOffsetX, double camOffsetY) {
        this.frameWidth = frameWidth;
        this.frameHeight = frameHeight;
        this.horizontalFovDeg = horizontalFovDeg;
        this.verticalFovDeg = verticalFovDeg;
        this.camHeight = camHeight;
        this.camPitchDeg = camPitchDeg;
        this.camYawOffsetDeg = camYawOffsetDeg;
        this.camRollDeg = camRollDeg;
        this.camOffsetX = camOffsetX;
        this.camOffsetY = camOffsetY;

        this.cx = (double) frameWidth / 2;
        this.cy = (double) frameHeight / 2;
    }

    public Vec2 calculatePosition(
            Vec2 point,
            double robotX,
            double robotY,
            double robotRotation
    ) {
        // 1. Pixel → angles
        double angleX = Math.toRadians((point.x - cx) / frameWidth  * horizontalFovDeg);
        double angleY = Math.toRadians((point.y - cy) / frameHeight * verticalFovDeg);

        // 2. Pixel → ray in camera coordinates
        Vec3 rayCam = new Vec3(
                Math.tan(angleX),   // left/right
                Math.tan(angleY),   // up/down
                1.0                 // forward
        ).normalize();

        System.out.println("rayCam = " + rayCam.x + ", " + rayCam.y + ", " + rayCam.z);

        // 3. Build full camera rotation (yaw * pitch * roll)
        double yaw   = Math.toRadians(camYawOffsetDeg);
        double pitch = Math.toRadians(camPitchDeg);
        double roll  = Math.toRadians(camRollDeg);

        Mat3 Rcam = R_yaw(yaw).mul(
            R_pitch(pitch).mul(
                R_roll(roll)
            )
        );

        // 4. Rotate ray into robot coordinates
        Vec3 rayRobot = Rcam.mul(rayCam);

        // 5. Ray-floor intersection (floor is z=0)
        double t = -camHeight / rayRobot.z;

        double hitX_robot = camOffsetX + t * rayRobot.x;
        double hitY_robot = camOffsetY + t * rayRobot.y;

        // 6. Rotate into field coordinates using robot heading
        double cosR = Math.cos(robotRotation);
        double sinR = Math.sin(robotRotation);

        double ballFieldX = robotX + hitX_robot * cosR - hitY_robot * sinR;
        double ballFieldY = robotY + hitX_robot * sinR + hitY_robot * cosR;

        return new Vec2(ballFieldX, ballFieldY);
    }

    public static Mat3 R_roll(double r) {
        return new Mat3(
                1, 0, 0,
                0, Math.cos(r), -Math.sin(r),
                0, Math.sin(r),  Math.cos(r)
        );
    }

    public static Mat3 R_pitch(double p) {
        return new Mat3(
                Math.cos(p), 0, -Math.sin(p),
                0, 1, 0,
                Math.sin(p), 0, Math.cos(p)
        );
    }

    public static Mat3 R_yaw(double y) {
        return new Mat3(
                Math.cos(y), -Math.sin(y), 0,
                Math.sin(y),  Math.cos(y), 0,
                0, 0, 1
        );
    }
}
*/