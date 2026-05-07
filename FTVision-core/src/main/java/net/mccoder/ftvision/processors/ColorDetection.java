package net.mccoder.ftvision.processors;

import net.mccoder.ftvision.transform.Vec2;

public class ColorDetection {
    public Vec2 point;
    public long time;

    public ColorDetection(Vec2 point, long time) {
        this.point = point;
        this.time = time;
    }
}
