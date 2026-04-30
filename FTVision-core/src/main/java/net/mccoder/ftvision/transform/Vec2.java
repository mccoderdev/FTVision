package net.mccoder.ftvision.transform;

import androidx.annotation.NonNull;

public class Vec2 {

    public double x;
    public double y;

    public Vec2(double x, double y) {
        this.x = x;
        this.y = y;
    }

    @NonNull
    @Override
    public String toString() {
        return this.x + ", " + this.y;
    }
}
