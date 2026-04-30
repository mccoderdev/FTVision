package net.mccoder.ftvision.transform;

public class Vec3 {
    public double x, y, z;

    public Vec3(double x, double y, double z) {
        this.x = x; this.y = y; this.z = z;
    }

    public Vec3 add(Vec3 o) {
        return new Vec3(x + o.x, y + o.y, z + o.z);
    }

    public Vec3 mul(double s) {
        return new Vec3(x * s, y * s, z * s);
    }

    public Vec3 normalize() {
        double m = Math.sqrt(x*x + y*y + z*z);
        return new Vec3(x/m, y/m, z/m);
    }
}
