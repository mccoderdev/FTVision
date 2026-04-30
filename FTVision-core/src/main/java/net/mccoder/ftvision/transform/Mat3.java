package net.mccoder.ftvision.transform;

public class Mat3 {
    public double[][] m = new double[3][3];

    public Mat3(double... v) {
        m[0][0] = v[0]; m[0][1] = v[1]; m[0][2] = v[2];
        m[1][0] = v[3]; m[1][1] = v[4]; m[1][2] = v[5];
        m[2][0] = v[6]; m[2][1] = v[7]; m[2][2] = v[8];
    }

    public Vec3 mul(Vec3 v) {
        return new Vec3(
                m[0][0]*v.x + m[0][1]*v.y + m[0][2]*v.z,
                m[1][0]*v.x + m[1][1]*v.y + m[1][2]*v.z,
                m[2][0]*v.x + m[2][1]*v.y + m[2][2]*v.z
        );
    }

    public Mat3 mul(Mat3 o) {
        Mat3 r = new Mat3(
                0,0,0, 0,0,0, 0,0,0
        );
        for (int i=0;i<3;i++)
            for (int j=0;j<3;j++)
                for (int k=0;k<3;k++)
                    r.m[i][j] += m[i][k] * o.m[k][j];
        return r;
    }
}
