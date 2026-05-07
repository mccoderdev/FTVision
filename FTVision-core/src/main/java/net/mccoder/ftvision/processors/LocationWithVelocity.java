package net.mccoder.ftvision.processors;

import org.opencv.core.Point;

public class LocationWithVelocity {

    public double velX;
    public double velY;
    public Point prediction;

    public LocationWithVelocity(double velX, double velY, Point prediction) {
        this.velX = velX;
        this.velY = velY;
        this.prediction = prediction;
    }
}
