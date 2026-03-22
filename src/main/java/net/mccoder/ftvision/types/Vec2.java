package net.mccoder.ftvision.types;

public class Vec2 {

    public int x;
    public int y;

    public Vec2(int x, int y) {
        this.x = x;
        this.y = y;
    }


    public Vec2[] getNeighbors() {
        return new Vec2[] {
            new Vec2(this.x - 1, this.y),
            new Vec2(this.x, this.y + 1),
            new Vec2(this.x + 1, this.y),
            new Vec2(this.x, this.y - 1)
        };
    }
}
