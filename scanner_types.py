from dataclasses import dataclass
import cv2

from typing import TypeVar

V = TypeVar('V', bound='Vec2')

@dataclass(frozen=True)
class Vec2:
    x: int
    y: int
    
    @property
    def neighbors(self: V) -> list[V]:
        return [
            Vec2(self.x - 1, self.y),
            Vec2(self.x, self.y + 1),
            Vec2(self.x + 1, self.y),
            Vec2(self.x, self.y - 1)
        ]

    def as_tuple(self) -> tuple[int, int]:
        return (self.x, self.y)
    
    def __str__(self):
        return f"{self.x}, {self.y}"
    
@dataclass(frozen=True)
class Rect:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1
    
    def could_be_ball(self):
        return self.width >= 2 and self.height >= 2

    def __str__(self):
        return f"({self.x1}, {self.y1}), ({self.x2}, {self.y2})"
    
class ImageCell:
    def __init__(self, position: Vec2, raw_image: cv2.Mat, preserve: bool):
        self.position = position
        self.raw_image = raw_image
        self.preserve = preserve
