import cv2
import numpy as np
import math
import time

from scanner_types import *

def float_str(f: float, n: int):
    """
    Truncates a float f to n decimal places and returns the result as a string.
    """
    if n == 0:
        truncated_num = math.trunc(f)
    else:
        factor = 10**n
        # Shift decimal, truncate, then shift back
        truncated_num = math.trunc(f * factor) / factor
    return str(truncated_num)

def purple_percentage(cell: cv2.Mat) -> bool:
    """
    Returns how much of a cell is purple
    """

    if cell is None or cell.size == 0:
        return 0.0

    h, w = cell.shape[:2]
    total = h * w

    # Convert entire cell to HSV once
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    B, G, R = cv2.split(cell)

    # Vectorized conditions
    hue_ok = (H >= 110) & (H <= 155)
    sat_ok = (S >= 18)
    val_ok = (V >= 25)
    rb_ok  = ((R.astype(int) - G.astype(int)) >= 20) & \
             ((B.astype(int) - G.astype(int)) >= 20)

    mask = hue_ok & sat_ok & val_ok & rb_ok

    purple_count = np.count_nonzero(mask)

    return purple_count / total

def process_image(img: cv2.Mat) -> cv2.Mat:
    """
    Processes an image and highlights the balls inside
    """

    # turn the image into a grid of cells
    cell_size = 24

    h, w = img.shape[:2]
    rows = h // cell_size
    cols = w // cell_size

    cells: list[ImageCell] = []

    for r in range(rows + 1):
        for c in range(cols + 1):
            y1 = r * cell_size
            y2 = (r + 1) * cell_size
            x1 = c * cell_size
            x2 = (c + 1) * cell_size

            cell = img[y1:y2, x1:x2]
            cells.append(ImageCell(Vec2(c, r), cell, False))

    # process the purple percentage of each cell
    cell_result: dict[Vec2, float] = {}

    for cell in cells:
        cell_result[cell.position] = purple_percentage(cell.raw_image)

    # determine if a cell should be shown or not
    show_cell = {k: (v >= 0.1) for k, v in cell_result.items()}
    expand_neighbors(show_cell)

    # next, we need to find regions we want to scan
    scan_regions = locate_balls(show_cell, cols, rows)

    output = img.copy()

    # draw rectangles showing each region
    """for region in scan_regions:
        cv2.rectangle(
            output,
            (region.x1 * cell_size, region.y1 * cell_size),
            (region.x2 * cell_size, region.y2 * cell_size),
            (0, 255, 255),
            1
        )"""

    # scan each region and draw an outline on each ball
    for rect in scan_regions:
        ball = img[(rect.y1 * cell_size):(rect.y2 * cell_size), (rect.x1 * cell_size):(rect.x2 * cell_size)]

        if ball is None or ball.size == 0:
            continue

        for cx, cy, r in process_region(ball):
            cv2.circle(
                output,
                (int(cx + rect.x1 * cell_size), int(cy + rect.y1 * cell_size)),
                int(r),
                (0, 255, 0),
                2
            )

    # draw the grid of cells, currently this is not used
    """output = img.copy()

    for cell in cells:
        c = cell.position.x
        r = cell.position.y

        y1 = r * cell_size
        y2 = (r + 1) * cell_size
        x1 = c * cell_size
        x2 = (c + 1) * cell_size

        if not show_cell[cell.position]:
            output[y1:y2, x1:x2] = 0  # black

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            1
        )

        cv2.putText(
            output,
            float_str(cell_result[cell.position], 2),
            (x1, y2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.2,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            output,
            f"{cell.position}",
            (x1, y2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.2,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )"""

    """for rect in ball_rectangles:
        cv2.rectangle(
            output,
            (rect.x1 * cell_size, rect.y1 * cell_size),
            (rect.x2 * cell_size, rect.y2 * cell_size),
            (255, 0, 0),
            1
        )"""
    
    return output

def expand_neighbors(show_cells: dict[Vec2, bool]):
    """
    Marks a cell as active if it has 2 or more neighbors
    """

    for (position, _) in show_cells.items():
        neighbors = 0

        for neighbor in position.neighbors:
            try:
                if show_cells[neighbor]:
                    neighbors += 1
            except:
                pass

        if neighbors >= 2:
            show_cells[position] = True

def locate_balls(show_cells: dict[Vec2, bool], grid_width: int, grid_height: int) -> list[Rect]:
    """
    Connects individual cells into a rectangle for scanning
    """

    grid = np.zeros((grid_height + 1, grid_width + 1), dtype=np.uint8)
    for (pos, show) in show_cells.items():
        if show:
            grid[pos.y, pos.x] = 1


    num_labels, labels = cv2.connectedComponents(grid)

    rects: list[Rect] = []

    for label in range(1, num_labels):
        ys, xs = np.where(labels == label)
        if len(xs) == 0:
            continue

        min_x = xs.min()
        max_x = xs.max()
        min_y = ys.min()
        max_y = ys.max()

        rects.append(Rect(min_x, min_y, max_x+1, max_y+1))

    return rects

def isolate_purple_mask_strong(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    B, G, R = cv2.split(img)

    # 1. Wide hue range for purple under all lighting
    hue_ok = (H >= 90) & (H <= 175)

    # 2. Adaptive saturation threshold
    #    (handles washed-out or shadowed purple)
    sat_thresh = max(8, np.percentile(S, 10))
    sat_ok = S >= sat_thresh

    # 3. Adaptive value threshold
    #    (handles dark purple under shadows)
    val_thresh = max(10, np.percentile(V, 10))
    val_ok = V >= val_thresh

    # 4. Ratio-based purple dominance (much more robust)
    #    Purple means R and B are both significantly above G
    Rf = R.astype(np.float32)
    Gf = G.astype(np.float32)
    Bf = B.astype(np.float32)

    rb_ratio_ok = (Rf > Gf * 1.12) & (Bf > Gf * 1.12)

    # Combine
    mask = (hue_ok & sat_ok & val_ok & rb_ratio_ok).astype(np.uint8) * 255

    # 5. Clean mask
    kernel = np.ones((3,3), np.uint8)
    #mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    return mask

def fill_mask(mask: cv2.Mat) -> cv2.Mat:
    """
    Fills holes (from the balls) in each mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return filled

def overlay_markers(image, markers):
    """
    Draw watershed markers on a source image
    """
    overlay = image.copy()
    color = 0

    for label in np.unique(markers):
        if label <= 1:
            continue

        c = (0, 255, 0)
        if color % 2 == 0:
            c = (0, 0, 255)
        color += 1

        mask = (markers == label).astype(np.uint8) * 255
        overlay[mask == 255] = (
            0.6 * overlay[mask == 255] + 
            0.4 * np.array(c)
        ).astype(np.uint8)

    return overlay

def process_region(region: cv2.Mat) -> list[tuple[int, int, int]]:
    """
    Find balls inside of a region
    """

    mask = isolate_purple_mask_strong(region)
    mask = fill_mask(mask)

    # find edges
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5,5), 0)
    sharp = cv2.addWeighted(gray, 1.8, blur, -0.9, 0)

    gx = cv2.Sobel(sharp, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(sharp, cv2.CV_32F, 0, 1, ksize=5)

    grad = cv2.magnitude(gx, gy)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask_border = cv2.dilate(mask, kernel, iterations=1)

    grad = cv2.bitwise_and(grad, mask_border)
    grad_color = cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)

    # find foreground
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, fg = cv2.threshold(dist, 0.65 * dist.max(), 255, cv2.THRESH_BINARY)
    fg = fg.astype(np.uint8)

    # find background and unknown region
    bg = cv2.dilate(mask, None, iterations=3)
    unknown = cv2.subtract(bg, fg)

    # run watershed
    num_labels, markers = cv2.connectedComponents(fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = markers.astype(np.int32)

    markers = cv2.watershed(grad_color, markers)

    # find balls from each marker
    balls = []
    for label in np.unique(markers):
        if label <= 1:
            continue

        region_mask = (markers == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = contours[0]  # the arc boundary

        (x, y), r = cv2.minEnclosingCircle(cnt)
        cx, cy = int(x), int(y)
        r = float(r)

        balls.append((cx, cy, int(r)))

    return balls

def main():
    img = cv2.imread('media/IMG_0462.jpg', cv2.IMREAD_COLOR)

    if img is None:
        print("Error: Could not read image file. Check the path.")
    else:
        # process the image
        scaled = cv2.resize(img, None, fx=0.15, fy=0.15, interpolation=cv2.INTER_AREA)

        start = time.perf_counter()
        output = process_image(scaled)
        end = time.perf_counter()

        elapsed_time = end - start
        print(f"Processing took: {elapsed_time:.4f} seconds")

        cv2.imshow('Testing OpenCV - Original', scaled)
        cv2.imshow('Testing OpenCV - Output', output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    """cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        
        # If frame is read correctly, ret is True
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break
            
        frame = process_image(frame)

        # Display the resulting frame
        cv2.imshow('Live Camera Feed', frame)

        # Break the loop when 'q' key is pressed
        if cv2.waitKey(1) == ord('q'):
            break"""

if __name__ == '__main__':
    main()

#
# Unused functions
#

def extract_ball_locations(show_cells: dict[ImageCell, bool], grid_width: int, grid_height: int) -> list[Rect]:
    show_cells = show_cells.copy()

    output: list[Rect] = []

    for (position, show) in show_cells.items():
            if show:
                # expand the cell vertically
                start_x = position.x
                start_y = position.y
                height = 0

                # we have the height
                for y in range(0, 10):
                    try:
                        if not show_cells[Vec2(start_x, start_y + y)]:
                            height = y
                            break
                    except:
                        # most likely out of bounds
                        height = y
                        break

                # expand the cell horizontally
                width = 0
                for x in range(0, 10):
                    for y in range(0, height):
                        try:
                            if show_cells[Vec2(start_x + x, start_y + y)]:
                                show_cells[Vec2(start_x + x, start_y + y)] = False
                            else:
                                width = x
                                break
                        except:
                            # most likely out of bounds
                            width = x
                            break

                    # stop!
                    if width != 0:
                        break

                rect = Rect(start_x, start_y, start_x + width, start_y + height)

                output.append(rect)

    for rect in output.copy():
        if not rect.could_be_ball():
            #print("Removing small ball...")
            output.remove(rect)

    return output

def find_local_maxima(dist, size=9):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    local_max = cv2.dilate(dist, kernel)
    peaks = (dist == local_max) & (dist > 0.1)   # threshold removes noise
    return peaks.astype(np.uint8) * 255

def fill_holes(mask):
    h, w = mask.shape
    flood = np.zeros((h+2, w+2), np.uint8)

    floodfilled = mask.copy()
    cv2.floodFill(floodfilled, flood, (0,0), 255)

    inv = cv2.bitwise_not(floodfilled)
    filled = mask | inv
    return filled

def process_region(region: cv2.Mat) -> list[tuple[int, int, int]]:
    contrast1 = increase_contrast(region)
    contrast2 = isolate_purple(contrast1)
    contrast3 = cv2.convertScaleAbs(contrast2, alpha=1.5, beta=0.0)
    gray = cv2.cvtColor(contrast3, cv2.COLOR_BGR2GRAY)

    """sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges

    # Compute gradient magnitude
    gradient_magnitude = cv2.magnitude(sobelx, sobely)

    # Convert to uint8
    edge_img = cv2.convertScaleAbs(gradient_magnitude)"""

    edge_img = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(edge_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    pts_smooth = cv2.approxPolyDP(cnt, epsilon=2.0, closed=True)
    pts = pts_smooth[:,0,:]

    k = curvature(pts)

    Z = k.reshape(-1,1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, _ = cv2.kmeans(Z, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

    balls = []
    for cluster_id in [0,1]:
        cluster_pts = pts[labels.ravel() == cluster_id]
        if len(cluster_pts) >= 5:
            ellipse = cv2.fitEllipse(cluster_pts)
            (cx, cy), (major, minor), angle = ellipse
            radius = min(major, minor) / 2
            balls.append((cx, cy, radius))

    tmp = region.copy()
    cv2.drawContours(tmp, contours, -1, (0, 0, 255), 2)
    cv2.imshow("Tmp1", tmp)
    cv2.imshow("Tmp2", gray)
    cv2.waitKey(0)

    return balls

def curvature(points):
    dx = np.gradient(points[:,0])
    dy = np.gradient(points[:,1])
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    k = np.abs(dx*ddy - dy*ddx) / (dx*dx + dy*dy + 1e-6)**1.5
    return k

def isolate_purple(img: cv2.Mat) -> cv2.Mat:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    b, g, r = cv2.split(img)

    # More tolerant RB dominance
    rb_ok = (r.astype(np.int16) - g.astype(np.int16) >= 10) & \
            (b.astype(np.int16) - g.astype(np.int16) >= 10)

    # Expanded hue range (purple shifts under shadows)
    hue_ok = (h >= 100) & (h <= 165)

    # Lower saturation threshold (washed-out purple)
    sat_ok = (s >= 10)

    # Lower value threshold (dark purple in shadows)
    val_ok = (v >= 15)

    mask = (hue_ok & sat_ok & rb_ok & val_ok).astype(np.uint8) * 255

    return cv2.bitwise_and(img, img, mask=mask)

def increase_contrast(img: cv2.Mat) -> cv2.Mat:
    """
    Taken from https://stackoverflow.com/a/41075028
    """
    lab= cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)

    # Applying CLAHE to L-channel
    # feel free to try different values for the limit and grid size:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l_channel)

    # merge the CLAHE enhanced L-channel with the a and b channel
    limg = cv2.merge((cl,a,b))

    # Converting image from LAB Color model to BGR color spcae
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    return enhanced_img

def is_purple_pixel(bgr):
    b, g, r = bgr

    # Convert to HSV
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = hsv

    # Hue band for FTC purple (very broad)
    hue_ok = 110 <= h <= 155     # 250–300 degrees

    # Allow low saturation (FTC purple is often washed out)
    sat_ok = s >= 18

    # Purple must have red and blue stronger than green
    rb_ok = (int(r) - int(g) >= 20) and (int(b) - int(g) >= 20)

    # Avoid near-black shadows
    val_ok = v >= 25

    return hue_ok and sat_ok and rb_ok and val_ok

def neighbor_score(grid, r, c):
    total = 0
    count = 0

    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in grid:
                total += grid[(nr, nc)]
                count += 1

    return total / count
