"""Machine vision labs. All reported coordinates refer to the EXIF-oriented input."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parent
FILES = [
    "图像滤波用图.jpg",
    "车道线检测用图.jpg",
    "学号识别用图.jpg",
    "校园共享单车检测用图.jpg",
]


def load(index):
    with Image.open(ROOT / "实验用图" / FILES[index]) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def scaled(im, limit):
    copy = im.copy()
    copy.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    return copy


def save_view(rgb, out):
    Image.fromarray(rgb).save(out, quality=93)


def correlate(gray, kernel):
    # Replicate border pixels. Shift each of nine neighborhoods and sum by hand.
    height, width = gray.shape
    padded = np.pad(gray, 1, mode="edge")
    result = np.zeros_like(gray)
    for row in range(3):
        for col in range(3):
            result += kernel[row][col] * padded[row : row + height, col : col + width]
    return result


def filters(im, out):
    rgb = np.asarray(scaled(im, 1200))
    gray = (rgb.astype(np.float32) * [0.299, 0.587, 0.114]).sum(axis=2)
    k = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
    # Mathematical convolution rotates the supplied kernel by 180 degrees.
    gx = correlate(gray, k[::-1, ::-1])
    gy = correlate(gray, k.T[::-1, ::-1])
    magnitude = np.sqrt(gx * gx + gy * gy)
    save_view(np.uint8(magnitude * (255 / max(1, magnitude.max()))), out / "sobel.png")
    np.save(out / "kernel_signed.npy", gx.astype(np.float32))
    save_view(
        np.uint8(np.clip(128 + gx * (127 / max(1, abs(gx).max())), 0, 255)),
        out / "kernel.png",
    )

    counts = [[0] * 256 for _ in range(3)]
    for channel in range(3):
        for value in rgb[:, :, channel].tobytes():
            counts[channel][value] += 1
    np.save(out / "histogram.npy", np.array(counts))
    chart = Image.new("RGB", (900, 440), "white")
    pen = ImageDraw.Draw(chart)
    peak = max(max(c) for c in counts)
    pen.text((75, 16), "RGB histogram | pixels per intensity", fill="black")
    for i in range(5):
        y = 385 - 80 * i
        pen.line((75, y, 840, y), fill="lightgray")
        pen.text((8, y - 6), str(round(peak * i / 4)), fill="black")
    for value in (0, 64, 128, 192, 255):
        pen.text((75 + 3 * value, 395), str(value), fill="black")
    for c, color in zip(counts, ("red", "green", "blue")):
        pen.line(
            [(75 + 3 * x, 385 - 320 * n / peak) for x, n in enumerate(c)],
            fill=color,
            width=2,
        )
    chart.save(out / "histogram.png")

    center = gray[1:-1, 1:-1]
    codes = np.zeros(center.shape, np.uint8)
    for bit, (dy, dx) in enumerate(
        [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    ):
        neighbor = gray[
            1 + dy : 1 + dy + center.shape[0], 1 + dx : 1 + dx + center.shape[1]
        ]
        codes |= (neighbor >= center).astype(np.uint8) << bit
    lbp_counts = [0] * 256
    for code in codes.tobytes():
        lbp_counts[code] += 1
    np.save(out / "texture.npy", np.asarray(lbp_counts) / codes.size)
    save_view(codes, out / "lbp.png")
    save_view(rgb, out / "input.jpg")
    return {
        "处理宽高": list(rgb.shape[1::-1]),
        "每通道像素数": sum(counts[0]),
        "LBP有效中心数": int(codes.size),
        "最高频LBP编码": int(np.argmax(lbp_counts)),
    }


def lanes(im, out):
    rgb = np.asarray(scaled(im, 1200))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Local brightness contrast retains faded paint on sunlit and shaded asphalt.
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((19, 19), np.uint8))
    paint = ((gray.astype(int) - opened > 22) & (gray > 125)).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 45, 125)
    edges &= cv2.dilate(paint, np.ones((3, 3), np.uint8))
    roi = np.zeros_like(gray)
    poly = np.float32(
        [(0, 0.53), (0.37, 0.265), (0.52, 0.265), (1, 0.61), (1, 0.75), (0, 0.75)]
    ) * [w, h]
    cv2.fillPoly(roi, [poly.astype(np.int32)], 255)
    edges &= roi
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (12, 42, 125), (42, 255, 255)) & roi
    white = cv2.inRange(hsv, (0, 0, 185), (179, 55, 255)) & roi
    masks = [
        cv2.Canny(yellow, 40, 120),
        cv2.Canny(white, 40, 120) & cv2.dilate(edges, np.ones((5, 5), np.uint8)),
    ]
    groups = [[], []]
    for side, mask in enumerate(masks):
        segments = cv2.HoughLinesP(
            mask, 1, np.pi / 180, 12, minLineLength=10, maxLineGap=14
        )
        for x1, y1, x2, y2 in [] if segments is None else segments[:, 0]:
            if abs(y2 - y1) < 8:
                continue
            slope = (x2 - x1) / (y2 - y1)
            intercept = x1 - slope * y1
            top = (slope * 0.28 * h + intercept) / w
            if 0.31 < top < 0.56 and 0.34 < abs(slope) < 1.6 and int(slope > 0) == side:
                groups[int(slope > 0)].append((slope, intercept, x1, y1, x2, y2))
    display = rgb.copy()
    found = []
    for side, group in zip(("左", "右"), groups):
        if not group:
            continue
        # Vote for collinear segments using their x positions at two scanlines.
        lines = np.array(group)
        samples = lines[:, 0:1] * np.array([0.32 * h, 0.55 * h]) + lines[:, 1:2]
        neighbors = (
            np.max(abs(samples[:, None, :] - samples[None, :, :]), axis=2) < 0.035 * w
        )
        lengths = np.hypot(lines[:, 4] - lines[:, 2], lines[:, 5] - lines[:, 3])
        keep = neighbors[np.argmax(neighbors @ lengths)]
        seg = lines[keep]
        slope, offset = np.polyfit(seg[:, [3, 5]].ravel(), seg[:, [2, 4]].ravel(), 1)
        low, high = seg[:, [3, 5]].min(), seg[:, [3, 5]].max()
        paint_mask = yellow if side == "左" else white
        centers = []
        for row in range(int(0.28 * h), int(0.70 * h), 3):
            expected = slope * row + offset
            xs = np.flatnonzero(paint_mask[row])
            close = xs[abs(xs - expected) < 0.032 * w]
            if close.size >= 2:
                centers.append((row, np.median(close)))
        if len(centers) > 10:
            ys, xs = np.array(centers).T
            slope, offset = np.polyfit(ys, xs, 1)
            low, high = ys.min(), ys.max()
        pts = [
            (int(np.clip(slope * y + offset, 0, w - 1)), int(y)) for y in (low, high)
        ]
        cv2.line(display, *pts, (255, 65, 28), 6, cv2.LINE_AA)
        found.append(
            {
                "侧": side,
                "端点": [
                    [round(x * im.width / w), round(y * im.height / h)] for x, y in pts
                ],
                "支持线段": int(keep.sum()),
            }
        )
    save_view(display, out / "lanes.jpg")
    save_view(edges, out / "edges.png")
    return {"车道边界": found}


def digits(im, out):
    import torch
    from train_digits import DigitCNN, WEIGHTS

    rgb = np.asarray(scaled(im, 1800))
    h, w = rgb.shape[:2]
    red = rgb[:, :, 0]
    # On ruled paper the red channel suppresses the red horizontal rules.
    _, mask = cv2.threshold(red, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    boxes = sorted((cv2.boundingRect(c) for c in contours), key=lambda b: b[0])
    boxes = [
        b for b in boxes if 0.10 * h < b[3] < 0.65 * h and b[2] < 0.2 * w and b[2] >= 3
    ]
    if not boxes:
        raise ValueError("未分割到数字，请检查照片对比度")
    patches = []
    for x, y, bw, bh in boxes:
        digit = mask[y : y + bh, x : x + bw]
        ratio = 20 / max(bw, bh)
        small = cv2.resize(
            digit,
            (max(1, round(bw * ratio)), max(1, round(bh * ratio))),
            interpolation=cv2.INTER_AREA,
        )
        # Match MNIST centroid alignment, preserving the aspect ratio.
        patch = np.zeros((28, 28), np.uint8)
        sh, sw = small.shape
        patch[4 : 4 + sh, 4 : 4 + sw] = small
        m = cv2.moments(patch)
        shift = np.float32(
            [[1, 0, 13.5 - m["m10"] / m["m00"]], [0, 1, 13.5 - m["m01"] / m["m00"]]]
        )
        centered = cv2.warpAffine(patch, shift, (28, 28))
        thicker = cv2.dilate(
            centered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        ink = cv2.addWeighted(centered, 0.5, thicker, 0.5, 0)
        # Broaden thin pen strokes around the MNIST center.
        patches.append(
            cv2.warpAffine(ink, np.float32([[1.3, 0, -4.05], [0, 1, 0]]), (28, 28))
        )
    model = DigitCNN()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    with torch.inference_mode():
        prob = model(
            torch.from_numpy(np.stack(patches)).unsqueeze(1).float() / 255
        ).softmax(1)
    result = prob.argmax(1).tolist()
    display = rgb.copy()
    for (x, y, bw, bh), label in zip(boxes, result):
        cv2.rectangle(display, (x, y), (x + bw, y + bh), (15, 150, 88), 3)
        cv2.putText(
            display,
            str(label),
            (x, max(30, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (15, 125, 65),
            3,
        )
    save_view(display, out / "digits.jpg")
    save_view(
        cv2.resize(
            np.hstack(patches), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST
        ),
        out / "patches.png",
    )
    return {
        "学号": "".join(map(str, result)),
        "逐位概率": [round(v, 3) for v in prob.max(1).values.tolist()],
        "MNIST测试正确数": state["correct"],
        "MNIST测试总数": 10000,
    }


def bikes(im, out):
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms

    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    weight = ROOT / "models" / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    model.eval()
    w, h = im.size
    tiles = [(0, 0, w, h)]
    # Overlapping full-frame sliding windows enlarge distant parked bicycles.

    def starts(length, size):
        return sorted(
            set(list(range(0, length - size, round(size * 0.65))) + [length - size])
        )

    for fraction in (0.22, 0.32):
        size = round(min(w, h) * fraction)
        tiles.extend(
            (x, y, x + size, y + size) for y in starts(h, size) for x in starts(w, size)
        )
    boxes, scores = [], []
    with torch.inference_mode():
        for i in range(0, len(tiles), 6):
            batch = tiles[i : i + 6]
            predictions = model(
                [
                    to_tensor(im.crop(t).resize((320, 320), Image.Resampling.BILINEAR))
                    for t in batch
                ]
            )
            for (x, y, r, b), pred in zip(batch, predictions):
                keep = (pred["labels"] == 2) & (pred["scores"] >= 0.50)
                local = pred["boxes"][keep]
                # Ignore truncated boxes touching internal tile boundaries.
                intact = (
                    ((local[:, 0] > 2) | (x == 0))
                    & ((local[:, 1] > 2) | (y == 0))
                    & ((local[:, 2] < 318) | (r == w))
                    & ((local[:, 3] < 318) | (b == h))
                )
                boxes.extend(
                    local[intact] * torch.tensor([(r - x) / 320, (b - y) / 320] * 2)
                    + torch.tensor([x, y] * 2)
                )
                scores.extend(pred["scores"][keep][intact])
    preview = np.array(scaled(im, 1400))
    result = []
    if boxes:
        boxes = torch.stack(boxes)
        scores = torch.stack(scores)
        for i in nms(boxes, scores, 0.40):
            rect = [round(v) for v in boxes[i].tolist()]
            score = round(scores[i].item(), 3)
            result.append({"框": rect, "置信度": score})
            x, y, r, b = np.rint(
                np.array(rect) * ([preview.shape[1] / w, preview.shape[0] / h] * 2)
            ).astype(int)
            cv2.rectangle(preview, (x, y), (r, b), (245, 62, 22), 2)
            cv2.putText(
                preview,
                str(len(result)),
                (x, max(12, y - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 45, 10),
                2,
            )
    save_view(preview, out / "bikes.jpg")
    return {"检测框数": len(result), "自行车": result}
