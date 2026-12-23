"""Match exported YOLO txt files. Agreement is not accuracy against ground truth."""
import argparse
from pathlib import Path
from statistics import median
import math


def read(path):
    boxes = []
    for line in path.read_text().splitlines():
        cls, score, x, y, w, h = map(float, line.split())
        if not (cls in range(5) and 0 <= score <= 1 and 0 < w <= 1 and 0 < h <= 1
                and math.isfinite(x) and math.isfinite(y)):
            raise ValueError(path)
        boxes.append((cls, score, x-w/2, y-h/2, x+w/2, y+h/2, w*h))
    return boxes


def iou(a, b):
    common = max(0, min(a[4], b[4])-max(a[2], b[2])) * max(0, min(a[5], b[5])-max(a[3], b[3]))
    return common / (a[6] + b[6] - common)


def compare(ref, candidate, n, threshold):
    names = {f'frame_{i:06d}.txt' for i in range(n)}
    if any({f.name for f in p.glob('frame_*.txt')} != names for p in (ref, candidate)):
        raise ValueError('Missing or extra frames')
    left = right = changed = 0
    overlaps = []
    for name in sorted(names):
        a, b = read(ref/name), read(candidate/name)
        changed += (ref/name).read_bytes() != (candidate/name).read_bytes()
        left += len(a)
        right += len(b)
        pairs = [(iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[0] == y[0]]
        used_a, used_b = set(), set()
        for overlap, i, j in sorted(pairs, reverse=True):
            if overlap < threshold:
                break
            if i not in used_a and j not in used_b:
                used_a.add(i)
                used_b.add(j)
                overlaps.append(overlap)
    print(f'{candidate.name} frames={n} different_txt={changed} ref_boxes={left} '
          f'boxes={right} same_class_iou>={threshold} matched={len(overlaps)} '
          f'median_iou={median(overlaps) if overlaps else 0:.4f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ref', type=Path)
    p.add_argument('candidate', type=Path, nargs='+')
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--iou', type=float, default=0.5)
    args = p.parse_args()
    for path in args.candidate:
        compare(args.ref, path, args.frames, args.iou)
