"""RK3588 ablation runs. Use a different output directory for each invocation."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
from statistics import median
from replay import digest
from video_ab import cpu
from check_predictions import compare


# binary, workers, deep copy, preprocess, decoder, capacity
STEPS = {
    'A0': ('ref', 1, 1, 'opencv-legacy', 'ffmpeg', 5),
    'A1': ('ref', 3, 1, 'opencv-legacy', 'ffmpeg', 5),
    'A2': ('ref', 3, 0, 'opencv-legacy', 'ffmpeg', 5),
    'A3': ('ref', 3, 0, 'opencv-fresh', 'ffmpeg', 5),
    'A4': ('ref', 3, 0, 'opencv', 'ffmpeg', 5),
    'A5': ('new', 3, 0, 'opencv', 'ffmpeg', 5),
    'A6': ('new', 3, 0, 'opencv-bound', 'ffmpeg', 5),
    'A7': ('new', 3, 0, 'rga', 'ffmpeg', 5),
    'A8': ('new', 3, 0, 'rga', 'ffmpeg-nv12', 5),
    'A9': ('new', 3, 0, 'rga', 'mpp-copy', 5),
    'A10': ('new', 3, 0, 'rga', 'mpp', 5),
    'A11': ('new', 3, 0, 'rga', 'mpp', 3),
}
SUMMARY = ['fps', 'read_to_result_p50', 'read_to_result_p95', 'read_to_result_p99',
           'read_mean', 'queue_mean', 'pre_mean', 'inference_mean', 'post_mean',
           'ordered_wait_mean', 'cpu_ms_frame', 'boxes']
STAGES = ['read', 'queue', 'pre', 'inference', 'post', 'ordered_wait', 'read_to_result']


def parse(log, frames, step):
    _, workers, _, pre, reader, _ = STEPS[step]
    row = {}
    for line in log.read_text(errors='replace').splitlines():
        fields = dict(re.findall(r'(\w+)=([.\w-]+)', line))
        if 'RESULT reader=' in line:
            row.update(fields)
        if 'STAGE ' in line:
            name = line.split('STAGE ')[1].split()[0]
            if int(fields['n']) != frames:
                raise ValueError(f'Wrong number of samples: {log}')
            for key in ('mean', 'p50', 'p95', 'p99'):
                row[name + '_' + key] = fields[key]
    if (row.get('reader', '').lower() != reader or row['pre'] != pre or
            int(row['threads']) != workers or int(row['frames']) != frames or
            any(name + '_mean' not in row for name in STAGES) or
            abs(float(row['fps']) - frames * 1000 / float(row['wall_ms'])) > .006):
        raise ValueError(f'Unexpected result: {log}')
    return row


def run(a, step, index, order):
    binary, workers, copy, pre, reader, slots = STEPS[step]
    env = dict(os.environ, YOLO_VIDEO_BACKEND=reader, YOLO_PREPROCESS=pre,
               YOLO_DISPLAY='0', YOLO_CONF='0.35', YOLO_NMS='0.40', YOLO_MAX_DET='300',
               YOLO_INFLIGHT=str(slots), YOLO_NPU_POLICY='per-core', YOLO_COPY_FRAME=str(copy))
    path = a.out / f'{index}-{step}.log'
    dest = a.out / step if not index else '-'
    args = [getattr(a, binary), a.model, a.video, str(workers), dest, '0']
    with path.open('w') as log:
        start = cpu()
        subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=120)
        cost = (cpu() - start) * 1000 / a.frames
    row = dict(step=step, run=index, order=order, binary=binary, copy=copy, slots=slots,
               cpu_ms_frame=round(cost, 5))
    row.update(parse(path, a.frames, step))
    print(index, step, row['fps'], row['read_to_result_p95'], row['boxes'], flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ref', 'new', 'model', 'video', 'out'):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--steps', choices=list(STEPS), nargs='+', default=list(STEPS))
    a = p.parse_args()
    if a.frames < 1 or a.rounds < 1 or len(set(a.steps)) != len(a.steps):
        p.error('Need positive counts and unique steps')
    a.out.mkdir(exist_ok=False, parents=True)
    with (a.out / 'inputs.sha256').open('w') as out:
        for role in ('ref', 'new', 'model', 'video'):
            print(digest(getattr(a, role)), role, file=out)
    # Run each stage in order, export and compare outside the timed series.
    counts = {}
    with (a.out / 'predictions.sha256').open('w') as out:
        for i, step in enumerate(a.steps):
            counts[step] = run(a, step, 0, i+1)['boxes']
            for j in range(a.frames):
                path = a.out / step / f'frame_{j:06d}.txt'
                print(digest(path), path.relative_to(a.out), file=out)
            if i:
                print(a.steps[i-1], '->', step, flush=True)
                compare(a.out / a.steps[i-1], a.out / step, a.frames, .5)
    rows = []
    with (a.out / 'runs.csv').open('w', newline='') as out:
        for index in range(1, a.rounds + 1):
            # Reverse on alternate passes to balance warm-up and temperature.
            steps = a.steps if index % 2 else list(reversed(a.steps))
            for order, step in enumerate(steps, 1):
                row = run(a, step, index, order)
                if not rows:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                if row['boxes'] != counts[step]:
                    raise ValueError(f'Box count changed in {index}-{step}')
                writer.writerow(row)
                out.flush()
                rows.append(row)
    with (a.out / 'summary.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['step'] + SUMMARY)
        for step in a.steps:
            writer.writerow([step] + [round(median(float(r[k]) for r in rows
                                                     if r['step'] == step), 6) for k in SUMMARY])


if __name__ == '__main__':
    main()
