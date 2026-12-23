"""Paired RK3588 video replay. Use a new output directory. No camera or display."""
import argparse
import csv
import os
from pathlib import Path
import re
import resource
import subprocess
from statistics import median
from replay import digest
from check_predictions import compare

CONFIGS = [('ffmpeg', 'opencv', 5), ('mpp', 'rga', 5), ('mpp', 'rga', 3)]
METRICS = ('fps', 'read_to_result_p50', 'read_to_result_p95', 'read_to_result_p99',
           'pre_mean', 'post_mean', 'inference_mean', 'queue_mean', 'ordered_wait_mean',
           'read_mean', 'cpu_ms_per_frame')


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def run(a, config, variant, pair, order, export=None):
    reader, pre, slots = config
    name = f'{pair}-{reader}-{pre}-{slots}-{variant}'
    env = dict(os.environ, YOLO_VIDEO_BACKEND=reader, YOLO_PREPROCESS=pre,
               YOLO_INFLIGHT=str(slots), YOLO_NPU_POLICY='per-core',
               YOLO_DISPLAY='0', YOLO_CONF='0.35', YOLO_NMS='0.40', YOLO_MAX_DET='300')
    cmd = [getattr(a, variant), a.model, a.video, '3', export or '-', '0']
    log = a.out / (name + '.log')
    with log.open('w') as f:
        start = cpu()
        subprocess.run(cmd, env=env, check=True, stdout=f, stderr=subprocess.STDOUT, timeout=120)
        cpu_ms = 1000 * (cpu() - start)
    row = dict(pair=pair, order=order, variant=variant, slots=slots)
    for line in log.read_text(errors='replace').splitlines():
        fields = dict(re.findall(r'(\w+)=([.\w-]+)', line))
        if 'RESULT reader=' in line:
            row.update(fields)
        if 'STAGE ' in line:
            if int(fields['n']) != a.frames:
                raise ValueError(f'Bad stage samples: {log}')
            stage = line.split('STAGE ')[1].split()[0]
            for stat in ('mean', 'p50', 'p95', 'p99'):
                row[stage + '_' + stat] = fields[stat]
    row['cpu_ms_per_frame'] = round(cpu_ms / a.frames, 4)
    if (int(row['frames']) != a.frames or row['reader'].lower() != reader or
            row['pre'] != pre or int(row['threads']) != 3 or not all(k in row for k in METRICS)):
        raise ValueError(f'Bad backend, timing or frame count: {log}')
    if not export:
        print(name, row['fps'], row['read_to_result_p95'], row['boxes'], flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'after', 'model', 'video', 'out'):
        p.add_argument(name, type=lambda x: Path(x).resolve())
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--frames', type=int, default=300)
    a = p.parse_args()
    if a.rounds < 1 or a.frames < 1:
        p.error('rounds and frames must be positive')
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / 'inputs.txt').open('w') as f:
        for path in (a.before, a.after, a.model, a.video):
            print(digest(path), path, file=f)
    # Untimed full-video passes warm each path and verify exported predictions.
    variants = ['before', 'after']
    errors = []
    with (a.out / 'predictions.sha256').open('w') as f:
        for config in CONFIGS:
            dirs = []
            for variant in variants:
                dest = a.out / ('-'.join(map(str, config)) + '-' + variant)
                run(a, config, variant, 'check', 0, dest)
                dirs.append(dest)
                for path in sorted(dest.glob('frame_*.txt')):
                    print(digest(path), path.relative_to(a.out), file=f)
            compare(*dirs, a.frames, .5)
            if any(digest(path) != digest(dirs[1]/path.name) for path in dirs[0].glob('frame_*.txt')):
                errors.append(config)
    rows = []
    with (a.out / 'runs.csv').open('w', newline='') as out:
        for i in range(a.rounds):
            j = i % len(CONFIGS)
            for config in CONFIGS[j:] + CONFIGS[:j]:
                for order, variant in enumerate(variants[::(-1 if i % 2 else 1)], start=1):
                    row = run(a, config, variant, i + 1, order)
                    if not rows:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                    out.flush()
    with (a.out / 'summary.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['reader', 'pre', 'slots', 'metric', 'before', 'after', 'delta_pct'])
        for reader, pre, slots in CONFIGS:
            for key in METRICS:
                b, c = (median(float(r[key]) for r in rows if r['reader'].lower() == reader
                               and r['pre'] == pre and r['slots'] == slots and r['variant'] == v)
                        for v in variants)
                writer.writerow([reader, pre, slots, key, round(b, 5), round(c, 5),
                                 round(100*(c/b-1), 3) if b else ''])
    if errors:
        raise ValueError(f'Prediction changes in {errors}')


if __name__ == '__main__':
    main()
