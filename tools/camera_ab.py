"""Live 640x480 YUYV / 30 fps test. No frames, detections or video are saved."""
import argparse
import csv
import os
from pathlib import Path
import re
from statistics import median
import subprocess

STEPS = {
    'C0': ('opencv', False, 'opencv'),
    'C1': ('native', False, 'opencv'),
    'C2': ('opencv', True, 'opencv'),
    'C3': ('native', True, 'opencv'),
    'C4': ('native', True, 'rga'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'device', 'model', 'out'):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--frames', type=int, default=90)
    args = p.parse_args()
    if args.rounds < 1 or args.frames < 1:
        p.error('rounds and frames must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    data = []
    with (args.out/'runs.csv').open('w', newline='') as f:
        for run in range(1, args.rounds+1):
            for step in list(STEPS)[::1 if run % 2 else -1]:
                backend, pipeline, prep = STEPS[step]
                env = dict(os.environ, YOLO_PREPROCESS=prep, YOLO_NPU_POLICY='per-core',
                           YOLO_CONF='0.35', YOLO_NMS='0.40', YOLO_MAX_DET='300')
                cmd = [args.binary, backend, args.device, str(args.frames),
                       args.model if pipeline else '-']
                path = args.out/f'{run}-{step}.log'
                with path.open('w') as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=30 + args.frames/10, env=env)
                line = next(s for s in path.read_text(errors='replace').splitlines()
                            if 'SENSOR backend=' in s)
                row = dict(step=step, run=run, pre=prep if pipeline else 'none')
                row.update(re.findall(r'(\w+)=([.\w-]+)', line))
                if (row['backend'] != backend or int(row['pipeline']) != int(pipeline)
                        or int(row['received']) != args.frames
                        or sum(int(row[k]) for k in ('completed','dropped','damaged')) != args.frames):
                    raise ValueError(path)
                if not data:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                data.append(row)
                print(run, step, line, flush=True)
    with (args.out/'summary.csv').open('w', newline='') as f:
        metrics = ['capture_fps','output_fps','read_p95','worker_p95','cpu_ms']
        counts = ['received','completed','dropped','damaged','gaps']
        w = csv.writer(f)
        w.writerow(['step'] + metrics + counts)
        for step in STEPS:
            items = [r for r in data if r['step']==step]
            w.writerow([step] + [round(median(float(r[k]) for r in items),5) for k in metrics] +
                       ['NA' if int(items[0][k]) < 0 else sum(int(r[k]) for r in items)
                        for k in counts])


if __name__ == '__main__':
    main()
