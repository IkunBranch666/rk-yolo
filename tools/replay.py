"""Repeat offline video runs on the RK3588. Raw logs + CSV; no prediction I/O."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'model', 'video', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--frames', type=int, default=300)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / 'inputs.txt').open('w') as f:
        for path in (a.binary, a.model, a.video):
            print(digest(path), path, file=f)
    configs = [('ffmpeg', 'opencv', 3, 5), ('ffmpeg', 'rga', 3, 5),
               ('mpp', 'rga', 3, 5), ('mpp', 'rga', 3, 3), ('mpp', 'rga', 1, 3)]
    with (a.out / 'runs.csv').open('w', newline='') as out:
        writer = None
        for r in range(a.rounds):
            for backend, pre, workers, slots in configs[r % len(configs):] + configs[:r % len(configs)]:
                name = f'{r+1}-{backend}-{pre}-{workers}-{slots}'
                env = dict(os.environ, YOLO_CONF='0.35', YOLO_NMS='0.40', YOLO_MAX_DET='300',
                           YOLO_INFLIGHT=str(slots), YOLO_NPU_POLICY='per-core',
                           YOLO_VIDEO_BACKEND=backend, YOLO_PREPROCESS=pre, YOLO_DISPLAY='0')
                cmd = [a.binary, a.model, a.video, str(workers), '-', '0']
                log = a.out / (name + '.log')
                with log.open('w') as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True,
                                   env=env, timeout=120)
                row = dict(run=r+1, slots=slots)
                for line in log.read_text(errors='replace').splitlines():
                    fields = dict(re.findall(r'(\w+)=([.\w-]+)', line))
                    if 'RESULT reader=' in line:
                        row.update(fields)
                    if 'STAGE ' in line:
                        stage = line.split('STAGE ')[1].split()[0]
                        for stat in ('mean', 'p50', 'p95', 'p99'):
                            row[stage + '_' + stat] = fields[stat]
                if (int(row['frames']) != a.frames or row['reader'].lower() != backend or
                        row['pre'] != pre or 'read_to_result_p95' not in row):
                    raise ValueError(f'Unexpected backend, frame count or timings: {log}')
                if not writer:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(name, row['fps'], row['read_to_result_p95'], flush=True)


if __name__ == '__main__':
    main()
