"""Validate sample counts and summary statistics of archived or new RK3588 runs."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def validate_video(lines, frames=300):
    for row in lines:
        check(int(row['frames']) == frames, 'frame count')
        check(abs(float(row['fps']) - frames * 1000 / float(row['wall_ms'])) < .006, 'fps')
        for key in ('read','pre','inference','post','queue','ordered_wait','read_to_result'):
            p = [float(row[key+'_'+q]) for q in ('p50','p95','p99')]
            check(0 <= p[0] <= p[1] <= p[2], key + ' percentiles')


def fmt(x):
    return str(x.quantize(Decimal('.01'), rounding=ROUND_HALF_UP))


def report(lines, keys, n):
    seen = {}
    for r in lines:
        k = tuple(r[v] for v in keys)
        seen.setdefault(k, []).append(r)
    for k, rs in seen.items():
        check(len(rs) == n, 'missing runs ' + str(k))
        check(len({r.get('pair', r.get('run')) for r in rs}) == n, 'duplicate run ' + str(k))
        check(len({r['boxes'] for r in rs}) == 1, 'unstable box count ' + str(k))
        fps, p95 = [median(Decimal(r[m]) for r in rs) for m in ('fps','read_to_result_p95')]
        print(*k, fmt(fps), 'fps', 'P95', fmt(p95), 'ms')


def archived():
    root = Path(__file__).resolve().parents[1] / 'experiments/data'
    for file, cols, n, count in [
            ('rk-paths.csv', ['reader','pre','threads','slots'], 3, 15),
            ('rk-day1.csv', ['variant','reader','pre','threads','slots'], 6, 36)]:
        data = rows(root/file)
        check(len(data) == count, 'wrong number of rows')
        validate_video(data)
        print(file)
        report(data,cols,n)
    for file, expected in [('rk-cpu.csv',24), ('cpu-x86.csv',48)]:
        data = rows(root/file)
        check(len(data)==expected and all(int(r['frames'])==160 for r in data), file)
        for r in data:
            check(abs(float(r['cpu_stage_fps']) - 160000/float(r['wall_ms'])) < .001, file)
        print(file, len(data), 'rows validated')


def verify_run(root):
    for sub in ['video','camera','full']:
        folder=root/sub
        if sub == 'camera' and not folder.exists():
            print('Camera results unavailable')
            continue
        data=rows(folder/'runs.csv')
        summary=rows(folder/'summary.csv')
        expected = {f'A{i}' for i in range(12)} if sub == 'video' else (
            {f'C{i}' for i in range(5)} if sub == 'camera' else {'A0','A2','A10','A11'})
        check({r['step'] for r in summary} == expected == {r['step'] for r in data}, sub)
        check(len(summary)==len(expected), sub + ' summary duplicates')
        if sub != 'camera':
            validate_video(data)
            report(data,['step'],4)
            preds = {}
            for line in (folder/'predictions.sha256').read_text().splitlines():
                digest, name = line.split()
                check(name not in preds and len(digest)==64, 'bad prediction manifest')
                preds[name]=digest
            check(len(preds)==300*len(expected), 'prediction count')
            for step in expected:
                check(all(f'{step}/frame_{i:06d}.txt' in preds for i in range(300)), step)
            for a,b in [('A0','A1'),('A1','A2'),('A2','A3'),('A3','A4'),('A4','A5'),
                        ('A5','A6'),('A9','A10'),('A10','A11'),('A0','A2')]:
                if a in expected and b in expected:
                    changed=sum(preds[f'{a}/frame_{i:06d}.txt']!=preds[f'{b}/frame_{i:06d}.txt']
                                for i in range(300))
                    print(a,b,changed,'changed files')
                    check(not changed, 'review prediction differences between '+a+' and '+b)
        else:
            for r in data:
                check(int(r['received']) == sum(int(r[k]) for k in ['completed','damaged','dropped']),
                      'camera accounting')
        for r in summary:
            items=[x for x in data if x['step']==r['step']]
            check(len(items)==4 and {int(x['run']) for x in items}==set(range(1,5)), 'missing run')
            for k,v in r.items():
                if k=='step':continue
                vals=[float(x[k]) for x in items]
                if v == 'NA':
                    check(k=='gaps' and max(vals)<0,'unexpected NA')
                    continue
                value=sum(vals) if k in ['received','completed','dropped','damaged','gaps'] else median(vals)
                check(abs(value-float(v))<1e-5,sub+'/'+k)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', nargs='?', type=Path)
    args=parser.parse_args()
    if args.run_dir:
        verify_run(args.run_dir)
    else:
        archived()
