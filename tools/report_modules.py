"""Generate a Markdown table for each controlled experiment from its run directory."""
import argparse
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from statistics import median
from verify_modules import rows, verify_run


def fmt(x, digits=2):
    return str(D(x).quantize(D('1e-'+str(digits)), rounding=ROUND_HALF_UP))


def pct(x, y):
    return ('+' if y>x else '') + fmt(100*(y/x-1))+'%'


def read_group(root, name):
    raw = rows(root/name/'runs.csv')
    keys = ['output_fps','read_p95','worker_p95','cpu_ms'] if name=='camera' else [
        'fps','read_to_result_p50','read_to_result_p95','read_to_result_p99','pre_mean',
        'read_mean','inference_mean','post_mean','queue_mean','ordered_wait_mean','cpu_ms_frame']
    data = {}
    for step in dict.fromkeys(r['step'] for r in raw):
        batch = sorted([row for row in raw if row['step']==step], key=lambda r:int(r['run']))
        result = {key: median(D(r[key]) for r in batch) for key in keys}
        result['series'] = [D(r[keys[0]]) for r in batch]
        if name=='camera':
            for k in ['completed','damaged','dropped','gaps']:
                result[k] = sum(int(r[k]) for r in batch)
        else:
            result['boxes'] = batch[0]['boxes']
        data[step] = result
    return data


def table(header, body):
    print('| '+' | '.join(header)+' |')
    print('|---'+'|---:'*(len(header)-1)+'|')
    for r in body:
        print('| '+' | '.join(map(str,r))+' |')
    print()


def compare(data, pairs, metric='fps'):
    changes=[]
    for desc, left, right in pairs:
        a,b=data[left],data[right]
        wins=sum(y>x for x,y in zip(a['series'],b['series']))
        changes.append([desc+' '+left+' → '+right,fmt(a[metric]),fmt(b[metric]),
                        pct(a[metric],b[metric]),str(wins)+'/4'])
    table(['只改动的条件','前 FPS','后 FPS','变化','更快轮数'],changes)


def main(root):
    video=read_group(root,'video')
    print('## 视频逐项实测\n')
    labels=['1 到 3 实例','去掉每帧深拷贝','有效区预处理','复用临时图','INT8 查表和候选筛选',
            '绑定 RKNN 输入','改用 RGA3','切换 NV12 软件对照','改用 MPP 解码并交付 NV12',
            'DMA-BUF 直接交接','五槽改三槽']
    compare(video,[(label,f'A{i}',f'A{i+1}') for i,label in enumerate(labels)])
    table(['组','FPS','P95','读帧','排队','预处理','推理','后处理','保序等待','CPU / 帧','框数'],
          [[k,fmt(t['fps']),fmt(t['read_to_result_p95'])]+
           [fmt(t[x],3) for x in ['read_mean','queue_mean','pre_mean','inference_mean',
                                   'post_mean','ordered_wait_mean','cpu_ms_frame']]+[t['boxes']]
           for k,t in video.items()])
    print('各阶段取单轮均值的中位数，单位为毫秒。进程 CPU 时间含初始化并累计所有线程。框数为一次 300 帧回放的总数。更快轮数按同轮 FPS 严格比较。\n')
    if (root/'camera/summary.csv').exists():
        cam=read_group(root,'camera')
        print('## USB 相机实测\n')
        compare(cam,[('仅采集，改原生 V4L2','C0','C1'),('相同推理，改原生 V4L2','C2','C3'),
                     ('原生采集后加 RGA 与绑定','C3','C4')], 'output_fps')
        table(['组','交付 FPS','读取 P95','worker P95','CPU / 帧','完成','丢新','损坏','序号跳变'],
              [[k,fmt(t['output_fps']),fmt(t['read_p95']),
                fmt(t['worker_p95']) if t['worker_p95']>=0 else '—',fmt(t['cpu_ms'],3),
                t['completed'],t['dropped'],t['damaged'],t['gaps'] if t['gaps']>=0 else 'NA']
               for k,t in cam.items()])
        print('计时为毫秒。完成、丢新、损坏及序号跳变为四轮合计。NA 表示 OpenCV 未提供序号。\n')
    print('## 独立完整链路复测\n')
    full=read_group(root,'full')
    table(['组','FPS','P50 ms','P95 ms','P99 ms','CPU ms / 帧','框数'],
          [[k]+[fmt(t[x]) for x in ['fps','read_to_result_p50','read_to_result_p95',
                                   'read_to_result_p99','cpu_ms_frame']]+[t['boxes']] for k,t in full.items()])
    for a,b in [('A0','A10'),('A2','A10'),('A10','A11')]:
        print('- '+a+' → '+b+'，吞吐 '+pct(full[a]['fps'],full[b]['fps'])+
              '，P95 '+pct(full[a]['read_to_result_p95'],full[b]['read_to_result_p95'])+'。')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    import contextlib
    import sys
    with contextlib.redirect_stdout(sys.stderr):
        verify_run(a.root)
    main(a.root)
