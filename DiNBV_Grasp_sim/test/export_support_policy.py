"""Build replay inputs from a frozen approach and validation calibration."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2

from action_ranker import sha
from contact_ranker import read
from support_policy import frames, prepare


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def export(a):
    state = read(a.parent/'plan.json')
    proposals = read(a.parent/'complete/proposals.json')
    changes = prepare(a)
    original = {(j['scene'], j['distance']):j for j in proposals['original']}
    jobs = dict(original)
    groups = {'linkage': set(), 'local': set()}
    for job in proposals['rows']:
        jobs[job['scene'], job['distance']] = job
    for job in changes['rows']:
        pair = job['scene'], job['distance']
        jobs[pair] = job
        groups['linkage'].add(pair)
    for job in changes['restore']:
        pair = job['scene'], job['distance']
        if original[pair]['label'] in ('pad', 'roller', 'ridged'):
            if pair in groups['linkage'] or original[pair]['prediction'] != job['prediction']:
                raise ValueError('Inconsistent local contact')
            jobs[pair] = original[pair]
            groups['local'].add(pair)
    if list(frames(state)) != list(jobs):
        raise ValueError('Different selected views')
    if a.scope != 'all':
        selected = groups[a.scope]
        if not selected:
            raise ValueError('Empty subset')
        state = dict(state, rows=[dict(scene=s, full=dict(choices=dict(replay=[d])),
                                      framed=dict(choices={})) for s,d in jobs if (s,d) in selected])
    rows = [jobs[k] for k in frames(state)]
    a.out.mkdir()
    write(a.out/'plan.json', state)
    write(a.out/'actions.json', dict(plan=sha(a.out/'plan.json'), pilot=False, rows=rows,
                                    source=changes['source'], calibration=changes['policy'], scope=a.scope))
    print(a.scope, len(rows), sha(a.out/'actions.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root','parent','split','work','rank','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--scope', choices=('all', 'local', 'linkage'), default='all')
    cv2.setNumThreads(1)
    export(parser.parse_args())
