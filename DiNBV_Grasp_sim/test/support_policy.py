"""Check projected contacts against the selected RGB-D image before pulling."""
from collections import Counter

import numpy as np

from action_ranker import sha
from contact_ranker import feasible, read
from focus_pull import margin
from handle_pull import elevation
from hybrid_distance_selector.evaluation import load_split_manifest
from prediction_formats import _direction, manipllm_contact, validate_manipllm_prediction
from semantic_pull import normal_at, unproject


def frames(plan):
    for row in plan['rows']:
        selected = set()
        for group in ('framed', 'full'):
            for values in row[group]['choices'].values():
                selected.update(d for d in values if d is not None)
        for d in sorted(selected, reverse=True):
            yield row['scene'], d


def inputs(src, d):
    dep = np.load(src/('camera_depth_dist%.3fm.npy' % d))
    md = read(src/('camera_metadata_dist%.3fm.json' % d))
    if md['dist'] != d or dep.shape != (336, 336):
        raise ValueError('Bad camera')
    return dep, md


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-7:
        raise ValueError('Degenerate direction')
    return v/length


def pose(pred, pixel, axis):
    """Quantize a prescribed suction axis while preserving the projected roll."""
    up = unit(axis)
    roll = unit(_direction(pred, r'gripper\s+forward'))
    tangent = roll-up*(roll @ up)
    if np.linalg.norm(tangent) < .1:
        tangent = np.cross(up, np.eye(3)[np.argmin(abs(up))])
    forward = unit(tangent)
    text = ('The contact point is (%d, %d), the gripper up direction is %s '
            'the gripper forward direction is %s' % (
                *pixel, np.rint(50*up).astype(int).tolist(), np.rint(50*forward).astype(int).tolist()))
    return validate_manipllm_prediction(text)


def support(frame, point, axis):
    """Surface alignment and fraction of the suction footprint near its tangent plane."""
    dep, md = frame
    axis = unit(axis)
    normal = normal_at(dep, md, point)
    if not 0 <= dep[point] < 1 or normal is None:
        return np.zeros(2)
    center = unproject(dep, md, *point)
    radius = int(np.clip(np.ceil(.012*md['camera_matrix'][0][0]/center[0]), 2, 12))
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    disk = x*x+y*y <= radius*radius
    yy, xx = y[disk]+point[0], x[disk]+point[1]
    valid = (yy >= 0) & (xx >= 0) & (yy < dep.shape[0]) & (xx < dep.shape[1])
    yy, xx = yy[valid], xx[valid]
    ok = (dep[yy, xx] >= 0) & (dep[yy, xx] < 1)
    diff = unproject(dep, md, yy[ok], xx[ok])-center
    fraction = np.sum(abs(diff @ normal) <= .003)/disk.sum()
    return np.array([abs(normal @ axis), fraction])


def prefer_local(local, tracked, weight, gap):
    delta = np.asarray(local)-np.asarray(tracked)
    return bool(weight*delta[0]+(1-weight)*delta[1] > gap+1e-9)


def arm_site(depth, md, height, point):
    """Reject a broad low support when a narrow elevated linkage is visible."""
    valid = (depth >= 0) & (depth < 1)
    if not valid[point] or height[point] >= .5 or np.median(height[valid]) >= .5:
        return None
    upper = valid & (height > .72)
    if upper.sum() < 20 or upper.sum() > .25*valid.sum():
        return None
    field = margin(upper)*height
    field[:3] = field[-3:] = field[:, :3] = field[:, -3:] = 0
    candidate = tuple(map(int, np.unravel_index(field.argmax(), field.shape)))
    if field[candidate] < 1.5:
        return None
    rr, cc = np.nonzero(valid & (height < .5))
    pivot = np.median(unproject(depth, md, rr, cc), axis=0)
    lever = unproject(depth, md, *candidate)-pivot
    if np.linalg.norm(lever) < .05:
        return None
    down = -np.asarray(md['mat44'])[2, :3]
    arm = unit(lever)
    tangent = down-arm*(arm @ down)
    if np.linalg.norm(tangent) < .1:
        return None
    return candidate, unit(unit(tangent)+down)


def arm_prediction(src, first, current, pred):
    dep, md = current
    far, camera = inputs(src, first)
    _, bounds = elevation(far, camera, (far >= 0) & (far < 1))
    valid = (dep >= 0) & (dep < 1)
    if valid.sum() < 64:
        return None
    height, _ = elevation(dep, md, valid, bounds)
    site = arm_site(dep, md, height, manipllm_contact(pred))
    if site is None:
        return None
    result = pose(pred, *site)
    return result if feasible(dep, result) else None


def prepare(a):
    p = read(a.parent/'plan.json')
    g = read(a.parent/'complete/proposals.json')
    groups = load_split_manifest(a.split)['splits']
    if (p['split'] != sha(a.split) or p['root'] != str(a.root)
            or g['plan'] != sha(a.parent/'plan.json')
            or [r['scene'] for r in p['rows']] != groups['test_seen']+groups['test_unseen']):
        raise ValueError('Different approach')
    single = {(r['scene'],r['distance']):r for r in g['original']}
    old = dict(single)
    old.update({(r['scene'],r['distance']):r for r in g['rows']})
    if list(frames(p)) != list(old):
        raise ValueError('Action set mismatch')
    policy = read(a.work/'validation.json')
    if policy['split'] != p['split'] or policy['source'] != sha(a.rank/'validation/candidates.json'):
        raise ValueError('Validation mismatch')
    gate = policy['chosen']
    corrections, restore = [], []
    for row in p['rows']:
        s = row['scene']
        src = a.root/'data'/s
        for k in frames(dict(rows=[row])):
            _, d = k
            job, base = old[k], single[k]
            pred = job['prediction']
            if not pred:
                continue
            if d < row['complete'] and s.split('_')[1] == 'Lamp':
                alternative = arm_prediction(src, p['grid'][0], inputs(src, d), pred)
                if alternative and alternative != pred:
                    corrections.append(dict(scene=s, distance=d, label='linkage',
                                            prediction=alternative, reference=p['grid'][0]))
            if (d < row['complete'] or not job['label'].startswith('tracked_')
                    or job['reference'] <= d or base['label'] in ('original', 'invalid')):
                continue
            target = inputs(src, d)
            if not feasible(target[0], base['prediction']):
                continue
            scores = [support(target, manipllm_contact(t), _direction(t, r'gripper\s+up'))
                      for t in (base['prediction'], pred)]
            if prefer_local(*scores, gate['weight'], gate['gap']):
                restore.append(dict(scene=s, distance=d, scores=np.array(scores).tolist(),
                                    prediction=base['prediction']))
    print('new',len(corrections),'local',len(restore),Counter(r['scene'].split('_')[1] for r in restore))
    return dict(source=sha(a.parent/'complete/proposals.json'), policy=sha(a.work/'validation.json'),
                rows=corrections, restore=restore)
