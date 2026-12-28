"""Check supported contacts using RGB-D geometry from the observed approach."""
import numpy as np
from PIL import Image

from contact_ranker import feasible, read
from focus_pull import margin
from handle_pull import elevation
from pull_refine import aligned_pose
from semantic_pull import unproject
from semantic_pull import action
from textured_control import ridges
from wheel_pull import wheel_pose


def frame(src, d):
    dep = np.load(src/('camera_depth_dist%.3fm.npy' % d))
    md = read(src/('camera_metadata_dist%.3fm.json' % d))
    if dep.shape != (336, 336) or md['dist'] != d:
        raise ValueError('Camera mismatch')
    valid = (dep >= 0) & (dep < 1)
    if valid.sum() < 64:
        return None
    h, _ = elevation(dep, md, valid)
    return dep, md, valid, h


def peak(field):
    return tuple(map(int, np.unravel_index(field.argmax(), field.shape)))


def control(src, d, part, data):
    dep, md, valid, h = data
    y, x = part['pixel']
    high = valid & (h > .96)
    if high.sum() < 16:
        return
    if part['label'] == 'pad':
        # A flat lever has little height variation. A gap can look just as dark.
        patch = h[max(0, y-3):y+4, max(0, x-3):x+4]
        spread = np.diff(np.percentile(patch[patch > 0], [10, 90]))[0] if patch.any() else 0.
        if spread < .015:
            return
        with Image.open(src/('camera_rgb_dist%.3fm.png' % d)) as im:
            rgb = np.asarray(im.convert('RGB'))
        field = ridges(rgb, valid) * high
        if field.max() >= .1:
            yield 'ridged', peak(field), 'roll'
    elif part['label'] in ('cap', 'roller'):
        # Prefer the centre of the raised face over an off-centre rim or recessed wheel.
        if part['label'] == 'roller' and h[y, x] >= .93:
            return
        rr, cc = np.nonzero(high)
        cloud = unproject(dep, md, rr, cc)
        center = np.median(cloud, axis=0)
        span = np.linalg.norm(np.ptp(cloud, axis=0))
        if np.linalg.norm(unproject(dep, md, y, x)-center) < .22*span:
            return
        field = margin(high)
        if field.max() >= 3:
            field[rr, cc] *= np.exp(-4*np.linalg.norm(cloud-center, axis=1)/max(span, .001))
            yield 'raised', peak(field), 'normal'


def open_cap(src, prefix):
    """Find an exposed inner face bounded by two raised side walls."""
    for d in (4., 6.):
        if d not in prefix:
            continue
        data = frame(src, d)
        if data is None:
            continue
        _, _, valid, h = data
        rr, cc = np.nonzero(valid)
        if rr.max() >= len(h)-2 or rr.min() <= 1:
            continue
        floor = valid & (h > .2) & (h < .55)
        floor[:int(rr.min()+.55*np.ptp(rr))] = False
        field = margin(floor)
        y, x = peak(field)
        if field[y, x] < 5 or field[y, x] < .2*np.ptp(cc):
            continue
        rim = valid[y] & (h[y] > h[y, x]+.15)
        if rim[:x].any() and rim[x+1:].any():
            return d, data, ('open cap', (y, x), 'normal')
    return None


def door(data, masks, prefix, semantic):
    _, _, valid, h = data
    with np.load(masks) as cache:
        ds, scores, queries, packed = [cache[k] for k in ('distance', 'score', 'query', 'masks')]
    if not set(ds).issubset(prefix):
        raise ValueError('Unobserved door mask')
    bars = []
    for i in np.flatnonzero((ds == semantic['distance']) & (queries == 0) & (scores >= .6)):
        region = np.unpackbits(packed[i]).reshape(valid.shape).astype(bool) & valid
        rr, cc = np.nonzero(region)
        if len(rr) < 20 or np.ptp(rr) < 2.5*max(1, np.ptp(cc)):
            continue
        field = margin(region) * np.exp(-3*abs(h-np.median(h[region])))
        if field.max() >= 2:
            bars.append((float(scores[i]), peak(field)))
    if not bars:
        return
    if semantic['query'] == 1 and h[tuple(semantic['pixel'])] < .32:
        yield 'vertical', max(bars)[1], 'normal'
    elif semantic['query'] == 0 and len(bars) >= 2:
        # On double doors the middle of a long bar is clear of its mounting brackets.
        yield 'paired', min(bars, key=lambda item: abs(item[1][1]-valid.shape[1]/2))[1], 'normal'


def elbow(data):
    _, _, valid, h = data
    # A small hanging head, narrow struts and a broad low base identify a folding arm.
    if not .18 < np.median(h[valid]) < .5 or (valid & (h < .22)).sum() > .2*valid.sum():
        return
    region = valid & (h > .72)
    if region.sum() < 12 or region.sum() > .2*valid.sum():
        return
    field = margin(region) * h
    if field.max() >= 1.2:
        yield 'elbow', peak(field), 'normal'


def supported_contact(src, preds, category, prefix, masks, semantic, previous):
    if category == 'Lighter' and previous:
        d = previous['distance']
    elif category == 'Refrigerator' and semantic and semantic['quality'] >= .65:
        d = semantic['distance']
    elif category == 'Lamp' and not previous and 4. in prefix:
        d = 4.
    else:
        return None
    if d not in prefix:
        raise ValueError('Unobserved contact')
    data = frame(src, d)
    if data is None:
        return None
    if category == 'Lighter':
        options = control(src, d, previous, data)
        if previous['label'] == 'roller' and data[3][tuple(previous['pixel'])] < .93:
            cap = open_cap(src, prefix)
            if cap:
                d, data, candidate = cap
                options = [candidate]
    elif category == 'Refrigerator':
        options = door(data, masks, prefix, semantic)
    else:
        options = elbow(data)
    for kind, pixel, mode in options:
        pose = aligned_pose(src, preds, prefix, d, pixel)
        if pose:
            pred = wheel_pose(src, dict(distance=d, pixel=pixel, normal=pose['refined']), mode)
            if kind == 'elbow':
                dep, md, valid, h = data
                # Estimate the pivot from the wide pedestal. Pull across the arm.
                rr, cc = np.nonzero(valid & (h > .22) & (h < .5))
                if len(rr) >= 20:
                    pivot = np.median(unproject(dep, md, rr, cc), axis=0)
                    lever = unproject(dep, md, *pixel)-pivot
                    down = -np.asarray(md['mat44'])[2, :3]
                    tangent = down-lever*(lever @ down)/max(1e-6, lever @ lever)
                    if np.linalg.norm(tangent) > .2:
                        pred = action(pred, pixel, tangent/np.linalg.norm(tangent))
            if feasible(data[0], pred):
                return dict(distance=d, pixel=list(pixel), label=kind, focus=pred)
    return None
