"""Complete a fresh ManipLLM sweep with SAM3 and exactly one physical replay."""
import json
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image

from semantic_views import VIEWS, segment


def read(path):
    return json.loads(path.read_text())


def refine_live(args, row, prefix, digest, grids=None):
    import torch
    from policy_sources import compatible, file_hash
    from field_policy import alternative, replace
    from pull_tokens import VIEWS as FIELD_VIEWS, tokens
    from hybrid_distance_selector.feature_extractor import DINOv3BaseFeatureExtractor

    policy = read(args.field_policy)
    identity = policy["identity"]
    if (identity["split"] != digest or identity["weights"] != file_hash(args.field_weights)
            or identity["branch"] != "field" or any(
                not compatible(file, identity[key])
                for key, file in (("code", "pull_refine.py"), ("selector", "field_policy.py"),
                                  ("field", "pull_field.py")))):
        raise ValueError("Contact scorer and calibration do not match")
    with np.load(args.field_weights) as f:
        heads = dict(f)
    if str(heads.pop("split")) != digest:
        raise ValueError("Incorrect training split")
    src = args.root/"data"/row["scene"]
    enc = DINOv3BaseFeatureExtractor(device="cpu")
    ds = [d for d in FIELD_VIEWS if d in prefix]
    batch = []
    for d in ds:
        with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as im:
            batch.append(enc.transform(im.convert("RGB")))
    x = tokens(enc.backbone, torch.stack(batch)).astype(np.float16).astype(np.float32)
    if grids is not None:
        grids.update(zip(ds, x))
    candidate = alternative(row, src, args.sweep, prefix, heads, dict(zip(ds, x)))
    use_override = False
    if getattr(args, "specialist_policy", None):
        from specialist_policy import override
        specialist = read(args.specialist_policy)
        expected = dict(code=specialist["identity"]["code"],
                        calibration=file_hash(args.field_policy), split=digest)
        if specialist["identity"] != expected or not compatible("specialist_policy.py", expected["code"]):
            raise ValueError("Specialist policy does not match this calibration")
        use_override = override(candidate, specialist, row["scene"].split("_")[1])
    if candidate and (use_override or replace(candidate, policy["rules"][candidate["branch"]])):
        return candidate
    return None


def segment_prefix(args, scene, prefix):
    import torch
    from global_nbv.visibility import SAM3TargetSegmenter
    torch.manual_seed(42)
    model = SAM3TargetSegmenter(str(args.checkpoint), confidence_threshold=.03)
    records = []
    for d in prefix:
        if d not in VIEWS:
            continue
        with Image.open(args.root/"data"/scene/("camera_rgb_dist%.3fm.png" % d)) as im:
            for score, query, mask in segment(model.processor, im.convert("RGB"), scene.split("_")[1]):
                records.append((d, score, query, mask))
    with (args.out/"part_masks.npz").open("xb") as handle:
        np.savez_compressed(handle, distance=[t[0] for t in records], score=[t[1] for t in records],
                            query=[t[2] for t in records], masks=np.array([t[3] for t in records], np.uint8))
    if args.focus_adapter and scene.split("_")[1] == "Kettle":
        from focus_views import extract
        focused = extract(model.processor, args.root/"data"/scene, "Kettle", prefix)
        with (args.out/"focus_masks.npz").open("xb") as handle:
            np.savez_compressed(handle, distance=[t[0] for t in focused], score=[t[1] for t in focused],
                                query=[t[2] for t in focused], masks=np.array([t[3] for t in focused], np.uint8))
    if args.handles:
        from handle_views import QUERIES, save_masks, segment_handles
        category = scene.split("_")[1]
        if category in QUERIES and category != "Stapler":
            model.processor.set_confidence_threshold(.025)
            records = segment_handles(model.processor, args.root/"data"/scene, category, prefix)
            save_masks(args.out/"handle_masks.npz", records)


def focus_live(args, scene, prefix, digest):
    category = scene.split("_")[1]
    if category not in ("Lighter", "Kettle"):
        return None
    import torch
    from policy_sources import compatible, file_hash
    from part_adapter import Vision, predict
    from control_pull import choose_control
    wheel = read(args.wheel_policy)
    if (wheel["identity"]["split"] != digest or not compatible("wheel_pull.py", wheel["identity"]["code"])
            or wheel["chosen"] != "lift" or torch.load(args.focus_adapter, map_location="cpu")["pilot"]):
        raise ValueError("Expected the complete visual adapter and calibrated wheel policy")
    net = Vision(args.focus_checkpoint, args.focus_clip)
    net.restore(args.focus_adapter, digest)
    src = args.root/"data"/scene
    ds = [d for d in (6., 4., 2.5, 1.5) if d in prefix]
    maps = predict(net, src, ds)
    np.savez(args.out/"focus_maps.npz", distance=ds, maps=maps)
    return choose_control(src, args.sweep, category, prefix, args.out/"focus_masks.npz",
                          dict(zip(ds, maps)), wheel["chosen"])


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("root", "sweep", "policy", "assets", "sam_python", "checkpoint", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--segment_only", action="store_true")
    p.add_argument("--handles", action="store_true", help="Use cropped handle and joint-end proposals")
    p.add_argument("--field_policy", type=Path)
    p.add_argument("--field_weights", type=Path)
    p.add_argument("--wheel_policy", type=Path)
    p.add_argument("--specialist_policy", type=Path)
    p.add_argument("--rerank_run", type=Path, help="Optional post-stop Top-20 action ranker")
    p.add_argument("--focus_adapter", type=Path, help="Optional trained visual adapter for rollers and handles")
    p.add_argument("--focus_checkpoint", type=Path, help="Original ManipLLM adapter checkpoint")
    p.add_argument("--focus_clip", type=Path, help="Local CLIP ViT-L/14-336 weights")
    args = p.parse_args()
    focus = [args.focus_adapter, args.focus_checkpoint, args.focus_clip]
    if any(focus) and (not all(focus) or not args.rerank_run):
        p.error("Focus requires all three focus weights and the calibrated reranker")
    if bool(args.field_policy) != bool(args.field_weights):
        p.error("Provide both field policy and weights")
    if args.specialist_policy and not args.field_policy:
        p.error("Specialist calibration requires field policy and weights")
    if args.rerank_run and not all((args.field_policy, args.wheel_policy, args.specialist_policy)):
        p.error("Use the complete calibrated semantic policy with Top-20 reranking")
    args.root, args.assets, args.out = args.root.resolve(), args.assets.resolve(), args.out.resolve()
    args.resume = False
    source = read(args.sweep/"approach.json")
    scene = source["scene"]
    trace = read(args.sweep/"trace.json")
    prefix = [t["distance"] for t in trace]
    if (not prefix or prefix != source["steps"][:len(prefix)] or scene != args.sweep.name
            or source["data"] != str((args.root/"data").resolve())
            or any(t["score"] >= source["tau"] for t in trace[:-1])
            or (len(prefix) < len(source["steps"]) and trace[-1]["score"] < source["tau"])):
        raise ValueError("Invalid approach or stopping time")
    if args.segment_only:
        segment_prefix(args, scene, prefix)
        return
    from execute_pull import choose, execute
    from semantic_pull import candidates, unproject
    from prediction_formats import manipllm_contact
    selection = read(args.policy)
    if args.rerank_run:
        from action_ranker import sha
        expected = read(args.rerank_run/"validation/policy.json")["identity"]["previous"]
        if (expected != [sha(p) for p in (args.field_policy, args.specialist_policy, args.wheel_policy)]
                or selection["chosen"] != dict(action="normal", minimum=.1, maximum=1., gap=0.)):
            raise ValueError("Base policy differs from ranker calibration")
    if selection["split_sha256"] != source["split_sha256"]:
        raise ValueError("Wrong calibration split")
    args.out.mkdir(parents=True)
    subprocess.run([str(args.sam_python), str(Path(__file__).resolve()), *sys.argv[1:],
                    "--segment_only"], check=True)
    d = trace[-1]["best"]
    if d not in prefix:
        raise ValueError("Unobserved contact")
    confidence = trace[-1]["score"]
    pred, ref = None, None
    if confidence:
        pred = read(args.sweep/("pred_dist%.3f.json" % d))
        src = args.root/"data"/scene
        depth = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        md = read(src/("camera_metadata_dist%.3fm.json" % d))
        ref = unproject(depth, md, *manipllm_contact(pred)) - [d, 0, 0]
    part = candidates(args.root, scene, args.out/"part_masks.npz", prefix, ref, args.sweep)
    row = dict(scene=scene, part=part, confidence=confidence)
    mode = choose(row, selection["chosen"])
    if args.wheel_policy and mode == "normal":
        from policy_sources import compatible, file_hash
        from wheel_pull import MODES, is_wheel, wheel_pose
        wheel = read(args.wheel_policy)
        expected = dict(code=wheel["identity"]["code"],
                        split=source["split_sha256"])
        if (wheel["identity"] != expected or not compatible("wheel_pull.py", expected["code"])
                or wheel["chosen"] not in MODES):
            raise ValueError("Unexpected wheel policy")
        if is_wheel(row) and wheel["chosen"] != "normal":
            mode = wheel["chosen"]
            part[mode] = wheel_pose(args.root/"data"/scene, part, mode)
    grids = {}
    if args.field_policy and mode == "normal":
        candidate = refine_live(args, row, prefix, source["split_sha256"], grids)
        if candidate:
            row.update(semantic_part=part, part=candidate["part"], branch=candidate["branch"])
            mode = "refined"
    if args.rerank_run:
        from live_rerank import choose_action
        row["quality"] = part["quality"] if part else 0.
        proposal = choose_action(args.rerank_run, args.sweep, args.root/"data"/scene,
                                 args.out/"part_masks.npz", source, trace, row, mode, grids)
        if proposal:
            row.update(prior_mode=mode, prior_part=row["part"], part=proposal)
            mode = "reranked"
    handle = None
    if args.handles:
        from handle_pull import choose_handle
        handle = choose_handle(args.root/"data"/scene, args.sweep, scene.split("_")[1],
                               prefix, args.out/"handle_masks.npz", part)
    if handle:
        row.update(pre_handle_mode=mode, pre_handle_part=row["part"], part=handle)
        mode = "focus"
    elif args.focus_adapter:
        proposal = focus_live(args, scene, prefix, source["split_sha256"])
        if args.handles and scene.split("_")[1] == "Lighter":
            from handle_pull import steer_roller
            proposal = steer_roller(args.root/"data"/scene, args.sweep, prefix, proposal) or proposal
        if proposal:
            row.update(pre_focus_mode=mode, pre_focus_part=row["part"], part=proposal)
            mode = "focus"
    if args.handles:
        from contact_clearance import supported_contact
        correction = supported_contact(args.root/"data"/scene, args.sweep, scene.split("_")[1],
                                       prefix, args.out/"handle_masks.npz", part,
                                       row["part"] if mode == "focus" else None)
        if correction:
            row.update(pre_clearance_mode=mode, pre_clearance_part=row["part"], part=correction)
            mode = "focus"
    (args.out/"selection.json").write_text(json.dumps(dict(row, mode=mode, original=d), indent=2))
    if mode == "base":
        row["part"] = dict(distance=d, base=pred)
    if mode == "base" and pred is None:
        result = dict(distance=None, success=False, contact=False, motion=None)
    else:
        result = execute(args, row, mode)
    result.update(scene=scene, mode=mode, views=len(prefix))
    (args.out/"result.json").write_text(json.dumps(result))
    print("Fresh", result)


if __name__ == "__main__":
    main()
