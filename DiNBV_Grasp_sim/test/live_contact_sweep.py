"""Generate ManipLLM proposals from RGB, rank them online, execute once in SAPIEN."""
import json
import os
import random
import subprocess
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

import llama
from contact_ranker import contextual, feasible, head_scores, proposal_features, rank, read
from contact_patches import patch_features
from contact_budget import policy, select
from view_support import adjust, support
from prediction_formats import manipllm_contact
from hybrid_distance_selector.category_encoding import category_to_clip_embedding
from hybrid_distance_selector.distance_discriminator import load_distance_discriminator
from hybrid_distance_selector.feature_extractor import DINOv3BaseFeatureExtractor, prepare_depth
from hybrid_distance_selector.evaluation import manipulation_success


def select_prefix(rows, patches, coef, config):
    x = np.asarray(rows)[None]
    z = np.stack(patches)[None] @ coef
    if config.get("radius"):
        z = adjust(z, support(x, config["radius"]), config["gain"], config["smoothing"])
    return select(z, x[:, :, 0] > 0, config["tau"])


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("run", "data", "adapter", "llama_dir", "assets", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--greedy", action="store_true", help="Disable token sampling in ManipLLM")
    p.add_argument("--export_for_semantic_pull", action="store_true",
                   help="Average full-grid heads and save proposals without executing")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--mode", choices=["full", "limited", "sparse"], default="full")
    args = p.parse_args()
    cfg = read(args.run/"selection.json")
    deterministic = cfg.get("method") == "all_pairs"
    if (not deterministic and args.seed not in cfg["seeds"]) or args.stride < 1:
        p.error("Use a trained seed and positive stride")
    compact = "visual" not in cfg
    if args.export_for_semantic_pull and (not compact or deterministic or args.mode != "full"):
        p.error("Semantic pull needs the full compact approach")
    if compact:
        if args.stride != 1:
            p.error("Compact policies define their own sampling grid")
        if args.mode not in cfg["chosen"]:
            p.error("This checkpoint does not contain the requested mode")
        selected = cfg["chosen"][args.mode]
        idx = selected["indices"] if deterministic else policy(cfg["grid"], selected["budget"])
        steps = [cfg["grid"][k] for k in idx]
        filename = "weights.npz" if deterministic else "local_%d.npz" % args.seed
        with np.load(args.run/filename) as weights:
            coef = weights[selected["head"]]
        if args.export_for_semantic_pull:
            if len(steps) != len(cfg["grid"]) or selected.get("radius"):
                p.error("Use independent full-grid scores for semantic pull")
            heads = []
            for seed in cfg["seeds"]:
                with np.load(args.run/("local_%d.npz" % seed)) as weights:
                    heads.append(weights[selected["head"]])
            coef = np.mean(heads, axis=0)
    else:
        if args.mode != "full":
            p.error("Use a compact checkpoint for limited mode")
        selected = cfg["chosen"]
        steps = cfg["grid"][::args.stride]
        if steps[-1] != cfg["grid"][-1]:
            steps.append(cfg["grid"][-1])
        heads = joblib.load(args.run/("heads_%d.joblib" % args.seed))
    data = args.data / args.scene
    out = args.out / args.scene
    out.mkdir(parents=True)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    model, prep = llama.load(str(args.adapter), str(args.llama_dir), "cuda")
    model.eval()
    prompt = llama.format_prompt("Specify the contact point and gripper direction of manipulating the object.")
    enc = DINOv3BaseFeatureExtractor(device="cuda", depth_mode="sapien")
    if not compact:
        cat = category_to_clip_embedding(args.scene.split("_")[1], device="cuda")
        path = Path(cfg["visual"])/("models/vit_base_seed%d/discriminator_best.pth" % args.seed)
        visual, ck = load_distance_discriminator(str(path), torch.device("cuda"))
        if ck["training_config"]["feature_distance_range"] != [steps[-1], steps[0]]:
            raise ValueError("Checkpoint has incompatible distance normalization")
    rows, patches, scores, trace = [], [], [], []
    started = time.monotonic()
    with torch.no_grad():
        for i, d in enumerate(steps):
            md = read(data / ("camera_metadata_dist%.3fm.json" % d))
            if abs(md["dist"]-d) > 1e-5:
                raise ValueError("Wrong camera distance")
            image = Image.open(data / ("camera_rgb_dist%.3fm.png" % d)).convert("RGB")
            raw = np.load(data / ("camera_depth_dist%.3fm.npy" % d))
            img = prep(image).unsqueeze(0).cuda()
            pred = model.generate(img, [prompt], temperature=0. if args.greedy else .1)[0]
            (out / ("pred_dist%.3f.json" % d)).write_text(json.dumps(pred))
            rgb = enc.transform(image).unsqueeze(0).cuda()
            rc = torch.zeros((1, 2), device="cuda")
            try:
                rc[0] = (torch.tensor(manipllm_contact(pred), device="cuda") + .5)/336
            except ValueError:
                pass
            token, cls = patch_features(enc.backbone, rgb, rc)
            patches.append(token[0].cpu().numpy())
            if compact:
                if args.export_for_semantic_pull or selected.get("radius"):
                    # Only validity, point and axis are needed from this feature row.
                    rows.append(proposal_features(raw, md, pred, np.zeros(1035, dtype=np.float32)))
                else:
                    rows.append([feasible(raw, pred)])
                best, _, value = select_prefix(rows, patches, coef, selected)
            else:
                metric = prepare_depth(raw, "sapien", md["near"], md["far"])
                f = np.concatenate([enc.projection(cls)[0].cpu().numpy(),
                                    enc.extract_depth_statistics(metric),
                                    [(d-steps[-1])/(steps[0]-steps[-1])], cat]).astype(np.float32)
                scores.append(visual(torch.from_numpy(f).cuda()[None]).item())
                rows.append(proposal_features(raw, md, pred, f))
                x = contextual(np.stack(rows))[None]
                head = head_scores(x, heads, np.asarray([scores]))
                if cfg.get("patch"):
                    from patch_ranker import add_patch_scores
                    add_patch_scores(head, x, np.array([patches]), heads)
                best, _, value = rank(x, head, selected)
            trace.append(dict(distance=d, best=steps[best[0]], score=float(value[0])))
            if i % 10 == 0:
                print(i, trace[-1], time.monotonic()-started, torch.cuda.max_memory_allocated())
            if value[0] >= selected["tau"]:
                break
    (out/"trace.json").write_text(json.dumps(trace, indent=2))
    d = trace[-1]["best"]
    print("Selected", d, len(trace), time.monotonic()-started)
    if args.export_for_semantic_pull:
        # Export only observed proposals. The ranker uses columns 0:40,
        # so the global visual/depth statistics are not needed here.
        np.savez(out/"prefix.npz", features=np.stack(rows), patches=np.stack(patches),
                 distances=steps[:len(trace)], coef=coef)
        (out/"approach.json").write_text(json.dumps(dict(
            scene=args.scene, split_sha256=cfg["split_sha256"], steps=steps, tau=selected["tau"],
            seeds=cfg["seeds"], greedy=args.greedy, data=str(args.data.resolve()))))
        return
    if not any(row[0] > 0 for row in rows):
        (out/"no_proposal.json").write_text(json.dumps(dict(success=False, views=len(trace))))
        print("No feasible contact")
        return
    subprocess.run(["xvfb-run", "-a", sys.executable, "test_one_distance_clean.py",
                    "--data_dir", str(args.data.resolve()), "--record_name", args.scene,
                    "--out_dir", str(args.out.resolve()), "--camera_distance", "%.3f" % d,
                    "--prediction_file", "pred_dist%.3f.json" % d, "--no_gui", "--use_mask", "False",
                    "--asset_dir", str(args.assets.resolve()), "--displacement_threshold", "0.1",
                    "--distance_decimals", "3"], cwd=Path(__file__).resolve().parent,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)
    r = read(out / ("dist_%.3f_result.json" % d))
    if r["mani_succ"] != manipulation_success(r):
        raise ValueError("Replay outcome inconsistent with displacement")
    print("Fresh replay", args.scene, d, r["contact_valid"], r.get("target_displacement"), r["mani_succ"])


if __name__ == "__main__":
    main()
