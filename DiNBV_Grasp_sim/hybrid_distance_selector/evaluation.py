import json
from typing import Dict


SPLIT_NAMES = ("train", "validation", "test_seen", "test_unseen")


def sample_metadata(sample_name: str) -> Dict[str, str]:
    parts = sample_name.split("_")
    if len(parts) != 5:
        raise ValueError("Invalid sample name: %s" % sample_name)
    return {
        "instance": parts[0],
        "category": parts[1],
        "scene": parts[2],
        "action": parts[3],
        "trajectory": parts[4],
    }


def manipulation_success(result: Dict, displacement_threshold: float = 0.1) -> bool:
    if result.get("contact_valid") is False:
        return False
    start = result.get("start_target_part_qpos")
    end = result.get("final_target_part_qpos")
    if start is None or end is None:
        raise ValueError("Joint displacement requires start_target_part_qpos and final_target_part_qpos")
    if not result.get("succ", True):
        return False
    return bool(abs(float(end) - float(start)) > displacement_threshold)


def load_split_manifest(path: str) -> Dict:
    with open(path, "r") as handle:
        manifest = json.load(handle)
    splits = manifest["splits"]
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("Split file must contain %s" % (SPLIT_NAMES,))
    owners = {}
    instance_owners = {}
    for split_name, sample_names in splits.items():
        for sample_name in sample_names:
            if sample_name in owners:
                raise ValueError("Sample appears in two splits: %s" % sample_name)
            owners[sample_name] = split_name
            metadata = sample_metadata(sample_name)
            instance_key = "%s:%s" % (metadata["category"], metadata["instance"])
            assigned = manifest["instance_assignments"].get(instance_key)
            if (instance_owners.setdefault(instance_key, split_name) != split_name
                    or assigned != split_name):
                raise ValueError("Object instance crosses splits: %s" % instance_key)
    if manifest.get("version") == 2 and "subset_metadata" not in manifest:
        actual = {key: {sample_metadata(s)["category"] for s in names}
                  for key, names in splits.items()}
        groups = manifest["categories"]
        if (actual["train"] != set(groups["train"])
                or not actual["test_seen"] <= actual["train"]
                or actual["test_unseen"] != set(groups["test"])
                or actual["test_unseen"] & (actual["train"] | actual["validation"])
                or actual["validation"] - actual["train"] != set(groups["validation"])):
            raise ValueError("Split violates seen/unseen category isolation")
    return manifest
