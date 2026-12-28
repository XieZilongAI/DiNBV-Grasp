"""Verify that policy metadata matches the inference modules."""
import hashlib
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# A policy identifies its calibration module. Bind each calibration digest
# to the corresponding inference implementation.
SOURCES = {
    "action_ranker.py": (
        "897310f722940550597711688c2fb95239a42875bb3e243546781f9de630f5f5",
        "fee1228a309e37cf843902d8e113a6877ff5f8ea0cc6b3b571fdf918ded39ad3",
    ),
    "paired_rerank.py": (
        "8a65044c590344899461ed20790a44273ac4d9daa73dfa78c052ca1a10742934",
        "7eeddb976789167dfcad299c6b4e64f577dd0661cb7ff7b1fcdf6a947ad93787",
    ),
    "rerank_actions.py": (
        "853ef9db1b05e37d3e26fe39e097ed60d65aa06e8bcecc3d8c670a810071e3bd",
        "0598148d257d426b38dd28caa26b83dd4d8711d69a563c50f3c694f5ddb19fa3",
    ),
    "pull_refine.py": (
        "e98b9d4c671e8ebfbdada9bf7dd8b676ed75754ca07946b8a4aa4f96ca43e261",
        "28c0b18c0959ad26ae12e725af5fd8fb13492719c404786ae54ae7955b7c4932",
    ),
    "pull_field.py": (
        "ab7f57545572849ab0a80869d323017d359bc7be507975f3ea1bff840662e6d5",
        "fb5a3c3f56e93e5ea471301598a5fab4b81b85010929e9ecc7a1243edde765b3",
    ),
    "field_policy.py": (
        "dd4318e1681f4143b7b2d5e9ccf02b9fb8125f57965b605ef8408b14e90bd65c",
        "d838e3dfd3c0c8939adf28cf7e7d681c2effc05e9380848512d568f4bbef2282",
    ),
    "specialist_policy.py": (
        "1fe35c747bf90a510db3091e38c8ec85aede3074141ce3315875e12c79bc9f37",
        "d75bb36e158bfda49ad22f900f0c2a2240c11ab1785a0b8bd49895309d23a258",
    ),
    "wheel_pull.py": (
        "321ac2f8c328d3a87bd3e06d0b506e998a9ebdc19eb6c707c621b5db2f553227",
        "ded22ca1ead0face18aaa1469ac239d27812f50e2cba08f844ab2c4ad68bc28e",
    ),
}


def compatible(filename, expected):
    calibration, runtime = SOURCES[filename]
    actual = file_hash(Path(__file__).with_name(filename))
    return actual == expected or (actual == runtime and expected == calibration)
