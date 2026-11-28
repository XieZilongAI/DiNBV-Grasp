import base64
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import requests
from PIL import Image


TEACHER_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
TEACHER_PROMPT = """You are evaluating a candidate camera view for robotic grasping. The target instruction is: {target_instruction}. Given the image, score the view from 0 to 1. Consider: (1) whether the target object is visible, (2) whether the target is semantically identifiable and not confused with nearby objects, and (3) whether the visible geometry appears useful for grasp planning. Return only a single numeric score between 0 and 1."""


class QwenVLMScorer:
    def __init__(self, base_url, model=TEACHER_MODEL, api_key=None, timeout=120):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/chat/completions"):
            self.base_url += "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def score(self, image, target_instruction):
        prompt = TEACHER_PROMPT.format(target_instruction=target_instruction)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64," + _image_base64(image)
                    }},
                ],
            }],
            "temperature": 0,
            "max_tokens": 16,
        }
        response = requests.post(
            self.base_url, headers=headers, json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        content = content.strip()
        if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", content):
            raise ValueError("Teacher must return only one numeric score; got %r" % content)
        score = float(content)
        if not 0.0 <= score <= 1.0:
            raise ValueError("Teacher score is outside [0, 1]: %s" % score)
        return score


def _image_base64(image):
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            array = array.astype(np.float32)
            if array.size and np.nanmax(array) <= 1.0:
                array *= 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Generate Qwen3-VL teacher scores for rendered candidate views")
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--base_url", required=True, help="OpenAI-compatible /v1 endpoint")
    parser.add_argument("--model", default=TEACHER_MODEL)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()

    scorer = QwenVLMScorer(
        args.base_url, args.model, os.environ.get("OPENAI_API_KEY"), args.timeout
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if output.exists():
        with output.open("r") as handle:
            for line in handle:
                completed.add(json.loads(line)["image"])
    images = sorted(
        path for path in Path(args.image_dir).rglob("*")
        if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    with output.open("a") as handle:
        for image in images:
            key = str(image.resolve())
            if key in completed:
                continue
            score = scorer.score(image, args.instruction)
            record = {
                "image": key, "instruction": args.instruction, "score": score,
                "teacher": args.model, "prompt": TEACHER_PROMPT,
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print("%s %.6f" % (image, score), flush=True)


if __name__ == "__main__":
    main()
