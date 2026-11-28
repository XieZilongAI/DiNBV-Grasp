import json
import os
import random
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .student import SemanticViewStudent


class TeacherScoreDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = np.asarray(Image.open(record["image"]).convert("RGB"))
        return image, record["instruction"], float(record["score"])


def load_records(path):
    records = []
    with open(path, "r") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            if not 0.0 <= float(record["score"]) <= 1.0:
                raise ValueError("Invalid teacher score on line %d" % line_number)
            if not os.path.exists(record["image"]):
                raise FileNotFoundError(record["image"])
            records.append(record)
    if len(records) < 2:
        raise ValueError("At least two teacher-labelled views are required")
    return records


def main():
    parser = ArgumentParser(description="Distill Qwen3-VL candidate-view scores into the DINOv3/CLIP student")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="vit_base_patch16_dinov3.lvd1689m")
    parser.add_argument("--clip_pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--validation_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = load_records(args.labels)
    random.shuffle(records)
    validation_count = max(1, int(len(records) * args.validation_ratio))
    validation_records = records[:validation_count]
    training_records = records[validation_count:]
    if not training_records:
        raise ValueError("The training split is empty")
    student = SemanticViewStudent(
        device=args.device, model_name=args.model_name,
        clip_pretrained=args.clip_pretrained,
    )
    student.head.train()
    optimizer = torch.optim.Adam(student.head.parameters(), lr=args.lr)
    loss_function = torch.nn.MSELoss()
    training_loader = DataLoader(
        TeacherScoreDataset(training_records), batch_size=args.batch_size,
        shuffle=True, num_workers=0,
    )
    validation_loader = DataLoader(
        TeacherScoreDataset(validation_records), batch_size=args.batch_size,
        shuffle=False, num_workers=0,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as handle:
        json.dump(vars(args), handle, indent=2)
    best_validation = float("inf")

    def run_epoch(loader, training):
        total_loss = 0.0
        count = 0
        student.head.train(training)
        for images, instructions, teacher_scores in loader:
            features = []
            for image, instruction in zip(images, instructions):
                features.append(student.features(image.numpy(), instruction))
            features = torch.as_tensor(
                np.stack(features), dtype=torch.float32, device=student.device
            )
            teacher_scores = teacher_scores.float().to(student.device)
            with torch.set_grad_enabled(training):
                predictions = student.head(features)
                loss = loss_function(predictions, teacher_scores)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss.item()) * len(teacher_scores)
            count += len(teacher_scores)
        return total_loss / count

    for epoch in range(args.epochs):
        training_loss = run_epoch(training_loader, True)
        with torch.no_grad():
            validation_loss = run_epoch(validation_loader, False)
        print("epoch=%d train_mse=%.8f validation_mse=%.8f" % (
            epoch + 1, training_loss, validation_loss
        ), flush=True)
        if validation_loss < best_validation:
            best_validation = validation_loss
            student.save(os.path.join(args.output_dir, "semantic_student_best.pth"))
    student.save(os.path.join(args.output_dir, "semantic_student_final.pth"))


if __name__ == "__main__":
    main()
