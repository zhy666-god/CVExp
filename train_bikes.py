"""Fine-tune the demo's COCO detector on train2017 scenes containing bicycles."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor

MODELS = Path(__file__).resolve().parent / "models"
INITIAL = MODELS / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"


class BikeScenes(Dataset):
    def __init__(self, root):
        self.images = root / "train2017"
        annotation = root / "annotations" / "instances_train2017.json"
        with annotation.open(encoding="utf-8") as stream:
            data = json.load(stream)
        self.targets = defaultdict(list)
        bike_images = set()
        for obj in data["annotations"]:
            x, y, w, h = obj["bbox"]
            if obj.get("iscrowd", 0) or min(w, h) <= 0:
                continue
            label = obj["category_id"]
            self.targets[obj["image_id"]].append(([x, y, x+w, y+h], label))
            if label == 2:
                bike_images.add(obj["image_id"])
        self.items = [im for im in data["images"] if im["id"] in bike_images]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        with Image.open(self.images / item["file_name"]) as source:
            image = to_tensor(source.convert("RGB"))
        boxes, labels = zip(*self.targets[item["id"]])
        return image, {"boxes": torch.tensor(boxes, dtype=torch.float32),
                       "labels": torch.tensor(labels, dtype=torch.int64)}


def collate(samples):
    return tuple(zip(*samples))


def train(root, epochs, batch_size, output):
    if epochs < 1 or batch_size < 2:
        raise ValueError("需要至少 1 轮训练，每批至少 2 张图片。")
    if output.resolve() == INITIAL.resolve():
        raise ValueError("请选择单独的输出文件，保留官方演示权重。")
    scenes = BikeScenes(root)
    if len(scenes) < batch_size:
        raise ValueError("含自行车的已标注训练图不足一个批次。")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    loader = DataLoader(scenes, batch_size=batch_size, shuffle=True,
                        drop_last=True, collate_fn=collate)
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(INITIAL, map_location="cpu", weights_only=True))
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0005, momentum=0.9,
                                weight_decay=0.00004)
    for epoch in range(epochs):
        total = 0.0
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad()
            losses = model(images, targets)
            loss = losses["classification"] + losses["bbox_regression"]
            if not torch.isfinite(loss):
                raise RuntimeError("检测损失超出有限数值范围。")
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{epochs} | mean loss {total/len(loader):.4f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-root", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=MODELS / "bikes-finetuned.pth")
    args = parser.parse_args()
    train(args.coco_root, args.epochs, args.batch_size, args.output)
