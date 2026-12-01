"""CNN architectures (PyTorch) and checkpoint loading. torch is imported only when needed."""
from __future__ import annotations
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.environ.get("CNN_MODEL_DIR", os.path.join(ROOT, "models"))
PREPROC_VERSION = 1
ARCH = {"image": "efficientnet_b0", "audio": "resnet18", "signature": "siamese_resnet18"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build(kind: str, pretrained: bool = False):
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models as tvm
    if kind == "image":
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 1)
        return net
    net = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None)
    if kind == "audio":
        net.fc = nn.Linear(net.fc.in_features, 1)
        return net
    net.fc = nn.Linear(net.fc.in_features, 128)

    class Siamese(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            return F.normalize(self.backbone(x), dim=1)

    return Siamese(net)


def image_tensor(images, size: int = 224):
    """list of PIL images -> normalised (N,3,224,224)."""
    import torch
    arr = np.stack([np.asarray(im.resize((size, size)), np.float32) / 255 for im in images])
    arr = (arr - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(arr.transpose(0, 3, 1, 2).copy())


def audio_tensor(mels):
    """list of (64,T) log-mels -> (N,3,64,T)."""
    import torch
    return torch.from_numpy(np.stack(mels))[:, None].repeat(1, 3, 1, 1)


class TrainedModel:
    def __init__(self, kind: str, path: str):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("preproc_version") != PREPROC_VERSION or ck.get("kind") != kind:
            raise ValueError(f"{path} is not a compatible {kind} model; train it again.")
        self.kind, self.path, self.meta = kind, path, ck["meta"]
        self.net = build(kind)
        self.net.load_state_dict(ck["state"])
        self.net.eval()

    def _run(self, x):
        import torch
        with torch.no_grad():
            return np.concatenate([self.net(x[i:i + 16]).numpy() for i in range(0, len(x), 16)])

    def logits(self, items) -> np.ndarray:
        """image: PIL crops. audio: log-mel arrays."""
        x = image_tensor(items) if self.kind == "image" else audio_tensor(items)
        return self._run(x)[:, 0]

    def embed(self, images) -> np.ndarray:
        return self._run(image_tensor(images))


def load(kind: str):
    """-> (model or None, reason). A missing model is never replaced by a guess."""
    path = os.path.join(MODEL_DIR, f"{kind}_cnn.pt")
    if not os.path.isfile(path):
        return None, f"The {kind} CNN is not trained yet (missing models/{kind}_cnn.pt). Run: python -m train.train_{'signature' if kind == 'signature' else 'cnn ' + kind}"
    try:
        return TrainedModel(kind, path), ""
    except Exception as exc:
        return None, f"Could not load models/{kind}_cnn.pt: {type(exc).__name__}: {exc}"
