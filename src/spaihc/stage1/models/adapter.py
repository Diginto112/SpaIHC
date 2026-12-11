import torch.nn as nn


class VisionAdapter(nn.Module):
    """Small projection adapter attached to a frozen vision encoder."""

    def __init__(self, vision_encoder: nn.Module, dims: int = 512, bottleneck: int | None = None):
        super().__init__()
        self.encoder = vision_encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        self.encoder.eval()

        if bottleneck is None:
            self.adapter = nn.Sequential(
                nn.Linear(dims, dims),
                nn.ReLU(),
                nn.LayerNorm(dims),
                nn.Linear(dims, dims),
                nn.LayerNorm(dims),
            )
        else:
            self.adapter = nn.Sequential(
                nn.Linear(dims, bottleneck),
                nn.ReLU(),
                nn.Linear(bottleneck, dims),
            )

    def forward(self, image):
        return self.adapter(self.encoder(image))
