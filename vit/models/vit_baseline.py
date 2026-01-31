import timm
import torch.nn as nn


def build_vit(
    num_classes: int = 4,
    pretrained: bool = True,
    model_name: str = "vit_base_patch16_224",
    drop_rate: float = 0.1,
    drop_path_rate: float = 0.1,
    freeze_backbone: bool = False,
):
    """
    ViT builder for emotion classification.

    Defaults are set for a strong baseline on 224x224 face crops:
      - model_name: vit_base_patch16_224
      - dropout: 0.1
      - drop_path (stochastic depth): 0.1

    If you want a lighter model (faster / less VRAM):
      model_name="vit_tiny_patch16_224" or "vit_small_patch16_224"
    """

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )

    # Some timm models expose head differently; this keeps it safe.
    if not hasattr(model, "head"):
        if hasattr(model, "classifier"):
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
        else:
            # fallback: try num_features
            in_features = getattr(model, "num_features", None)
            if in_features is None:
                raise RuntimeError("Model head not found and num_features missing.")
            model.head = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        # Freeze everything except classification head
        for name, p in model.named_parameters():
            p.requires_grad = False

        # Unfreeze head/classifier
        if hasattr(model, "head") and isinstance(model.head, nn.Module):
            for p in model.head.parameters():
                p.requires_grad = True
        if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
            for p in model.classifier.parameters():
                p.requires_grad = True

    return model
