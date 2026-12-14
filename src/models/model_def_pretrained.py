import torch
from torch import nn
import sys
sys.path.append("../../pretrained-imu-encoders")  # Adjust this path based on your notebook location
from lib.imu_models import MW2StackRNNPoolingMultihead


import torch
from lib.imu_models import MW2StackRNNPoolingMultihead

def load_pretrained_imu_encoder(path_checkpoint, backbone_name="resnet18", use_multihead=True):
    """
    Load the pretrained PRIMUS IMU encoder.
    
    Args:
        path_checkpoint (str): Path to the .ckpt file
        backbone_name (str): Backbone architecture name (not used yet)
        use_multihead (bool): If True, use multi-head outputs ("ssl", "mmcl", "emb")
    
    Returns:
        model (nn.Module): Loaded IMU encoder
    """
    model = MW2StackRNNPoolingMultihead()
    
    # Load checkpoint
    ckpt = torch.load(path_checkpoint, map_location='cpu')
    
    if 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    
    # Remove "encoder." prefix if it exists
    new_ckpt = {}
    for k, v in ckpt.items():
        if k.startswith("encoder."):
            new_ckpt[k.replace("encoder.", "")] = v
        else:
            new_ckpt[k] = v
    
    model.load_state_dict(new_ckpt, strict=False)
    return model


class IMUEncoderWrapper(nn.Module):
    """
    A wrapper for the pretrained IMU encoder from PRIMUS to extract the 'mmcl' embedding
    and forward it through a downstream classifier.
    """
    def __init__(self, path_checkpoint, output_size, backbone_name="resnet18", size_embeddings=128):
        super().__init__()

        # Load pretrained encoder
        self.encoder = load_pretrained_imu_encoder(
            path_checkpoint=path_checkpoint,
            backbone_name=backbone_name,
            use_multihead=True  # Required for PRIMUS checkpoint
        )

        # Freeze encoder if you don't want to fine-tune it
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Downstream classifier
        self.classifier = nn.Sequential(
            nn.Linear(size_embeddings, size_embeddings // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(size_embeddings // 2, output_size)
        )

    def forward(self, x):
        # x shape: [B, C, T]
        features = self.encoder(x)
        embedding = features["mmcl"]  # or "ssl" / "emb" depending on use case
        return self.classifier(embedding)


class EnsembleAverage(nn.Module):
    """
    Ensemble that averages the output of multiple models.
    """
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        preds = [model(x) for model in self.models]
        stacked = torch.stack(preds, dim=0)  # [num_models, B, output_size]
        return torch.mean(stacked, dim=0)


# Example usage
if __name__ == "__main__":
    # Configuration
    path_ckpt = "../pretrained-imu-encoders/path/to/primus_checkpoint.ckpt"
    output_size = 8  # e.g., number of classes

    # Instantiate encoder model
    imu_model = IMUEncoderWrapper(
        path_checkpoint=path_ckpt,
        output_size=output_size
    )

    # Example dummy input: [batch_size, channels, time]
    x = torch.randn(4, 6, 128)
    output = imu_model(x)
    print("Prediction shape:", output.shape)