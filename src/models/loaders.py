from pathlib import Path

import torch

from src.models.reconstruction import ResidualReconNet
from src.models.segmentation import SegmentationModel


def load_reconstruction_model(
    checkpoint_path,
    device=None,
):
    """
    Create and load the trained reconstruction model.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = ResidualReconNet().to(device)

    checkpoint_path = Path(checkpoint_path)

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


def load_segmentation_model(
    checkpoint_path,
    device=None,
):
    """
    Create and load the trained segmentation model.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = SegmentationModel().to(device)

    checkpoint_path = Path(checkpoint_path)

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


def load_models(
    reconstruction_checkpoint,
    segmentation_checkpoint,
    device=None,
):
    """
    Load both trained models.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    recon_model = load_reconstruction_model(
        reconstruction_checkpoint,
        device,
    )

    seg_model = load_segmentation_model(
        segmentation_checkpoint,
        device,
    )

    return recon_model, seg_model