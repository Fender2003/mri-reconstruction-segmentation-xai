import numpy as np
import torch

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import (
    SemanticSegmentationTarget,
)


def generate_segmentation_gradcam(
    model,
    input_image,
    predicted_mask,
    target_class=3,
    target_layer=None,
):
    """
    Generate Grad-CAM for a semantic segmentation class.

    Parameters
    ----------
    model : torch.nn.Module
        Trained segmentation model.

    input_image : torch.Tensor
        Input image with shape (1, 3, H, W).

    predicted_mask : torch.Tensor or np.ndarray
        Predicted segmentation mask with shape (H, W).

    target_class : int
        Segmentation class to explain.

    target_layer : torch.nn.Module
        Layer used for Grad-CAM.

    Returns
    -------
    grayscale_cam : np.ndarray
        Grad-CAM activation map with shape (H, W).
    """

    if target_layer is None:
        target_layer = model.encoder.layer4

    if torch.is_tensor(predicted_mask):
        predicted_mask = (
            predicted_mask
            .detach()
            .cpu()
            .numpy()
        )

    class_mask = (
        predicted_mask == target_class
    ).astype(np.float32)

    # No predicted target region
    if class_mask.sum() == 0:
        return None

    target = SemanticSegmentationTarget(
        category=target_class,
        mask=class_mask,
    )

    cam = GradCAM(
        model=model,
        target_layers=[target_layer],
    )

    grayscale_cam = cam(
        input_tensor=input_image,
        targets=[target],
    )[0]

    # Make sure the result is a valid NumPy array
    if grayscale_cam is None:
        return None

    grayscale_cam = np.asarray(
        grayscale_cam,
        dtype=np.float32,
    )

    # Reject invalid CAMs
    if grayscale_cam.size == 0:
        return None

    if not np.isfinite(
        grayscale_cam
    ).all():
        return None

    return grayscale_cam


def threshold_cam(
    grayscale_cam,
    percentile=80,
):
    """
    Threshold a Grad-CAM map at the specified percentile.

    Returns a binary mask of the most activated regions.
    """

    if grayscale_cam is None:
        return None

    grayscale_cam = np.asarray(
        grayscale_cam,
        dtype=np.float32,
    )

    threshold = np.percentile(
        grayscale_cam,
        percentile,
    )

    return (
        grayscale_cam >= threshold
    )