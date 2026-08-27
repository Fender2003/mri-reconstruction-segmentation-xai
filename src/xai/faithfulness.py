import numpy as np
import torch


def evaluate_faithfulness(
    model,
    input_image,
    gt_mask,
    grayscale_cam,
    target_class=3,
    percentile=80,
):
    """
    Evaluate Grad-CAM faithfulness using a deletion test.

    Important Grad-CAM regions are removed from the input and
    the resulting change in model confidence and segmentation
    Dice is measured.

    Parameters
    ----------
    model : torch.nn.Module
        Trained segmentation model.

    input_image : torch.Tensor
        Input image with shape (1, 3, H, W).

    gt_mask : torch.Tensor
        Ground-truth segmentation mask with shape (H, W).

    grayscale_cam : np.ndarray
        Grad-CAM activation map with shape (H, W).

    target_class : int
        Segmentation class being explained.

    percentile : float
        Percentile used to define important Grad-CAM regions.

    Returns
    -------
    dict
        Faithfulness metrics.
    """

    model.eval()

    # --------------------------------------------------
    # 1. Create deletion mask
    # --------------------------------------------------

    threshold = np.percentile(
        grayscale_cam,
        percentile,
    )

    deletion_mask = (
        grayscale_cam >= threshold
    )

    deletion_mask_torch = torch.from_numpy(
        deletion_mask
    ).to(input_image.device)

    # --------------------------------------------------
    # 2. Original prediction
    # --------------------------------------------------

    with torch.no_grad():

        original_logits = model(
            input_image
        )

        original_prob = torch.softmax(
            original_logits,
            dim=1,
        )

    # --------------------------------------------------
    # 3. Delete important regions
    # --------------------------------------------------

    perturbed_input = input_image.clone()

    perturbed_input[
        0,
        :,
        deletion_mask_torch
    ] = 0.0

    with torch.no_grad():

        perturbed_logits = model(
            perturbed_input
        )

        perturbed_prob = torch.softmax(
            perturbed_logits,
            dim=1,
        )

    # --------------------------------------------------
    # 4. Ground-truth target region
    # --------------------------------------------------

    gt_class = (
        gt_mask == target_class
    )

    # --------------------------------------------------
    # 5. Confidence
    # --------------------------------------------------

    original_confidence = (
        original_prob[
            0,
            target_class
        ][gt_class]
        .mean()
        .item()
    )

    perturbed_confidence = (
        perturbed_prob[
            0,
            target_class
        ][gt_class]
        .mean()
        .item()
    )

    # --------------------------------------------------
    # 6. Predictions
    # --------------------------------------------------

    original_prediction = (
        original_logits.argmax(1)[0]
        == target_class
    ).cpu().numpy()

    perturbed_prediction = (
        perturbed_logits.argmax(1)[0]
        == target_class
    ).cpu().numpy()

    gt_class_np = gt_class.cpu().numpy()

    # --------------------------------------------------
    # 7. Dice before deletion
    # --------------------------------------------------

    intersection_original = np.logical_and(
        original_prediction,
        gt_class_np,
    ).sum()

    denominator_original = (
        original_prediction.sum()
        + gt_class_np.sum()
    )

    dice_original = (
        2.0 * intersection_original
        / denominator_original
        if denominator_original > 0
        else 0.0
    )

    # --------------------------------------------------
    # 8. Dice after deletion
    # --------------------------------------------------

    intersection_perturbed = np.logical_and(
        perturbed_prediction,
        gt_class_np,
    ).sum()

    denominator_perturbed = (
        perturbed_prediction.sum()
        + gt_class_np.sum()
    )

    dice_perturbed = (
        2.0 * intersection_perturbed
        / denominator_perturbed
        if denominator_perturbed > 0
        else 0.0
    )

    # --------------------------------------------------
    # 9. Drops
    # --------------------------------------------------

    confidence_drop = (
        original_confidence
        - perturbed_confidence
    )

    dice_drop = (
        dice_original
        - dice_perturbed
    )

    return {
        "original_confidence": original_confidence,
        "perturbed_confidence": perturbed_confidence,
        "confidence_drop": confidence_drop,
        "original_dice": dice_original,
        "perturbed_dice": dice_perturbed,
        "dice_drop": dice_drop,
    }