import numpy as np


def clip_reliability(value):
    """
    Keep a reliability value in the range [0, 1].
    """

    return float(
        np.clip(value, 0.0, 1.0)
    )


def calculate_reconstruction_reliability(
    zero_filled_l1,
    final_reconstruction_l1,
):
    """
    Calculate reconstruction reliability based on
    relative L1 improvement over zero-filled reconstruction.

    Reliability = 1 - (final L1 / zero-filled L1)

    Higher reconstruction improvement produces
    higher reliability.
    """

    if zero_filled_l1 <= 0:
        return 0.0

    reliability = (
        1.0
        - (
            final_reconstruction_l1
            / zero_filled_l1
        )
    )

    return clip_reliability(
        reliability
    )


def calculate_segmentation_reliability(
    segmentation_dice,
):
    """
    Segmentation reliability is the mean
    foreground Dice score.
    """

    return clip_reliability(
        segmentation_dice
    )


def calculate_xai_spatial_reliability(
    cam_precision,
    cam_recall,
    cam_iou,
):
    """
    Combine CAM spatial metrics into one
    XAI spatial reliability score.

    Equal weighting is used for precision,
    recall and IoU.
    """

    reliability = (
        cam_precision
        + cam_recall
        + cam_iou
    ) / 3.0

    return clip_reliability(
        reliability
    )


def calculate_xai_faithfulness(
    confidence_drop,
    dice_drop,
):
    """
    Combine confidence and Dice drops into
    one XAI faithfulness score.

    Larger drops indicate that deleting
    important CAM regions has a stronger
    effect on the model.
    """

    confidence_component = clip_reliability(
        np.mean(
            np.maximum(
                confidence_drop,
                0.0,
            )
        )
    )

    dice_component = clip_reliability(
        np.mean(
            np.maximum(
                dice_drop,
                0.0,
            )
        )
    )

    return (
        confidence_component
        + dice_component
    ) / 2.0


def calculate_full_pipeline_reliability(
    reconstruction_reliability,
    segmentation_reliability,
    xai_reliability,
    reconstruction_weight=0.30,
    segmentation_weight=0.40,
    xai_weight=0.30,
):
    """
    Calculate the final full-pipeline reliability score.

    The three component reliabilities are combined
    using configurable weights.
    """

    weight_sum = (
        reconstruction_weight
        + segmentation_weight
        + xai_weight
    )

    if weight_sum <= 0:
        raise ValueError(
            "Reliability weights must sum to a "
            "positive value."
        )

    # Normalize weights so that the function
    # remains valid even if they do not sum
    # exactly to 1.
    reconstruction_weight /= weight_sum
    segmentation_weight /= weight_sum
    xai_weight /= weight_sum

    reliability = (
        reconstruction_weight
        * reconstruction_reliability
        +
        segmentation_weight
        * segmentation_reliability
        +
        xai_weight
        * xai_reliability
    )

    return clip_reliability(
        reliability
    )


def calculate_overall_xai_reliability(
    xai_spatial_reliability,
    xai_faithfulness,
):
    """
    Combine XAI spatial reliability and
    XAI faithfulness into the overall XAI
    reliability score.

    Equal weighting is used.
    """

    reliability = (
        xai_spatial_reliability
        + xai_faithfulness
    ) / 2.0

    return clip_reliability(
        reliability
    )