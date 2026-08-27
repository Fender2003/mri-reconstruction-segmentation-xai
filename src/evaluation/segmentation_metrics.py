import torch


def dice_score(
    prediction,
    target,
):
    """
    Compute Dice score for a single binary mask.
    """

    prediction = prediction.bool()
    target = target.bool()

    intersection = (
        prediction & target
    ).sum().float()

    denominator = (
        prediction.sum()
        + target.sum()
    ).float()

    if denominator == 0:
        return torch.tensor(1.0)

    return (
        2.0 * intersection / denominator
    )


def dice_score_per_class(
    prediction,
    target,
    class_id,
):
    """
    Compute Dice score for one segmentation class.

    Parameters
    ----------
    prediction : torch.Tensor
        Predicted segmentation mask, shape (B, H, W).

    target : torch.Tensor
        Ground-truth segmentation mask, shape (B, H, W).

    class_id : int
        Class to evaluate.
    """

    prediction_class = (
        prediction == class_id
    )

    target_class = (
        target == class_id
    )

    intersection = (
        prediction_class & target_class
    ).sum().float()

    denominator = (
        prediction_class.sum()
        + target_class.sum()
    ).float()

    if denominator == 0:
        return torch.tensor(1.0)

    return (
        2.0 * intersection / denominator
    )


def mean_dice_score(
    prediction,
    target,
    foreground_classes=(1, 2, 3),
):
    """
    Compute mean Dice across foreground classes.

    Classes with no ground-truth or predicted pixels in a
    batch are handled using Dice = 1 when both masks are empty.
    """

    scores = []

    for class_id in foreground_classes:

        score = dice_score_per_class(
            prediction,
            target,
            class_id,
        )

        scores.append(score)

    return torch.stack(scores).mean().item()