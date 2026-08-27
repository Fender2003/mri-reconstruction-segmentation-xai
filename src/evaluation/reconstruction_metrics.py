import math

import torch


def l1_error(
    reconstruction,
    target,
):
    """
    Compute mean absolute reconstruction error.
    """

    return torch.mean(
        torch.abs(
            reconstruction - target
        )
    ).item()


def mse_error(
    reconstruction,
    target,
):
    """
    Compute mean squared reconstruction error.
    """

    return torch.mean(
        (reconstruction - target) ** 2
    ).item()


def psnr(
    reconstruction,
    target,
    data_range=1.0,
):
    """
    Compute PSNR in decibels.

    Assumes images are normalized to [0, data_range].
    """

    mse = mse_error(
        reconstruction,
        target,
    )

    if mse <= 0:
        return float("inf")

    return 10.0 * math.log10(
        (data_range ** 2) / mse
    )


def reconstruction_metrics(
    reconstruction,
    target,
    data_range=1.0,
):
    """
    Compute all reconstruction metrics.
    """

    return {
        "l1": l1_error(
            reconstruction,
            target,
        ),
        "mse": mse_error(
            reconstruction,
            target,
        ),
        "psnr": psnr(
            reconstruction,
            target,
            data_range,
        ),
    }