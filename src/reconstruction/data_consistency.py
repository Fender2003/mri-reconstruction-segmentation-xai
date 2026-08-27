import torch


def data_consistency(
    reconstructed,
    original_images,
    sampling_mask,
):
    """
    Enforce consistency with the measured k-space samples.

    Parameters
    ----------
    reconstructed : torch.Tensor
        Reconstructed MRI image, shape (B, 1, H, W).

    original_images : torch.Tensor
        Fully sampled reference image used to obtain the
        measured k-space samples.

    sampling_mask : torch.Tensor
        K-space sampling mask.

    Returns
    -------
    corrected_image : torch.Tensor
        Data-consistent reconstruction.
    """

    # --------------------------------------------------
    # Ground-truth measured k-space
    # --------------------------------------------------

    measured_kspace = torch.fft.fftshift(
        torch.fft.fft2(
            original_images,
            norm="ortho",
        ),
        dim=(-2, -1),
    )

    # --------------------------------------------------
    # Reconstructed k-space
    # --------------------------------------------------

    reconstructed_kspace = torch.fft.fftshift(
        torch.fft.fft2(
            reconstructed,
            norm="ortho",
        ),
        dim=(-2, -1),
    )

    # --------------------------------------------------
    # Replace predicted values with measured values
    # wherever k-space was actually sampled
    # --------------------------------------------------

    corrected_kspace = (
        sampling_mask * measured_kspace
        +
        (1 - sampling_mask) * reconstructed_kspace
    )

    # --------------------------------------------------
    # Back to image space
    # --------------------------------------------------

    corrected_image = torch.fft.ifft2(
        torch.fft.ifftshift(
            corrected_kspace,
            dim=(-2, -1),
        ),
        norm="ortho",
    ).real

    return corrected_image