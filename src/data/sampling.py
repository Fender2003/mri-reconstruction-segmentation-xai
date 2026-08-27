import torch


def undersample_kspace(
    images,
    acceleration=4,
    center_fraction=0.08,
):
    """
    Perform random variable-density k-space undersampling.

    Parameters
    ----------
    images : torch.Tensor
        MRI images with shape (B, 1, H, W).

    acceleration : int
        Undersampling acceleration factor.

    center_fraction : float
        Fraction of central k-space lines that are fully sampled.

    Returns
    -------
    zero_filled : torch.Tensor
        Zero-filled reconstruction with shape (B, 1, H, W).

    mask : torch.Tensor
        Sampling mask with shape (1, 1, H, W).
    """

    # --------------------------------------------------
    # 1. Transform image to k-space
    # --------------------------------------------------

    kspace = torch.fft.fft2(
        images,
        norm="ortho",
    )

    kspace = torch.fft.fftshift(
        kspace,
        dim=(-2, -1),
    )

    _, _, H, W = kspace.shape

    # --------------------------------------------------
    # 2. Fully sample the low-frequency center
    # --------------------------------------------------

    center_width = int(W * center_fraction)

    mask_1d = torch.zeros(
        W,
        device=images.device,
    )

    center_start = (W - center_width) // 2
    center_end = center_start + center_width

    mask_1d[center_start:center_end] = 1

    # --------------------------------------------------
    # 3. Variable-density sampling outside the center
    # --------------------------------------------------

    target_lines = W // acceleration

    remaining = target_lines - center_width

    available = torch.ones(
        W,
        device=images.device,
        dtype=torch.bool,
    )

    available[center_start:center_end] = False

    # Distance from k-space center
    positions = torch.arange(
        W,
        device=images.device,
    )

    distance = torch.abs(
        positions - W / 2
    )

    # Higher probability near the center
    probability = (
        1.0 / torch.sqrt(1.0 + distance)
    )

    probability[~available] = 0

    probability = (
        probability / probability.sum()
    )

    selected = torch.multinomial(
        probability,
        num_samples=remaining,
        replacement=False,
    )

    mask_1d[selected] = 1

    # --------------------------------------------------
    # 4. Convert 1D mask to 2D
    # --------------------------------------------------

    mask = mask_1d.unsqueeze(0).repeat(H, 1)

    mask = mask.unsqueeze(0).unsqueeze(0)

    # --------------------------------------------------
    # 5. Apply mask in k-space
    # --------------------------------------------------

    undersampled = (
        kspace * mask.to(kspace.dtype)
    )

    # --------------------------------------------------
    # 6. Zero-filled reconstruction
    # --------------------------------------------------

    zero_filled = torch.fft.ifft2(
        torch.fft.ifftshift(
            undersampled,
            dim=(-2, -1),
        ),
        norm="ortho",
    ).real

    return zero_filled, mask


def create_fixed_sampling_mask(
    images,
    acceleration=2,
    center_fraction=0.08,
    seed=42,
):
    """
    Create a deterministic variable-density sampling mask
    for validation.

    The same seed produces the same mask.

    Parameters
    ----------
    images : torch.Tensor
        Reference tensor used only to obtain H and W and device.

    acceleration : int
        Undersampling acceleration factor.

    center_fraction : float
        Fraction of central k-space lines that are fully sampled.

    seed : int
        Random seed used to generate the fixed mask.

    Returns
    -------
    mask : torch.Tensor
        Fixed sampling mask with shape (1, 1, H, W).
    """

    _, _, H, W = images.shape

    generator = torch.Generator(
        device=images.device
    )

    generator.manual_seed(seed)

    # --------------------------------------------------
    # 1. Total number of sampled lines
    # --------------------------------------------------

    target_lines = W // acceleration

    # Exact center width
    center_width = round(
        W * center_fraction
    )

    # Make center width even
    if center_width % 2 != 0:
        center_width -= 1

    center_start = (
        W - center_width
    ) // 2

    center_end = (
        center_start + center_width
    )

    # --------------------------------------------------
    # 2. Start with empty mask
    # --------------------------------------------------

    mask_1d = torch.zeros(
        W,
        device=images.device,
    )

    # Fully sample center
    mask_1d[
        center_start:center_end
    ] = 1

    # --------------------------------------------------
    # 3. Remaining lines
    # --------------------------------------------------

    remaining = (
        target_lines - center_width
    )

    available = torch.ones(
        W,
        device=images.device,
        dtype=torch.bool,
    )

    available[
        center_start:center_end
    ] = False

    # --------------------------------------------------
    # 4. Variable-density probability
    # --------------------------------------------------

    positions = torch.arange(
        W,
        device=images.device,
    )

    distance = torch.abs(
        positions - W / 2
    )

    probability = (
        1.0 / torch.sqrt(1.0 + distance)
    )

    probability[~available] = 0

    probability = (
        probability / probability.sum()
    )

    # --------------------------------------------------
    # 5. Deterministic random selection
    # --------------------------------------------------

    selected = torch.multinomial(
        probability,
        num_samples=remaining,
        replacement=False,
        generator=generator,
    )

    mask_1d[selected] = 1

    # --------------------------------------------------
    # 6. Expand to 2D
    # --------------------------------------------------

    mask = mask_1d.unsqueeze(0).repeat(H, 1)

    mask = mask.unsqueeze(0).unsqueeze(0)

    return mask


def undersample_with_fixed_mask(
    images,
    mask,
):
    """
    Apply an existing fixed k-space sampling mask.

    Parameters
    ----------
    images : torch.Tensor
        MRI images with shape (B, 1, H, W).

    mask : torch.Tensor
        Sampling mask with shape (1, 1, H, W).

    Returns
    -------
    zero_filled : torch.Tensor
        Zero-filled reconstruction.

    mask : torch.Tensor
        The same sampling mask.
    """

    # --------------------------------------------------
    # 1. Image → k-space
    # --------------------------------------------------

    kspace = torch.fft.fftshift(
        torch.fft.fft2(
            images,
            norm="ortho",
        ),
        dim=(-2, -1),
    )

    # --------------------------------------------------
    # 2. Apply sampling mask
    # --------------------------------------------------

    undersampled = (
        kspace * mask.to(kspace.dtype)
    )

    # --------------------------------------------------
    # 3. k-space → zero-filled image
    # --------------------------------------------------

    zero_filled = torch.fft.ifft2(
        torch.fft.ifftshift(
            undersampled,
            dim=(-2, -1),
        ),
        norm="ortho",
    ).real

    return zero_filled, mask