import numpy as np
import torch

from src.config import load_config
from src.data.dataset import create_dataloaders
from src.data.sampling import (
    create_fixed_sampling_mask,
    undersample_with_fixed_mask,
)
from src.evaluation.reconstruction_metrics import (
    reconstruction_metrics,
)
from src.evaluation.segmentation_metrics import (
    dice_score_per_class,
    mean_dice_score,
)
from src.models.loaders import load_models
from src.reconstruction.data_consistency import (
    data_consistency,
)


def main():

    # ==================================================
    # Configuration
    # ==================================================

    config = load_config()

    # ==================================================
    # Device
    # ==================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # ==================================================
    # Dataset
    # ==================================================

    dataset_path = config["dataset"]["path"]

    batch_size = config["dataloader"]["batch_size"]
    num_workers = config["dataloader"]["num_workers"]

    train_fraction = config["dataset"]["train_fraction"]
    split_seed = config["dataset"]["split_seed"]

    (
        train_loader,
        val_loader,
        train_patients,
        val_patients,
    ) = create_dataloaders(
        data_dir=dataset_path,
        batch_size=batch_size,
        num_workers=num_workers,
        train_fraction=train_fraction,
        seed=split_seed,
    )

    print(
        "Training patients:",
        len(train_patients),
    )

    print(
        "Validation patients:",
        len(val_patients),
    )

    print(
        "Training slices:",
        len(train_loader.dataset),
    )

    print(
        "Validation slices:",
        len(val_loader.dataset),
    )

    # ==================================================
    # Models
    # ==================================================

    recon_checkpoint = (
        config["checkpoints"]["reconstruction"]
    )

    seg_checkpoint = (
        config["checkpoints"]["segmentation"]
    )

    recon_model, seg_model = load_models(
        reconstruction_checkpoint=recon_checkpoint,
        segmentation_checkpoint=seg_checkpoint,
        device=device,
    )

    print(
        "Reconstruction model loaded:",
        type(recon_model).__name__,
    )

    print(
        "Segmentation model loaded:",
        type(seg_model).__name__,
    )

    # ==================================================
    # Validation sampling
    # ==================================================

    validation_sampling = (
        config["sampling"]["validation"]
    )

    validation_acceleration = (
        validation_sampling["acceleration"]
    )

    validation_center_fraction = (
        validation_sampling["center_fraction"]
    )

    validation_seed = (
        validation_sampling["seed"]
    )

    # Create fixed validation mask
    first_images, _ = next(iter(val_loader))

    first_images = first_images.to(device)

    fixed_val_mask = create_fixed_sampling_mask(
        first_images,
        acceleration=validation_acceleration,
        center_fraction=validation_center_fraction,
        seed=validation_seed,
    )

    print(
        "Validation acceleration:",
        validation_acceleration,
    )

    print(
        "Validation center fraction:",
        validation_center_fraction,
    )

    # ==================================================
    # Reconstruction metrics
    # ==================================================

    zero_filled_l1 = []
    final_reconstruction_l1 = []

    zero_filled_psnr = []
    final_reconstruction_psnr = []

    # ==================================================
    # Segmentation metrics
    # ==================================================

    segmentation_dice_scores = []

    # ==================================================
    # Evaluation
    # ==================================================

    recon_model.eval()
    seg_model.eval()

    with torch.no_grad():

        for images, gt_masks in val_loader:

            images = images.to(device)
            gt_masks = gt_masks.to(device)

            # ------------------------------------------
            # 1. Fixed validation undersampling
            # ------------------------------------------

            zero_filled, sampling_mask = (
                undersample_with_fixed_mask(
                    images,
                    fixed_val_mask,
                )
            )

            # ------------------------------------------
            # 2. U-Net #1 reconstruction
            # ------------------------------------------

            residual = recon_model(
                zero_filled
            )

            reconstructed = (
                zero_filled + residual
            )

            # ------------------------------------------
            # 3. Data consistency
            # ------------------------------------------

            reconstructed_dc = data_consistency(
                reconstructed,
                images,
                sampling_mask,
            )

            # ------------------------------------------
            # 4. Reconstruction metrics
            # ------------------------------------------

            zf_metrics = reconstruction_metrics(
                zero_filled,
                images,
                data_range=config[
                    "reconstruction"
                ]["data_range"],
            )

            dc_metrics = reconstruction_metrics(
                reconstructed_dc,
                images,
                data_range=config[
                    "reconstruction"
                ]["data_range"],
            )

            zero_filled_l1.append(
                zf_metrics["l1"]
            )

            final_reconstruction_l1.append(
                dc_metrics["l1"]
            )

            zero_filled_psnr.append(
                zf_metrics["psnr"]
            )

            final_reconstruction_psnr.append(
                dc_metrics["psnr"]
            )

            # ------------------------------------------
            # 5. Segmentation
            # ------------------------------------------

            seg_input = reconstructed_dc.repeat(
                1,
                3,
                1,
                1,
            )

            logits = seg_model(
                seg_input
            )

            pred_masks = logits.argmax(
                dim=1
            )

            # ------------------------------------------
            # 6. Segmentation Dice
            # ------------------------------------------

            dice = mean_dice_score(
                pred_masks,
                gt_masks,
                foreground_classes=config[
                    "segmentation"
                ]["foreground_classes"],
            )

            segmentation_dice_scores.append(
                dice
            )

    # ==================================================
    # Aggregate reconstruction results
    # ==================================================

    mean_zf_l1 = np.mean(
        zero_filled_l1
    )

    mean_dc_l1 = np.mean(
        final_reconstruction_l1
    )

    mean_zf_psnr = np.mean(
        zero_filled_psnr
    )

    mean_dc_psnr = np.mean(
        final_reconstruction_psnr
    )

    # ==================================================
    # Aggregate segmentation results
    # ==================================================

    mean_segmentation_dice = np.mean(
        segmentation_dice_scores
    )

    # ==================================================
    # Results
    # ==================================================

    print()
    print("=" * 60)
    print("RECONSTRUCTION + SEGMENTATION EVALUATION")
    print("=" * 60)

    print()
    print("--- Reconstruction ---")

    print(
        f"Zero-Filled L1          : "
        f"{mean_zf_l1:.4f}"
    )

    print(
        f"U-Net #1 + DC L1        : "
        f"{mean_dc_l1:.4f}"
    )

    print(
        f"Zero-Filled PSNR        : "
        f"{mean_zf_psnr:.2f} dB"
    )

    print(
        f"U-Net #1 + DC PSNR      : "
        f"{mean_dc_psnr:.2f} dB"
    )

    print(
        f"L1 improvement          : "
        f"{mean_zf_l1 - mean_dc_l1:.4f}"
    )

    print(
        f"PSNR improvement        : "
        f"{mean_dc_psnr - mean_zf_psnr:.2f} dB"
    )

    print()
    print("--- Segmentation ---")

    print(
        f"Mean Segmentation Dice  : "
        f"{mean_segmentation_dice:.4f}"
    )


    print("=" * 60)

        # ==================================================
        # Return structured results
        # ==================================================

    return {
            "zero_filled_l1": mean_zf_l1,
            "final_reconstruction_l1": mean_dc_l1,
            "zero_filled_psnr": mean_zf_psnr,
            "final_reconstruction_psnr": mean_dc_psnr,
            "segmentation_dice": mean_segmentation_dice,
        }


if __name__ == "__main__":
    main()