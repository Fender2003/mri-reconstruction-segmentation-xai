import numpy as np
import torch
from src.reconstruction.data_consistency import (
    data_consistency,
)
from src.config import load_config
from src.data.dataset import create_dataloaders
from src.data.sampling import (
    create_fixed_sampling_mask,
    undersample_with_fixed_mask,
)
from src.models.loaders import load_models
from src.xai.gradcam import generate_segmentation_gradcam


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
        "Validation patients:",
        len(val_patients),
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

    recon_model.eval()
    seg_model.eval()

    # ==================================================
    # Validation sampling configuration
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

    # ==================================================
    # XAI configuration
    # ==================================================

    target_class = config["xai"]["target_class"]

    cam_percentile = config["xai"]["cam_percentile"]

    # ==================================================
    # Fixed validation mask
    # ==================================================

    first_images, _ = next(iter(val_loader))

    first_images = first_images.to(device)

    fixed_val_mask = create_fixed_sampling_mask(
        first_images,
        acceleration=validation_acceleration,
        center_fraction=validation_center_fraction,
        seed=validation_seed,
    )

    # ==================================================
    # Grad-CAM target layer
    # ==================================================

    target_layers = [
        seg_model.encoder.layer4
    ]

    # ==================================================
    # Metric storage
    # ==================================================

    localization_scores = []
    cam_precisions = []
    cam_recalls = []
    cam_ious = []

    confidence_drops = []
    dice_drops = []

    gt_lv_slices = 0
    predicted_lv_slices = 0
    cam_generated_slices = 0
    # ==================================================
    # Validation evaluation
    # ==================================================

    for images_batch, gt_masks_batch in val_loader:

        images_batch = images_batch.to(device)
        gt_masks_batch = gt_masks_batch.to(device)

        # ------------------------------------------------
        # Reconstruction → Data Consistency
        # ------------------------------------------------

        with torch.no_grad():

            zero_filled_batch, sampling_mask_batch = (
                undersample_with_fixed_mask(
                    images_batch,
                    fixed_val_mask,
                )
            )

            residual_batch = recon_model(
                zero_filled_batch
            )

            reconstructed_batch = (
                zero_filled_batch
                + residual_batch
            )

            reconstructed_dc_batch = data_consistency(
                reconstructed_batch,
                images_batch,
                sampling_mask_batch,
            )

            # ------------------------------------------------
            # Segmentation
            # ------------------------------------------------

            seg_input_batch = (
                reconstructed_dc_batch.repeat(
                    1,
                    3,
                    1,
                    1,
                )
            )

            logits_batch = seg_model(
                seg_input_batch
            )

            pred_masks_batch = (
                logits_batch.argmax(1)
            )

        # ------------------------------------------------
        # Process individual slices
        # ------------------------------------------------

        for i in range(
            images_batch.shape[0]
        ):

            # Ground-truth LV
            gt_lv = (
                gt_masks_batch[i]
                == target_class
            )

            # Skip slices without LV
            if gt_lv.sum().item() == 0:
                continue

            gt_lv_slices += 1
            # ------------------------------------------------
            # Predicted LV
            # ------------------------------------------------

            pred_mask = (
                pred_masks_batch[i]
                .cpu()
                .numpy()
            )

            lv_mask = (
                pred_mask == target_class
            ).astype(
                np.float32
            )

            # Skip if model predicted no LV
            if lv_mask.sum() == 0:
                continue

            predicted_lv_slices += 1

            # ------------------------------------------------
            # Grad-CAM
            # ------------------------------------------------

            input_image = (
                seg_input_batch[i:i + 1]
            )

            grayscale_cam = (
                generate_segmentation_gradcam(
                    model=seg_model,
                    input_image=input_image,
                    predicted_mask=pred_mask,
                    target_class=target_class,
                    target_layer=target_layers[0],
                )
            )
            if grayscale_cam is None:
                continue

            cam_generated_slices += 1
            # ------------------------------------------------
            # Threshold top CAM activations
            # ------------------------------------------------

            threshold = np.percentile(
                grayscale_cam,
                cam_percentile,
            )

            cam_region = (
                grayscale_cam >= threshold
            )

            gt_lv_np = (
                gt_lv
                .cpu()
                .numpy()
            )

            # ------------------------------------------------
            # CAM Precision
            #
            # Of all important CAM pixels,
            # how many fall inside the GT LV?
            # ------------------------------------------------

            intersection = np.logical_and(
                cam_region,
                gt_lv_np,
            ).sum()

            cam_area = cam_region.sum()

            precision = (
                intersection / cam_area
                if cam_area > 0
                else 0.0
            )

            # ------------------------------------------------
            # CAM Coverage / Recall
            #
            # Of the GT LV pixels,
            # how many are covered by important CAM pixels?
            # ------------------------------------------------

            gt_area = gt_lv_np.sum()

            recall = (
                intersection / gt_area
                if gt_area > 0
                else 0.0
            )

            # ------------------------------------------------
            # CAM IoU
            # ------------------------------------------------

            union = np.logical_or(
                cam_region,
                gt_lv_np,
            ).sum()

            iou = (
                intersection / union
                if union > 0
                else 0.0
            )

            # ------------------------------------------------
            # XAI Faithfulness
            # ------------------------------------------------

            # Original segmentation probabilities
            with torch.no_grad():

                original_logits = seg_model(
                    input_image
                )

                original_prob = torch.softmax(
                    original_logits,
                    dim=1,
                )

            # ------------------------------------------------
            # Original LV confidence
            #
            # Mean probability assigned to LV pixels
            # in the ground-truth LV region.
            # ------------------------------------------------

            original_confidence = (
                original_prob[0, target_class][gt_lv]
                .mean()
                .item()
            )

            # ------------------------------------------------
            # Original LV Dice
            # ------------------------------------------------

            original_pred = (
                original_logits.argmax(1)[0]
                == target_class
            ).cpu().numpy()

            intersection_original = np.logical_and(
                original_pred,
                gt_lv_np,
            ).sum()

            dice_original = (
                2 * intersection_original
                /
                (
                    original_pred.sum()
                    + gt_lv_np.sum()
                )
                if (
                    original_pred.sum()
                    + gt_lv_np.sum()
                ) > 0
                else 0.0
            )

            # ------------------------------------------------
            # Delete important Grad-CAM regions
            # ------------------------------------------------

            deletion_mask = (
                grayscale_cam >= threshold
            )

            perturbed_input = (
                input_image.clone()
            )

            deletion_mask_torch = (
                torch.from_numpy(
                    deletion_mask
                )
                .to(device)
            )

            perturbed_input[
                0,
                :,
                deletion_mask_torch,
            ] = 0.0

            # ------------------------------------------------
            # Perturbed segmentation
            # ------------------------------------------------

            with torch.no_grad():

                perturbed_logits = seg_model(
                    perturbed_input
                )

                perturbed_prob = torch.softmax(
                    perturbed_logits,
                    dim=1,
                )

            # ------------------------------------------------
            # Perturbed LV confidence
            # ------------------------------------------------

            perturbed_confidence = (
                perturbed_prob[0, target_class][gt_lv]
                .mean()
                .item()
            )

            # ------------------------------------------------
            # Perturbed LV Dice
            # ------------------------------------------------

            perturbed_pred = (
                perturbed_logits.argmax(1)[0]
                == target_class
            ).cpu().numpy()

            intersection_perturbed = np.logical_and(
                perturbed_pred,
                gt_lv_np,
            ).sum()

            dice_perturbed = (
                2 * intersection_perturbed
                /
                (
                    perturbed_pred.sum()
                    + gt_lv_np.sum()
                )
                if (
                    perturbed_pred.sum()
                    + gt_lv_np.sum()
                ) > 0
                else 0.0
            )

            # ------------------------------------------------
            # Drops
            # ------------------------------------------------

            confidence_drop = (
                original_confidence
                - perturbed_confidence
            )

            dice_drop = (
                dice_original
                - dice_perturbed
            )

            confidence_drops.append(
                confidence_drop
            )

            dice_drops.append(
                dice_drop
            )
            # ------------------------------------------------
            # Store metrics
            # ------------------------------------------------

            cam_precisions.append(
                precision
            )

            cam_recalls.append(
                recall
            )

            cam_ious.append(
                iou
            )

            # Keep compatibility with previous
            # localization metric.
            localization_scores.append(
                precision
            )

    # ==================================================
    # Results
    # ==================================================
    print()
    print("===== XAI DEBUG =====")
    print("GT LV slices:", gt_lv_slices)
    print("Predicted LV slices:", predicted_lv_slices)
    print("CAM generated:", cam_generated_slices)
    print()
    print("=" * 60)
    print("XAI SPATIAL EVALUATION")
    print("=" * 60)

    print(
        f"CAM Precision        : "
        f"{np.mean(cam_precisions):.4f} "
        f"+/- {np.std(cam_precisions):.4f}"
    )

    print(
        f"CAM Coverage / Recall: "
        f"{np.mean(cam_recalls):.4f} "
        f"+/- {np.std(cam_recalls):.4f}"
    )

    print(
        f"CAM IoU              : "
        f"{np.mean(cam_ious):.4f} "
        f"+/- {np.std(cam_ious):.4f}"
    )

    print()

    print(
        f"Confidence Drop     : "
        f"{np.mean(confidence_drops):.4f} "
        f"+/- {np.std(confidence_drops):.4f}"
    )

    print(
        f"Dice Drop            : "
        f"{np.mean(dice_drops):.4f} "
        f"+/- {np.std(dice_drops):.4f}"
    )

    print()

    print(
        f"Images evaluated: "
        f"{len(cam_precisions)}"
    )

    print("=" * 60)
    # ==================================================
    # Return structured results
    # ==================================================

    return {
        "cam_precision": float(
            np.mean(cam_precisions)
        ),
        "cam_recall": float(
            np.mean(cam_recalls)
        ),
        "cam_iou": float(
            np.mean(cam_ious)
        ),
        "confidence_drop": float(
            np.mean(confidence_drops)
        ),
        "dice_drop": float(
            np.mean(dice_drops)
        ),
        "images_evaluated": len(
            cam_precisions
        ),
    }

if __name__ == "__main__":
    main()