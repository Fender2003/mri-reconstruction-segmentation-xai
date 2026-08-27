from scripts.evaluate import main as evaluate_reconstruction_segmentation
from scripts.xai_evaluate import main as evaluate_xai

from src.evaluation.reliability import (
    calculate_reconstruction_reliability,
    calculate_segmentation_reliability,
    calculate_xai_spatial_reliability,
    calculate_xai_faithfulness,
    calculate_overall_xai_reliability,
    calculate_full_pipeline_reliability,
)
from src.config import load_config


def main():

    # ==================================================
    # Configuration
    # ==================================================

    config = load_config()

    # ==================================================
    # Reconstruction + Segmentation
    # ==================================================

    print()
    print("=" * 60)
    print("RUNNING RECONSTRUCTION + SEGMENTATION")
    print("=" * 60)

    reconstruction_segmentation_results = (
        evaluate_reconstruction_segmentation()
    )

    # ==================================================
    # XAI
    # ==================================================

    print()
    print("=" * 60)
    print("RUNNING XAI EVALUATION")
    print("=" * 60)

    xai_results = evaluate_xai()

    # ==================================================
    # Extract reconstruction metrics
    # ==================================================

    zero_filled_l1 = (
        reconstruction_segmentation_results[
            "zero_filled_l1"
        ]
    )

    final_reconstruction_l1 = (
        reconstruction_segmentation_results[
            "final_reconstruction_l1"
        ]
    )

    # ==================================================
    # Extract segmentation metrics
    # ==================================================

    segmentation_dice = (
        reconstruction_segmentation_results[
            "segmentation_dice"
        ]
    )

    # ==================================================
    # Extract XAI metrics
    # ==================================================

    cam_precision = (
        xai_results["cam_precision"]
    )

    cam_recall = (
        xai_results["cam_recall"]
    )

    cam_iou = (
        xai_results["cam_iou"]
    )

    confidence_drop = (
        xai_results["confidence_drop"]
    )

    dice_drop = (
        xai_results["dice_drop"]
    )

    # ==================================================
    # Reconstruction reliability
    # ==================================================

    reconstruction_reliability = (
        calculate_reconstruction_reliability(
            zero_filled_l1,
            final_reconstruction_l1,
        )
    )

    # ==================================================
    # Segmentation reliability
    # ==================================================

    segmentation_reliability = (
        calculate_segmentation_reliability(
            segmentation_dice
        )
    )

    # ==================================================
    # XAI spatial reliability
    # ==================================================

    xai_spatial_reliability = (
        calculate_xai_spatial_reliability(
            cam_precision,
            cam_recall,
            cam_iou,
        )
    )

    # ==================================================
    # XAI faithfulness
    # ==================================================

    xai_faithfulness = (
        calculate_xai_faithfulness(
            confidence_drop,
            dice_drop,
        )
    )

    # ==================================================
    # Overall XAI reliability
    # ==================================================

    overall_xai_reliability = (
        calculate_overall_xai_reliability(
            xai_spatial_reliability,
            xai_faithfulness,
        )
    )

    # ==================================================
    # Reliability weights
    # ==================================================

    reconstruction_weight = config[
        "reliability"
    ]["reconstruction_weight"]

    segmentation_weight = config[
        "reliability"
    ]["segmentation_weight"]

    xai_weight = config[
        "reliability"
    ]["xai_weight"]

    # ==================================================
    # Full pipeline reliability
    # ==================================================

    full_pipeline_reliability = (
        calculate_full_pipeline_reliability(
            reconstruction_reliability,
            segmentation_reliability,
            overall_xai_reliability,
            reconstruction_weight,
            segmentation_weight,
            xai_weight,
        )
    )

    # ==================================================
    # Final report
    # ==================================================

    print()
    print("=" * 60)
    print("FULL PIPELINE RELIABILITY")
    print("=" * 60)

    print()
    print("--- Reconstruction ---")

    print(
        f"Zero-Filled L1              : "
        f"{zero_filled_l1:.4f}"
    )

    print(
        f"Final Reconstruction L1     : "
        f"{final_reconstruction_l1:.4f}"
    )

    print(
        f"Reconstruction Reliability  : "
        f"{reconstruction_reliability:.4f}"
    )

    print()
    print("--- Segmentation ---")

    print(
        f"Segmentation Reliability    : "
        f"{segmentation_reliability:.4f}"
    )

    print()
    print("--- XAI Spatial ---")

    print(
        f"CAM Precision               : "
        f"{cam_precision:.4f}"
    )

    print(
        f"CAM Coverage / Recall      : "
        f"{cam_recall:.4f}"
    )

    print(
        f"CAM IoU                     : "
        f"{cam_iou:.4f}"
    )

    print(
        f"XAI Spatial Reliability     : "
        f"{xai_spatial_reliability:.4f}"
    )

    print()
    print("--- XAI Faithfulness ---")

    print(
        f"Confidence Drop             : "
        f"{confidence_drop:.4f}"
    )

    print(
        f"Dice Drop                   : "
        f"{dice_drop:.4f}"
    )

    print(
        f"XAI Faithfulness            : "
        f"{xai_faithfulness:.4f}"
    )

    print(
        f"Overall XAI Reliability     : "
        f"{overall_xai_reliability:.4f}"
    )

    print()
    print("--- Full Pipeline ---")

    print(
        f"Reconstruction Weight       : "
        f"{reconstruction_weight:.2f}"
    )

    print(
        f"Segmentation Weight         : "
        f"{segmentation_weight:.2f}"
    )

    print(
        f"XAI Weight                  : "
        f"{xai_weight:.2f}"
    )

    print("-" * 60)

    print(
        f"FULL PIPELINE RELIABILITY   : "
        f"{full_pipeline_reliability:.4f}"
    )

    print(
        f"FULL PIPELINE RELIABILITY % : "
        f"{full_pipeline_reliability * 100:.2f}%"
    )

    print("=" * 60)

    # ==================================================
    # Return complete results
    # ==================================================

    return {
        "reconstruction": {
            **reconstruction_segmentation_results,
            "reliability": reconstruction_reliability,
        },
        "segmentation": {
            "dice": segmentation_dice,
            "reliability": segmentation_reliability,
        },
        "xai": {
            **xai_results,
            "spatial_reliability": xai_spatial_reliability,
            "faithfulness": xai_faithfulness,
            "overall_reliability": overall_xai_reliability,
        },
        "full_pipeline_reliability": full_pipeline_reliability,
        "full_pipeline_reliability_percent": (
            full_pipeline_reliability * 100
        ),
    }


if __name__ == "__main__":
    main()