from pathlib import Path
import random
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ACDCSliceDataset(Dataset):

    def __init__(self, patient_dirs):

        self.samples = []

        for patient in patient_dirs:

            patient = Path(patient)

            image_file = (
                patient
                / f"{patient.name}_sax_ed.nii.gz"
            )

            mask_file = (
                patient
                / f"{patient.name}_sax_ed_gt.nii.gz"
            )

            # Load each 3D volume once
            image = nib.load(
                image_file
            ).get_fdata().astype(np.float32)

            mask = nib.load(
                mask_file
            ).get_fdata().astype(np.int64)

            n_slices = image.shape[-1]

            # Convert volume into individual 2D slices
            for z in range(n_slices):

                self.samples.append(
                    (
                        image[:, :, z],
                        mask[:, :, z],
                    )
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        image, mask = self.samples[idx]

        # Normalize MRI intensity
        image = image / 255.0

        # (H, W) -> (1, H, W)
        image = torch.from_numpy(
            image
        ).unsqueeze(0)

        mask = torch.from_numpy(mask)

        return image, mask


def create_patient_split(
    data_dir,
    train_fraction=0.8,
    seed=42,
):
    """
    Create a patient-level train/validation split.

    Patients are shuffled before splitting so that slices from
    the same patient cannot appear in both sets.
    """

    import random

    patients = sorted(
        (
            Path(data_dir) / "train"
        ).glob("patient*")
    )

    random.seed(seed)

    random.shuffle(patients)

    split_idx = int(
        train_fraction * len(patients)
    )

    train_patients = patients[:split_idx]

    val_patients = patients[split_idx:]

    return train_patients, val_patients


def create_dataloaders(
    data_dir,
    batch_size=8,
    num_workers=2,
    train_fraction=0.8,
    seed=42,
):
    """
    Create the training and validation DataLoaders.
    """

    train_patients, val_patients = (
        create_patient_split(
            data_dir=data_dir,
            train_fraction=train_fraction,
            seed=seed,
        )
    )

    train_dataset = ACDCSliceDataset(
        train_patients
    )

    val_dataset = ACDCSliceDataset(
        val_patients
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return (
        train_loader,
        val_loader,
        train_patients,
        val_patients,
    )