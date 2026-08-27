import segmentation_models_pytorch as smp


class SegmentationModel(smp.Unet):

    def __init__(self):

        super().__init__(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=4,
        )