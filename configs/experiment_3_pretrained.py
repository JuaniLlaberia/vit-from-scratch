from vit.config import Config, DataConfig, ModelConfig, TrainConfig

config = Config(
    name="experiment_3_pretrained",
    pretrained=True,
    model=ModelConfig(
        image_size=224,
        patch_size=16,
        embedding_dim=768,
        num_layers=12,
        num_heads=12,
        mlp_size=3072,
        mlp_dropout=0.0
    ),
    data=DataConfig(
        batch_size=128,
        rand_augment=False,
        # ImageNet statistics, the ones the pre-trained weights expect
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
    train=TrainConfig(
        epochs=8,
        warmup_epochs=1,
        learning_rate=5e-5,
        weight_decay=0.05,
        checkpoint_every=2
    )
)
