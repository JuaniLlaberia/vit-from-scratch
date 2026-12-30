from vit.config import Config, DataConfig, ModelConfig, TrainConfig

config = Config(
    name="experiment_1_small",
    model=ModelConfig(
        image_size=32,
        patch_size=4,
        embedding_dim=192,
        num_layers=6,
        num_heads=3,
        mlp_size=768
    ),
    data=DataConfig(batch_size=512),
    train=TrainConfig(
        epochs=200,
        warmup_epochs=10,
        learning_rate=1e-3,
        weight_decay=0.05
    )
)
