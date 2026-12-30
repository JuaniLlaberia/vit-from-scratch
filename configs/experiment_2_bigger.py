from vit.config import Config, DataConfig, ModelConfig, TrainConfig

# Same recipe as experiment 1, only the model size changes
config = Config(
    name="experiment_2_bigger",
    model=ModelConfig(
        image_size=32,
        patch_size=4,
        embedding_dim=384,
        num_layers=12,
        num_heads=6,
        mlp_size=1536
    ),
    data=DataConfig(batch_size=512),
    train=TrainConfig(
        epochs=200,
        warmup_epochs=10,
        learning_rate=1e-3,
        weight_decay=0.05
    )
)
