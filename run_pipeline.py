from src.gait_lameness.pipeline import GaitLamenessPipeline

pipeline = GaitLamenessPipeline()

result = pipeline.predict("datasets/cowscreening_db/train/train_chunk_0.npz")

print(result)