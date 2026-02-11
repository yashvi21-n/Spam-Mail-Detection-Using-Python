import subprocess

print("Running full MLOps pipeline...\n")

subprocess.run(["python", "train_pipeline.py"])
subprocess.run(["python", "promote_model.py"])

print("\nPipeline finished.")
