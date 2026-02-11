import json
import shutil
import os

print("Checking if new model should be promoted...")

with open("model_registry.json") as f:
    baseline = json.load(f)

with open("new_metrics.json") as f:
    new = json.load(f)

print("Baseline F1:", baseline["f1_score"])
print("New F1:", new["f1_score"])

# 🔥 MANDATORY LOGIC GATE
if new["f1_score"] >= baseline["f1_score"]:
    print("New model is BETTER → Promoting to production")

    # update registry
    with open("model_registry.json","w") as f:
        json.dump(new,f,indent=4)

    # move artifacts to production
    shutil.copy("new_model.joblib","production_model.joblib")
    shutil.copy("new_vectorizer.joblib","production_vectorizer.joblib")

    print("Model promoted successfully!")

else:
    print("New model is WORSE → Pipeline stopped")
    exit()
