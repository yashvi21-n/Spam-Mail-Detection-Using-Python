# Spam Mail Detection Using Python

## Overview
   This project is an extension of an open-source Spam Mail Detection repository.  
   I improved the original Naive Bayes model by using a **Logistic Regression model with TF-IDF vectorization**, which gives better accuracy and F1-score.  
   Additionally, I implemented a **simple MLOps pipeline** that:
   1. Trains the new model.
   2. Logs the metrics (`accuracy` and `f1_score`).
   3. Compares the new model with a **production baseline** stored in `model_registry.json`.
   4. Promotes the model to production **only if it improves** on the baseline metrics.  

   This simulates a real-world ML workflow with conditional deployment.

## How to Use
1. **Install Dependencies:**
   ```
   pip install pandas scikit-learn joblib
   ```

2. **Run the Code:**
   - Ensure that the `mail_data.csv` file is present in the same directory.
   ```
   python run_pipeline.py
   ```

3. **Results:**
   new_model.joblib
   new_vectorizer.joblib
   new_metrics.json
   production_model.joblib
   production_vectorizer.joblib

## Assumptions and Limitations
   Assumes dataset columns are Category and Message.
   The pipeline only checks F1-score for promotion; no other metrics are considered.
   No API deployment is included, as the assignment did not require it.
   Dataset must be small enough to train quickly on local machine.