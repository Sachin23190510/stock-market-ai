import joblib
import pickle

OLD_MODEL = "models/cross_sectional_gbm.pkl"
NEW_MODEL = "models/cross_sectional_gbm_joblib.pkl"

with open(OLD_MODEL, "rb") as f:
    model = pickle.load(f)

joblib.dump(model, NEW_MODEL)

print("Model successfully converted to joblib format.")
