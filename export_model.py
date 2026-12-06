import joblib
import phone as ph

joblib.dump({
    "enc":ph.enc,
    "model":ph.model,
    "scaler":ph.scaler,
    "num":ph.num,
    "binary":ph.binary,
    "cat":ph.cat
} , "phone_model.joblib")

print("file saved in phone_model.joblib")
