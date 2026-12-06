import joblib
from flask import Flask , render_template , request
import pandas as pd
import os
saved = joblib.load("phone_model.joblib")
enc,scaler,model = saved["enc"],saved["scaler"],saved["model"]
num,cat,binary = saved["num"] , saved["cat"],saved["binary"]
app = Flask(__name__)
@app.route('/',methods=["GET","POST"])
def home():
    fare =None
    if request.method=="POST":
        f = request.form
        phone= pd.DataFrame({
            "brand":[f["brand"]],
            "age_months": [int(f["age_months"])],
            "ram_gb":[int(f["ram_gb"])],
            "storage_gb":[int(f["storage_gb"])],
            "condition":[f["condition"]],
            "has_box":[int(f["has_box"])],
            "has_bill":[int(f["has_bill"])],
            "display":[f["display"]],
            "performance":[f["performance"]],
            "buy_price":[int(f["buy_price"])]
        })
        new = pd.concat([
            pd.DataFrame(scaler.transform(phone[num]),columns=num),
            pd.DataFrame(enc.transform(phone[cat]),columns=enc.get_feature_names_out()),
            phone[binary].reset_index(drop=True)],axis=1)
        fare = model.predict(new)[0]
    return render_template('index.html',fare=fare)    
if __name__ == "__main__":
    
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)