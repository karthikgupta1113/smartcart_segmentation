from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

encoder = joblib.load("encoder.joblib")
scaler = joblib.load("scaler.joblib")
pca = joblib.load("pca.joblib")
model = joblib.load("model.joblib")
columns = joblib.load("columns.joblib")
medians = joblib.load("medians.joblib")
reference_date = joblib.load("reference_date.joblib")

cluster_names = {
    0: "Family shoppers",
    1: "Loyal high-value",
    2: "High-value singles",
    3: "Digital browsers"
}

suggestions = {
    "Family shoppers": "Offer discounts and coupons",
    "Loyal high-value": "Invite to loyalty program",
    "Digital browsers": "Send sales and heavy discounts",
    "High-value singles": "Offer premium services"
}

festival_offers = {
    "Family shoppers": "20% off on family festival packs",
    "Loyal high-value": "Double loyalty points this festival",
    "Digital browsers": "Flat 30% off on festival web orders",
    "High-value singles": "Free express gift delivery and VIP access"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No input data provided"}), 400

    required_fields = [
        "income", "age", "education", "living_with", "children",
        "total_spending", "web_purchases", "catalog_purchases",
        "store_purchases", "deal_purchases", "web_visits", "recency"
    ]
    for field in required_fields:
        if field not in data or data[field] == "":
            return jsonify({"error": f"Missing {field}"}), 400

    income = float(data["income"])
    age = float(data["age"])
    children = float(data["children"])
    total_spending = float(data["total_spending"])
    web_purchases = float(data["web_purchases"])
    catalog_purchases = float(data["catalog_purchases"])
    store_purchases = float(data["store_purchases"])
    deal_purchases = float(data["deal_purchases"])
    web_visits = float(data["web_visits"])
    recency = float(data["recency"])
    education = data["education"]
    living_with = data["living_with"]

    nums = [
        income, age, children, total_spending, web_purchases,
        catalog_purchases, store_purchases, deal_purchases, web_visits, recency
    ]
    if any(n < 0 for n in nums):
        return jsonify({"error": "Numbers cannot be negative"}), 400

    row = medians.copy()
    row["Income"] = income
    row["Age"] = age
    row["Total_Children"] = children
    row["Total_Spending"] = total_spending
    row["NumWebPurchases"] = web_purchases
    row["NumCatalogPurchases"] = catalog_purchases
    row["NumStorePurchases"] = store_purchases
    row["NumDealsPurchases"] = deal_purchases
    row["NumWebVisitsMonth"] = web_visits
    row["Recency"] = recency

    num_df = pd.DataFrame([row])
    cat_df = pd.DataFrame([{"Education": education, "Living_With": living_with}])
    enc_cols = encoder.transform(cat_df)
    enc_df = pd.DataFrame(enc_cols.toarray(), columns=encoder.get_feature_names_out(["Education", "Living_With"]))

    full_df = pd.concat([num_df, enc_df], axis=1)[columns]

    X_scaled = scaler.transform(full_df)
    X_pca = pca.transform(X_scaled)
    cluster = int(model.predict(X_pca)[0])
    segment = cluster_names[cluster]

    if recency > 75:
        at_risk = "Yes - Send a win-back offer"
    else:
        at_risk = "No"

    if web_visits >= 6 and web_purchases <= 2:
        problem = "High web visits with low purchases - Send cart reminders"
    else:
        problem = "No major problem"

    channels = {
        "Web": web_purchases,
        "Catalog": catalog_purchases,
        "Store": store_purchases
    }
    best_channel = max(channels, key=channels.get)

    income_note = "above median" if income >= medians["Income"] else "below median"
    spending_note = "above median" if total_spending >= medians["Total_Spending"] else "below median"
    why = f"Income is {income_note}, spending is {spending_note}, living with {living_with}"

    return jsonify({
        "segment": segment,
        "why": why,
        "at_risk": at_risk,
        "problem": problem,
        "best_channel": best_channel,
        "suggestion": suggestions[segment],
        "festival_offer": festival_offers[segment]
    })

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"error": "Please select a CSV file."}), 400

    try:
        df = pd.read_csv(file)
    except Exception:
        return jsonify({"error": "Could not read CSV file."}), 400

    if df.empty:
        return jsonify({"error": "CSV file is empty."}), 400

    required_csv_cols = [
        "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome",
        "Teenhome", "Dt_Customer", "Recency", "MntWines", "MntFruits",
        "MntMeatProducts", "MntFishProducts", "MntSweetProducts",
        "MntGoldProds", "NumDealsPurchases", "NumWebPurchases",
        "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
        "Complain", "Response"
    ]
    missing_cols = [col for col in required_csv_cols if col not in df.columns]
    if missing_cols:
        return jsonify({"error": "Missing columns: " + ", ".join(missing_cols)}), 400

    education_map = {
        "Basic": "Undergraduate",
        "2n Cycle": "Undergraduate",
        "Graduation": "Graduate",
        "Master": "Postgraduate",
        "PhD": "Postgraduate"
    }
    marital_map = {
        "Married": "Partner",
        "Together": "Partner",
        "Single": "Alone",
        "Divorced": "Alone",
        "Widow": "Alone",
        "Alone": "Alone",
        "Absurd": "Alone",
        "YOLO": "Alone"
    }

    if df["Education"].isnull().any() or not df["Education"].isin(education_map.keys()).all():
        return jsonify({"error": "Invalid Education values. Allowed: Basic, 2n Cycle, Graduation, Master, PhD"}), 400

    if df["Marital_Status"].isnull().any() or not df["Marital_Status"].isin(marital_map.keys()).all():
        return jsonify({"error": "Invalid Marital_Status values. Allowed: Married, Together, Single, Divorced, Widow, Absurd, YOLO"}), 400

    if df["Dt_Customer"].isnull().any():
        return jsonify({"error": "Missing Dt_Customer values. Use DD-MM-YYYY"}), 400

    try:
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")
    except Exception:
        return jsonify({"error": "Invalid Dt_Customer format. Use DD-MM-YYYY"}), 400

    income_non_null = df["Income"].dropna()
    income_parsed = pd.to_numeric(income_non_null, errors="coerce")
    if income_parsed.isnull().any() or (income_parsed < 0).any():
        return jsonify({"error": "Invalid Income values. Must be non-negative numbers."}), 400
    df["Income"] = pd.to_numeric(df["Income"], errors="coerce").fillna(medians["Income"])

    numeric_cols = [
        "Year_Birth", "Kidhome", "Teenhome", "Recency", "MntWines", "MntFruits",
        "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds",
        "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases",
        "NumStorePurchases", "NumWebVisitsMonth", "Complain", "Response"
    ]
    for col in numeric_cols:
        parsed = pd.to_numeric(df[col], errors="coerce")
        if parsed.isnull().any() or (parsed < 0).any():
            return jsonify({"error": f"Invalid or negative values in {col}."}), 400
        df[col] = parsed

    if (df["Year_Birth"] > 2026).any():
        return jsonify({"error": "Year_Birth cannot be greater than 2026."}), 400

    df["Age"] = 2026 - df["Year_Birth"]
    df["Customer_Tenure_Days"] = (reference_date - df["Dt_Customer"]).dt.days
    df["Total_Spending"] = (
        df["MntWines"]
        + df["MntFruits"]
        + df["MntMeatProducts"]
        + df["MntFishProducts"]
        + df["MntSweetProducts"]
        + df["MntGoldProds"]
    )
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Education"] = df["Education"].replace(education_map)
    df["Living_With"] = df["Marital_Status"].replace(marital_map)

    drop_cols = [
        "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer",
        "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
        "MntSweetProducts", "MntGoldProds"
    ]
    if "ID" in df.columns:
        drop_cols.append("ID")

    df_cleaned = df.drop(columns=drop_cols)

    cat_cols = ["Education", "Living_With"]
    enc_cols = encoder.transform(df_cleaned[cat_cols])
    enc_df = pd.DataFrame(enc_cols.toarray(), columns=encoder.get_feature_names_out(cat_cols), index=df_cleaned.index)
    full_df = pd.concat([df_cleaned.drop(columns=cat_cols), enc_df], axis=1)[columns]

    X_scaled = scaler.transform(full_df)
    X_pca = pca.transform(X_scaled)
    clusters = model.predict(X_pca)

    df_cleaned["Segment"] = [cluster_names[int(c)] for c in clusters]
    total_customers = len(df_cleaned)
    summary = []

    for seg in cluster_names.values():
        seg_df = df_cleaned[df_cleaned["Segment"] == seg]
        count = int(len(seg_df))
        percentage = round((count / total_customers) * 100, 1) if total_customers > 0 else 0.0
        at_risk_count = int((seg_df["Recency"] > 75).sum())
        web_problem_count = int(((seg_df["NumWebVisitsMonth"] >= 6) & (seg_df["NumWebPurchases"] <= 2)).sum())

        if count == 0 or (at_risk_count == 0 and web_problem_count == 0):
            main_problem = "No major problem"
            solution = suggestions[seg]
        elif at_risk_count > web_problem_count:
            main_problem = "Recency above 75 days (at risk)"
            solution = suggestions[seg] + " and send win-back offers"
        else:
            main_problem = "High web visits with low web purchases"
            solution = suggestions[seg] + " and send cart reminders"

        summary.append({
            "segment": seg,
            "count": count,
            "percentage": percentage,
            "at_risk": at_risk_count,
            "web_problem": web_problem_count,
            "main_problem": main_problem,
            "solution": solution
        })

    return jsonify({
        "total_customers": total_customers,
        "summary": summary
    })

if __name__ == "__main__":
    app.run(debug=True)
