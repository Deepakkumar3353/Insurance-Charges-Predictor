# 🏥 Insurance Charges Predictor — End-to-End Project

Predicts annual medical insurance charges using a **Linear Regression** model trained on patient demographics.

---

## 📁 Project Structure

```
insurance_project/
│
├── model/
│   ├── model.pkl          # Trained LinearRegression model
│   ├── scaler.pkl         # StandardScaler (age, bmi, children)
│   └── meta.json          # Feature list, R² score
│
├── backend/
│   └── main.py            # FastAPI REST API
│
├── frontend/
│   └── app.py             # Streamlit UI
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone / copy the project
```bash
cd insurance_project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the App

### Step 1 — Start the FastAPI backend
```bash
uvicorn backend.main:app --reload --port 8000
```

The API will be live at: http://localhost:8000  
Interactive docs: http://localhost:8000/docs

### Step 2 — Start the Streamlit frontend (in a new terminal)
```bash
streamlit run frontend/app.py
```

The UI will open at: http://localhost:8501

---

## 🔌 API Endpoints

| Method | Endpoint      | Description                        |
|--------|---------------|------------------------------------|
| GET    | `/`           | Health check                       |
| GET    | `/health`     | Model status + R² score            |
| GET    | `/model-info` | Algorithm, features, target info   |
| POST   | `/predict`    | Predict insurance charges          |

### POST `/predict` — Request Body
```json
{
  "age": 35,
  "is_female": 0,
  "bmi": 27.5,
  "children": 2,
  "is_smoker": 0,
  "region_southeast": 0
}
```

### POST `/predict` — Response
```json
{
  "predicted_charges": 12450.75,
  "risk_level": "Medium",
  "model_r2": 0.9177,
  "input_summary": { ... }
}
```

---

## 📊 Model Details

| Property        | Value                             |
|-----------------|-----------------------------------|
| Algorithm       | Linear Regression                 |
| R² Score        | ~0.92                             |
| Target variable | `charges` (annual USD)            |
| Features        | age, is_female, bmi, children, is_smoker, region_southeast, bmi_category_Obese |
| Preprocessing   | StandardScaler on age/bmi/children; BMI category feature engineering |

### Risk Levels
| Level     | Annual Charges     |
|-----------|--------------------|
| Low       | < $8,000           |
| Medium    | $8,000 – $20,000   |
| High      | $20,000 – $40,000  |
| Very High | > $40,000          |

---

## 🔄 Retraining the Model

To retrain with your own data:
1. Place your `insurance.csv` in the project root
2. Run your EDA notebook to regenerate `model.pkl`, `scaler.pkl`, and `meta.json`
3. Restart the FastAPI server — it auto-loads from the `model/` directory
