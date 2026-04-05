# 🚗 CarPrice — Used Car Price Predictor

A clean, full-stack mini project that wraps your `car_prediction.ipynb` into a
polished web app with a Flask API and a dark-themed UI.

---

## Project Structure

```
car_price_predictor/
│
├── train_model.py          ← Run once to train & save the model
├── app.py                  ← Flask backend (API + serves HTML)
├── requirements.txt
│
├── templates/
│   └── index.html          ← Frontend UI
│
├── cardekho_imputated.csv  ← ⬅ place your dataset here
│
│   (generated after running train_model.py)
├── model.pkl
├── preprocessor.pkl
├── label_encoder.pkl
└── model_classes.pkl
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your dataset
Copy `cardekho_imputated.csv` into the `car_price_predictor/` folder.

### 3. Train the model (one-time)
```bash
python train_model.py
```
This saves `model.pkl`, `preprocessor.pkl`, `label_encoder.pkl`, `model_classes.pkl`.

### 4. Launch the app
```bash
python app.py
```
Open your browser at **http://localhost:5000**

---

## Model Details

| Model | Test R² | Test MAE |
|-------|---------|----------|
| Random Forest (best params) | **0.94** | ~₹98K |
| K-Nearest Neighbours        | 0.91     | ~₹117K |

Best params used (from your notebook's RandomizedSearchCV):
- `n_estimators = 1000`
- `max_features = 7`
- `min_samples_split = 2`
- `max_depth = None`

---

## API

`POST /predict`  
Content-Type: `application/json`

```json
{
  "model": "Swift",
  "vehicle_age": 5,
  "km_driven": 45000,
  "seller_type": "Individual",
  "fuel_type": "Petrol",
  "transmission_type": "Manual",
  "mileage": 21.5,
  "engine": 1197,
  "max_power": 82.0,
  "seats": 5
}
```

Response:
```json
{ "success": true, "price": 485000.0 }
```