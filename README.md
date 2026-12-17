# Local Market Demand Intelligence (offline shop owners)

Pick a **district + taluka** and see what people there buy online: what to stock, what is rising/cooling,
price bands, COD share, and where the product is hottest in the district.

## Run (Windows / Mac / Linux)
```
pip install -r requirements.txt
python data_gen.py        # optional: creates sample data/orders.csv (app does this automatically)
streamlit run app.py
```
Opens at http://localhost:8501

## IMPORTANT: sample data
The bundled data is **synthetic** (to demo the system). To get real insights, upload a CSV with columns:

| column | required | example |
|---|---|---|
| order_date | yes | 2026-11-03 |
| district | yes | Ahilyanagar |
| taluka | yes | Rahata |
| category | yes | Electronics |
| product | yes | Bluetooth Speaker |
| price | yes | 1499 |
| quantity | yes | 1 |
| brand, payment_mode (UPI/COD/...), buyer_id | optional | |

Real sources: a seller-side export from your own online store, marketplace seller reports, or a data
partnership with a courier/logistics firm (delivery PIN code -> taluka). Use only aggregated, consented data.

## Files
- `app.py` UI  |  `analysis.py` all calculations  |  `data_gen.py` sample data
