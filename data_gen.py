"""Generates a SAMPLE (synthetic) online-order dataset so the app runs out of the box.
Replace data/orders.csv with real data (same columns) to analyse real demand."""
import os
import numpy as np
import pandas as pd

# district -> {taluka: (urbanisation 0..1, relative size)}
GEO = {
    "Ahilyanagar": {"Ahilyanagar (Nagar)": (0.85, 3.0), "Rahata": (0.55, 1.6), "Kopargaon": (0.5, 1.4),
                    "Sangamner": (0.5, 1.6), "Shrirampur": (0.55, 1.4), "Rahuri": (0.35, 1.2),
                    "Newasa": (0.25, 1.0), "Shevgaon": (0.2, 0.8), "Pathardi": (0.2, 0.8),
                    "Parner": (0.2, 0.8), "Shrigonda": (0.25, 0.9), "Karjat": (0.2, 0.7),
                    "Jamkhed": (0.15, 0.6), "Akole": (0.1, 0.6)},
    "Pune": {"Haveli": (0.9, 4.0), "Baramati": (0.5, 1.6), "Junnar": (0.3, 1.2),
             "Shirur": (0.4, 1.3), "Indapur": (0.25, 1.0)},
    "Nashik": {"Nashik": (0.9, 3.0), "Sinnar": (0.45, 1.2), "Niphad": (0.35, 1.2),
               "Yevla": (0.3, 1.0), "Malegaon": (0.6, 1.5)},
    "Chhatrapati Sambhajinagar": {"Chhatrapati Sambhajinagar": (0.9, 3.0), "Paithan": (0.3, 1.0),
                                  "Gangapur": (0.3, 1.0), "Kannad": (0.2, 0.8)},
    "Kolhapur": {"Karvir": (0.8, 2.0), "Kagal": (0.35, 1.0), "Hatkanangale": (0.6, 1.6),
                 "Panhala": (0.2, 0.7)},
}

# category, product, brand, price, base popularity, urban affinity (-1 rural .. +1 urban), yearly trend (-1..+1)
P = [
 ("Electronics","Bluetooth Speaker","boAt/JBL type",1499,9,0.2,0.4),
 ("Electronics","Wireless Earbuds","Generic/boAt type",1299,10,0.5,0.3),
 ("Electronics","Smartwatch","Noise/Fire-Boltt type",1999,7,0.6,0.5),
 ("Electronics","Power Bank 10000mAh","Mi/Ambrane type",999,6,0.2,0.0),
 ("Electronics","LED Smart TV 43in","Mi/TCL type",22999,2,0.6,0.1),
 ("Electronics","Trimmer / Grooming Kit","Philips/Mi type",1199,6,0.3,0.1),
 ("Mobiles","Redmi Note series","Xiaomi",16999,10,0.1,0.2),
 ("Mobiles","Samsung Galaxy M series","Samsung",14999,8,0.2,0.0),
 ("Mobiles","Realme Narzo series","Realme",12999,7,-0.2,0.3),
 ("Mobiles","iPhone (any model)","Apple",59999,3,0.9,0.2),
 ("Mobiles","Budget phone under 8k","Lava/Itel",7499,6,-0.8,-0.2),
 ("Mobiles","Phone back cover","Generic",299,12,0.0,0.0),
 ("Fashion (Women)","Printed Kurti","Generic/Libas type",699,12,-0.2,0.3),
 ("Fashion (Women)","Cotton Saree","Generic",899,7,-0.5,0.0),
 ("Fashion (Women)","Palazzo / Leggings","Generic",499,7,0.1,0.0),
 ("Fashion (Women)","Western Dress","Generic",1199,3,0.9,0.2),
 ("Fashion (Men)","Casual Shirt","Generic",799,9,0.2,0.0),
 ("Fashion (Men)","Jeans","Generic",1099,8,0.4,0.0),
 ("Fashion (Men)","Sports Shoes","Campus/Sparx type",1199,9,0.1,0.2),
 ("Fashion (Men)","Kurta Pyjama Set","Generic",1299,4,-0.4,0.1),
 ("Home & Kitchen","Mixer Grinder","Prestige/Butterfly type",2799,5,-0.1,0.0),
 ("Home & Kitchen","Induction Cooktop","Prestige type",2299,4,0.0,0.0),
 ("Home & Kitchen","Bedsheet Set","Generic",699,7,-0.3,0.1),
 ("Home & Kitchen","Water Bottle / Flask","Milton type",499,7,0.2,0.0),
 ("Home & Kitchen","LED Bulbs Pack","Syska type",449,6,-0.6,-0.2),
 ("Beauty & Care","Face Wash / Skincare","Generic",349,9,0.5,0.2),
 ("Beauty & Care","Hair Oil","Generic",299,6,-0.3,0.0),
 ("Beauty & Care","Makeup Kit","Generic",899,4,0.6,0.2),
 ("Agri & Hardware","Mini Sprayer / Garden Tools","Generic",1799,3,-0.9,0.3),
 ("Agri & Hardware","Hand Tools Kit","Generic",1299,4,-0.2,0.0),
 ("Kids & Toys","Remote Control Car","Generic",799,4,0.3,0.0),
 ("Kids & Toys","School Bag","Skybags type",999,5,0.1,0.0),
 ("Books & Stationery","Competitive Exam Books","Generic",499,6,-0.1,0.3),
]
# local quirks: (taluka, product) -> multiplier  (shows the 'hyper-local' insight engine working)
BOOST = {("Rahata","Bluetooth Speaker"):2.6, ("Rahata","Printed Kurti"):2.2, ("Rahata","Redmi Note series"):2.0,
         ("Kopargaon","Cotton Saree"):1.8, ("Sangamner","Mini Sprayer / Garden Tools"):2.0,
         ("Shrirampur","Sports Shoes"):1.8, ("Baramati","Smartwatch"):1.9, ("Malegaon","Printed Kurti"):1.6,
         ("Akole","Budget phone under 8k"):1.7, ("Niphad","Mini Sprayer / Garden Tools"):2.2}
SEASON = np.array([.9,.85,.9,.95,.95,1.0,1.0,1.1,1.1,1.5,1.5,1.0])  # Jan..Dec (festive Oct-Nov)

def generate(seed=42, end="2026-12-15", months=12, orders_per_unit=450):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end)
    start = (end - pd.DateOffset(months=months)).normalize() + pd.Timedelta(days=1)
    days = pd.date_range(start, end)
    mfrac = (days.year - start.year) * 12 + days.month - start.month
    mfrac = mfrac / max(mfrac.max(), 1)
    cat = np.array([p[0] for p in P]); prod = np.array([p[1] for p in P]); brand = np.array([p[2] for p in P])
    price = np.array([p[3] for p in P], float); base = np.array([p[4] for p in P], float)
    aff = np.array([p[5] for p in P]); trend = np.array([p[6] for p in P])
    dseason = SEASON[days.month - 1]
    rows = []
    for dist, tal in GEO.items():
        for t, (urb, size) in tal.items():
            w0 = base * np.exp(aff * (urb - 0.5) * 2.0)
            for i, p in enumerate(prod):
                w0[i] *= BOOST.get((t, p), 1.0)
            # 4 time slices so rising / falling products show real momentum
            n_total = int(orders_per_unit * size * (0.6 + urb))
            day_p = dseason / dseason.sum()
            d_idx = rng.choice(len(days), size=n_total, p=day_p)
            slice_ = (mfrac[d_idx] * 3.999).astype(int)
            prod_idx = np.empty(n_total, int)
            for s in range(4):
                m = slice_ == s
                if not m.any(): continue
                w = w0 * np.clip(1 + trend * (s / 3 - 0.5) * 1.6, 0.2, None)
                prod_idx[m] = rng.choice(len(prod), size=m.sum(), p=w / w.sum())
            qty = rng.choice([1, 1, 1, 2, 3], size=n_total)
            pr = np.round(price[prod_idx] * rng.normal(1, 0.08, n_total).clip(0.7, 1.3))
            cod_p = 0.55 - 0.4 * urb
            pay = np.where(rng.random(n_total) < cod_p, "COD", rng.choice(["UPI", "Card", "Wallet"], n_total, p=[.8, .12, .08]))
            rows.append(pd.DataFrame({
                "order_date": days[d_idx], "district": dist, "taluka": t,
                "category": cat[prod_idx], "product": prod[prod_idx], "brand": brand[prod_idx],
                "price": pr, "quantity": qty, "payment_mode": pay,
                "buyer_id": [f"{t[:3].upper()}{x}" for x in rng.integers(1, int(n_total * 0.6) + 2, n_total)]}))
    df = pd.concat(rows, ignore_index=True).sort_values("order_date").reset_index(drop=True)
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    d = generate(); d.to_csv("data/orders.csv", index=False)
    print(f"Wrote data/orders.csv with {len(d):,} rows")
