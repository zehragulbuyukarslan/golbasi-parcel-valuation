# Model Karşılaştırması

Spatial Block CV: 3.0 km bloklar, 5 kat. Metrikler TL/m² ölçeğinde, katlar dışı (OOF) tahminlerle hesaplanmıştır.

| Model | Spatial CV R² | Spatial CV RMSE (TL/m²) | Spatial CV MAE | Spatial CV MAPE (%) | Rastgele CV R² | Rastgele CV RMSE |
|---|---|---|---|---|---|---|
| LightGBM | 0.885 | 2,647 | 1,129 | 15.8 | 0.943 | 1,869 |
| XGBoost | 0.869 | 2,819 | 1,189 | 16.2 | 0.940 | 1,918 |
| Random Forest | 0.834 | 3,177 | 1,457 | 19.5 | 0.921 | 2,193 |
