🚗 Car Price Modeling 

Goal. Predict car prices with an end-to-end, production-ready data science pipeline and explain the drivers of price. Analysis done in R on a dataset of 1,000 cars.

📦 Pipeline 

Data Ingestion & Cleaning

Loaded 1,000-row dataset; standardized column names; handled missing values and outliers.

Normalized categorical values (e.g., Fuel Type, Transmission), ensured numeric types for Year, Mileage, Engine Size.

Exploratory Data Analysis (EDA)

Summary statistics and distribution checks.

Correlation analysis focused on the target Price and key continuous features.

Feature Engineering

Retained informative numeric features: Year, Mileage, Engine Size.

Assessed incremental value of Make, Model, Fuel Type, Transmission; low additional explanatory power in baseline model.

Modeling

Built a multiple linear regression model.

Used stepwise AIC for feature selection and parsimony.

Validation

Train/test split: 80/20.

Evaluated with R², RMSE, MAE; residual and assumption diagnostics (normality, homoscedasticity, multicollinearity via VIF).

Interpretation & Reporting

Coefficient interpretation in business terms.

Actionable recommendations for buyers and dealers.

Next Steps for Deployment

Package model, add input validation, monitoring plan, and periodic retraining hooks.

📊 Dataset Snapshot

Size: 1,000 rows

Key Variables: Make, Model, Year, Engine Size, Mileage, Fuel Type, Transmission, Price (target)

🔎 Key Insights (Correlations with Price)

Year: r = +0.610 → Newer cars cost more.

Mileage: r = −0.557 → Higher mileage lowers price.

Engine Size: r = +0.384 → Larger engines tend to command higher prices.

Categorical features (Make, Model, Fuel, Transmission) add limited lift after controlling for the three main predictors.

🤖 Final Model (after Stepwise AIC)

Formula (baseline linear regression):
Price = −1,008,000 + 513.7 × Year + 1,939 × Engine Size − 0.0489 × Mileage

Coefficient interpretation:

Year: ~ +$514 per additional model year.

Engine Size: ~ +$1,939 per additional liter.

Mileage: ~ −$0.049 per km (≈ −$489 per 10,000 km).

📈 Performance & Diagnostics

Train R²: ~ 0.84 (explains ~84% of variance)

Test set (20% hold-out):

R²: 0.8495

RMSE: ~ $2,020

MAE: ~ $1,590

Diagnostics: Residuals approximately normal; homoscedastic; low multicollinearity (VIF acceptable).

💼 Business Recommendations

Pricing Strategy: Prioritize Year and Mileage; Engine Size is a secondary price lever.

For Buyers: Best value often in 5–8 year-old cars with moderate mileage.

For Dealers: Stock newer, low-mileage vehicles to maximize margins; Transmission typically adds little value in standard segments.

🚀 Future Work (Model Enhancements)

Transformations: Log-transform Price and Mileage to stabilize variance.

Nonlinearity: Add splines for Year and Mileage; test interaction Year × Mileage.

Benchmarks: Compare with Random Forest and Gradient Boosting baselines.

Categoricals: Revisit Make/Model with target encoding or hierarchical pooling to capture brand/model effects without overfitting.

Robustness: Out-of-time validation; cross-validation; error analysis by segments (brand, age bands, mileage bands).

MLOps: Versioned artifacts, drift monitoring, scheduled retraining, explainability dashboards (e.g., SHAP) for stakeholder trust.

✅ Takeaway

A compact linear model using Year, Mileage, Engine Size delivers strong accuracy (test R² ≈ 0.85) .
