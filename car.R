# =========================================================
# 1. Load Libraries
# =========================================================
library(ggplot2)
library(dplyr)
library(car)           # For VIF
library(stats)
library(psych)         # For describe()
library(GGally)        # For correlation plots
library(MASS)          # For stepAIC
library(reshape2)
library(Metrics) # For mse, rmse, mae  


# =========================================================
# 2. Load Dataset
# =========================================================
df <- read.csv("C:/Users/HP/Desktop/Comprehensive_practical/Car Price.csv")

# Check dataset structure
str(df)
summary(df)
describe(df)

# =========================================================
# 3. Convert Categorical Variables to Factors
# =========================================================
df$Make <- as.factor(df$Make)
df$Model <- as.factor(df$Model)
df$Fuel.Type <- as.factor(df$Fuel.Type)
df$Transmission <- as.factor(df$Transmission)

# =========================================================
# 4. Exploratory Data Analysis (EDA)
# =========================================================

# --- 4.1 Histograms for Continuous Variables ---
num_cols <- c("Year", "Engine.Size", "Mileage", "Price")
par(mfrow = c(2, 2))
for (col in num_cols) {
  hist(df[[col]], main = paste("Distribution of", col), xlab = col,
       col = "skyblue", border = "black")
}
par(mfrow = c(1, 1))

# --- 4.2 Scatterplots: Price vs Continuous Variables ---
for (feature in c("Year", "Engine.Size", "Mileage")) {
  ggplot(df, aes_string(x = feature, y = "Price")) +
    geom_point(color = "blue") +
    ggtitle(paste("Price vs", feature)) +
    theme_minimal() -> p
  print(p)
}

# --- 4.3 Boxplots: Price by Categorical Variables ---
cat_cols <- c("Make", "Model", "Fuel.Type", "Transmission")
for (col in cat_cols) {
  ggplot(df, aes_string(x = col, y = "Price")) +
    geom_boxplot(fill = "lightgreen") +
    ggtitle(paste("Price by", col)) +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1)) -> p
  print(p)
}

# =========================================================
# 5. Correlation Analysis
# =========================================================
corr_data <- df[, c("Year", "Engine.Size", "Mileage", "Price")]
corr_matrix <- cor(corr_data, use = "complete.obs")
print(corr_matrix)

# Correlation heatmap
ggcorr(corr_data, label = TRUE, hjust = 0.75, size = 3)

# =========================================================
# 6. Build Full Regression Model
# =========================================================
full_model <- lm(Price ~ Year + Engine.Size + Mileage + Make + Model + Fuel.Type + Transmission, 
                 data = df)

cat("\n=== Full Model Summary ===\n")
summary(full_model)

# =========================================================
# 7. Stepwise Selection (AIC-based)
# =========================================================
step_model <- stepAIC(full_model, direction = "both", trace = TRUE)

cat("\n=== Stepwise Model Summary ===\n")
summary(step_model)

# =========================================================
# 8. Final Model After Stepwise Selection
# =========================================================
# Based on stepAIC, the final model retains only significant variables
final_model <- lm(Price ~ Year + Engine.Size + Mileage, data = df)

cat("\n=== Final Model Summary ===\n")
summary(final_model)

# =========================================================
# 9. Multicollinearity Check (VIF)
# =========================================================
library(car)
vif_values <- vif(final_model)
print("Variance Inflation Factors (VIF):")
print(vif_values)

# =========================================================
# 10. Model Diagnostics
# =========================================================
# Residual diagnostic plots
par(mfrow = c(2, 2))
plot(final_model)
par(mfrow = c(1, 1))

# Shapiro-Wilk Test for Normality of Residuals
shapiro_test <- shapiro.test(resid(final_model))
cat("\nShapiro-Wilk Test:\n")
print(shapiro_test)

# =========================================================
# 11. Model Performance Metrics (Full Dataset)
# =========================================================
cat("\nR-squared:", summary(final_model)$r.squared, "\n")
cat("Adjusted R-squared:", summary(final_model)$adj.r.squared, "\n")
cat("F-statistic p-value:", pf(summary(final_model)$fstatistic[1],
                               summary(final_model)$fstatistic[2],
                               summary(final_model)$fstatistic[3],
                               lower.tail = FALSE), "\n")

# =========================================================
# 12. Predictions (Full Dataset)
# =========================================================
df$Predicted_Price <- predict(final_model)

# Show actual vs predicted
head(df[, c("Price", "Predicted_Price")])

# =========================================================
# 13. Visualization: Actual vs Predicted (Full Dataset)
# =========================================================
ggplot(df, aes(x = Price, y = Predicted_Price)) +
  geom_point(color = "blue", size = 3) +
  geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed") +
  ggtitle("Predicted vs Actual Prices (Full Dataset)") +
  theme_minimal()

# =========================================================
# 14. Train-Test Split
# =========================================================
set.seed(123)  # reproducibility
sample_index <- sample(1:nrow(df), 0.8 * nrow(df))  # 80% train, 20% test
train_data <- df[sample_index, ]
test_data  <- df[-sample_index, ]

# =========================================================
# 15. Train Model on Training Data
# =========================================================
train_model <- lm(Price ~ Year + Engine.Size + Mileage, data = train_data)
summary(train_model)

# =========================================================
# 16. Predictions on Test Data
# =========================================================
test_data$Predicted_Price <- predict(train_model, newdata = test_data)

# Compare actual vs predicted
head(test_data[, c("Price", "Predicted_Price")])

# =========================================================
# 17. Performance Metrics on Test Data
# =========================================================
mse_value  <- mse(test_data$Price, test_data$Predicted_Price)
rmse_value <- rmse(test_data$Price, test_data$Predicted_Price)
mae_value  <- mae(test_data$Price, test_data$Predicted_Price)

# Bias = mean of residuals
bias_value <- mean(test_data$Price - test_data$Predicted_Price)

# Test R²
SSE <- sum((test_data$Price - test_data$Predicted_Price)^2)
SST <- sum((test_data$Price - mean(test_data$Price))^2)
r2_test <- 1 - SSE/SST

cat("\n=== Test Set Performance ===\n")
cat("MSE:", mse_value, "\n")
cat("RMSE:", rmse_value, "\n")
cat("MAE:", mae_value, "\n")
cat("Bias:", bias_value, "\n")
cat("R² (Train):", summary(train_model)$r.squared, "\n")

cat("R² (Test):", r2_test, "\n")

# =========================================================
# 18. Visualization: Actual vs Predicted (Test Set)
# =========================================================
ggplot(test_data, aes(x = Price, y = Predicted_Price)) +
  geom_point(color = "darkblue", size = 3) +
  geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed") +
  ggtitle("Test Set: Predicted vs Actual Prices") +
  theme_minimal()
