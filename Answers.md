## Comparison of Logistic Regression vs Random Forest

We used two supervised learning models for wine quality classification: Logistic Regression (scratch implementation) and a Random Forest Classifier (using scikit learn). Logistic Regression is a linear model that works well when the relationship between input features and the output label is approximately linear. It was easy to interpret since feature weights directly indicated positive or negative influence on wine quality. However, its accuracy was not too good (around 70%), and it struggled to capture complex, non-linear feature interactions.

Random Forest, on the other hand, is an ensemble method that combines multiple decision trees. Each tree learns different patterns, and their aggregated predictions reduce overfitting and improve generalization. The Random Forest achieved higher accuracy (around 85%) and AUC than Logistic Regression. It also provided a natural measure of feature importance, highlighting which chemical properties of the wine (such as alcohol, volatile acidity, and sulphates) most strongly influenced quality.

In conclusion, while Logistic Regression offered interpretability and simplicity, the Random Forest produced better predictive performance on both training and testing sets because it captured non-linear relationships in the data.

## Relevant Features in Judging Wine Quality

Both Logistic Regression and Random Forest models allow us to evaluate which features are more relevant in predicting wine quality.

Logistic Regression assigns weights to each feature. A positive weight indicates the feature increases the likelihood of a wine being classified as “good,” while a negative weight suggests the opposite. From the logistic regression results, features such as alcohol and sulphates had large positive weights, while volatile acidity showed a strong negative weight.

Random Forest provides feature importance scores, which quantify how much each feature reduces classification error across all decision trees. According to the Random Forest model, the top features influencing wine quality were alcohol, volatile acidity, sulphates, and density. Alcohol consistently ranked as the most important feature, which aligns with domain knowledge, higher alcohol wines are often rated higher in quality.

The most relevant features for judging wine quality are alcohol, sulphates, and volatile acidity, with alcohol being the strongest predictor. Density and citric acid also contribute meaningfully, but to a lesser extent. These results are consistent with wine chemistry literature, validating our models’ outputs.

## Fake Data and Bad Performance

To test the model, we generated fake data points by filling real data with random noise and injecting unrealistic values.

- Adding wines with extreme alcohol values (near 0% or >20%) that don't exist in the real dataset.
- Randomly shuffling feature values across samples, breaking the natural correlations (e.g., mismatching pH with density).
- Introducing uniformly random noise across all features, essentially generating “nonsense wines”

When we retrained both models with these synthetic points included in both training and testing sets, performance significantly declined.

Why performance declined:
The synthetic data distorted the feature distributions, making it harder for models to learn real-world relationships. Random Forest was especially sensitive to nonsense samples because its splits rely on meaningful thresholds, noise reduced the pureness of splits. Logistic Regression weights were pulled toward noisy patterns, lowering test accuracy. As a result, both models showed lower accuracy and ROC-AUC compared to training only on the clean dataset. This demonstrates how sensitive supervised learning is to data quality: adding unrealistic or noisy points makes it harder for the models to generalize.
