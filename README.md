File structure: 

Data: Contains processed data in the "processed" folder, and raw data in the "raw" folder, scripts for scraping the data from the web are in the "scraping_scripts" folder. Scripts for processing the data are in the "processing" folder. EDA.ipynb contains our EDA analysis. 

Model: Contains scripts for our model training, DecisionTree contains the decision tree, LinearRegression contains the linear regression, LogisticRegression contains the logistic regression. 

Dash: Dashboard Code, and a notebook that allows the user to run our models, make predictions. 

Prediction outputs: 
- Decision Tree: decision_checkpoints, decision_plots
- Logistic Regression: logistic_checkpoints, logistic_plots 
- Linear Regression: regression_checkpoints, regression_plots

Course Topics Applied:
- Polars: Data pre-processing
- DuckDB SQL: Data pre-processing
- Record Linking: Merging the Polymarket pricing data to the most recent forecast data
- Unsupervised Learning: PCA in the EDA
- Supervised Learning: Random Forest, Logistic Regression, Pytorch NN
- Joins: Merging Polymarket/weather data, snapping Polymarket price history to 15 minute grid
- Hyperparameter tuning: brute-force used in all models

Concepts with Justifications: 
- Ensemble Models: 
  - Random Forest Model
- Why: Reduce overfitting/improve generalization in comparison to a single decision tree
  - Hyperparameter Tuning:
- Brute-force over reasonable values (as discussed in class)
  - Why: Initial models performed poorly. Retraining on new parameters was fast and inexpensive. With better parameters, performance improve drastically
- Visualization Packages:
    - Plotly used in the Dashboard code in order to create the graphs, because it is an efficient method to plot and visualize data, and provides flexibility in the types of graphs that we can visualize.
 
Contributions:
Charlotte: Dashboard and EDA
Ben: Models, Data extraction/processing

Citation of AI usage: We used Claude to help with code drafting and improving readability (comments). We discussed usage with Professor Ives at office hours. He said it was okay, as long as our analysis was on our own.

