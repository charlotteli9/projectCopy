File structure: 

Data: Contains processed data in the "processed" folder, and raw data in the "raw" folder, scripts for scraping the data from the web are in the "scraping_scripts" folder. Scripts for processing the data are in the "processing" folder. EDA.ipynb contains our EDA analysis. 

Model: Contains scripts for our model training, DecisionTree contains the decision tree, LinearRegression contains the linear regression, LogisticRegression contains the logistic regression. 

Dash: Dashboard Code, and a notebook that allows the user to run our models, make predictions. 

Prediction outputs: 
- Decision Tree: decision_checkpoints, decision_plots
- Logistic Regression: logistic_checkpoints, logistic_plots 
- Linear Regression: regression_checkpoints, regression_plots