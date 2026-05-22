# 🏠 House Price Prediction Using Linear Regression

## 📌 Project Overview

This project is based on **Machine Learning** and **Data Analytics** concepts.  
The main objective of this project is to predict house prices using the **Linear Regression Algorithm**.

The project includes:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Data Visualization
- Correlation Analysis
- Model Training
- House Price Prediction
- Model Evaluation

# 📂 Dataset Information

Dataset Used:

- Housing.csv

Dataset Features:

- price
- area
- bedrooms
- bathrooms
- stories
- parking
- airconditioning
- furnishingstatus
- prefarea
- basement
- guestroom
- mainroad
- hotwaterheating


# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn


# 📊 Project Workflow

## 1️⃣ Data Loading

The dataset is loaded using Pandas.
`python
df = pd.read_csv("Housing.csv")

2️⃣ Data Cleaning

Performed:

Removed duplicate values

Removed missing values


df.drop_duplicates(inplace=True)
df.dropna(inplace=True)


3️⃣ Exploratory Data Analysis (EDA)

Different graphs were generated to analyze:

Price Distribution

Area vs Price

Bedrooms vs Price

Bathrooms vs Price

Stories vs Price

Parking vs Price

Furnishing Status

Correlation Heatmap



4️⃣ Feature Selection

Features were selected for training the Linear Regression model.

X = df.drop("price", axis=1)
y = df["price"]

5️⃣ Train Test Split

Dataset split into:

Training Data → 80%

Testing Data → 20%


train_test_split()


6️⃣ Linear Regression Model

Model used:

LinearRegression()

The model learns the relationship between house features and price.



7️⃣ Model Evaluation

The following metrics were used:

Mean Absolute Error (MAE)

Mean Squared Error (MSE)

R2 Score




📈 Graphs Generated

The project automatically generates and saves graphs:

Graph Name	File Name

Price Distribution	price_distribution.png
Area vs Price	area_vs_price.png
Bedrooms vs Price	bedrooms_vs_price.png
Bathrooms vs Price	bathrooms_vs_price.png
Stories vs Price	stories_vs_price.png
Parking vs Price	parking_vs_price.png
Furnishing Status	furnishing_status.png
Correlation Heatmap	correlation_heatmap.png
Actual vs Predicted	actual_vs_predicted.png
Residual Distribution	residual_distribution.png
Regression Line	regression_line.png


▶️ How To Run The Project

Step 1

Install required libraries:

pip install pandas numpy matplotlib seaborn scikit-learn


Step 2

Place:

Housing.csv

Python code file


inside the same folder.



Step 3

Run the project:

python filename.py


✅ Final Output

After successful execution:

Graphs will display automatically

PNG graph files will be saved automatically

Model evaluation results will print

House price prediction process completes successfuLLY
