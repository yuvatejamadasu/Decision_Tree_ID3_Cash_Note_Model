# 🔐 SecureVault | Banknote Authentication System

### A Machine Learning Binary Classification Project Using Decision Tree and Entropy

<p align="center">
  <strong>Intelligent Currency Security</strong>
</p>

---

## 📌 Project Overview

**SecureVault – Banknote Authentication System** is a Machine Learning project developed to identify whether a banknote is genuine or forged based on numerical features extracted from banknote images.

The project implements an entropy-based Decision Tree classification model using Python and Scikit-learn.

The model analyzes four numerical features:

* Variance
* Skewness
* Curtosis
* Entropy

These features are extracted from banknote images using image-processing techniques.

The trained Decision Tree model classifies a banknote into one of two categories:

* Genuine Banknote
* Forged Banknote

The project integrates Machine Learning with a Flask-based web application to provide an interactive interface for banknote classification.

The application includes:

* Decision Tree classification using entropy.
* Machine Learning model development using Python.
* Dataset preprocessing and feature selection.
* Training and testing data separation.
* Model evaluation using classification metrics.
* Model serialization using Pickle.
* Flask-based web application.
* Interactive HTML, CSS, and JavaScript frontend.
* Four numerical input fields for banknote analysis.
* Real-time model-based predictions.
* Prediction result visualization.
* Responsive and professional user interface.

The application accepts four numerical banknote features from the user, processes the input through the trained Decision Tree model, and displays the predicted banknote classification.

This project demonstrates the complete Machine Learning workflow, from dataset preprocessing and model development to model deployment using Flask.

---

## 🎯 Project Objectives

The main objectives of this project are:

1. Understand the Decision Tree classification algorithm.
2. Understand entropy and information gain.
3. Implement entropy-based Decision Tree classification.
4. Perform data preprocessing using Pandas.
5. Separate independent and dependent variables.
6. Train and test a Machine Learning model.
7. Evaluate the model using classification metrics.
8. Save and load the trained model using Pickle.
9. Develop a web application using Flask.
10. Integrate a Machine Learning model with an HTML frontend.
11. Accept user input through a web interface.
12. Generate predictions using the trained model.
13. Display banknote authentication results.
14. Understand the complete Machine Learning deployment workflow.

---

## 📸 Application Screenshots

The following screenshots demonstrate the working SecureVault Banknote Authentication application.

These screenshots are stored in the `output_Screenshots` folder and are displayed directly in this README.

### 1. Application Homepage

The homepage introduces the SecureVault Banknote Authentication System.

The interface uses a modern dark-themed design with green and teal highlights to represent security, authentication, and intelligent currency analysis.

The homepage provides an overview of the application and introduces the banknote classification functionality.

<p align="center">
  <img src="output_Screenshots/Homepage.png" alt="SecureVault Banknote Authentication Homepage" width="900">
</p>

<p align="center">
  <em>Figure 1: SecureVault Banknote Authentication System homepage.</em>
</p>

---

### 2. Banknote Input Fields

The application provides four numerical input fields for entering banknote characteristics.

The input fields include:

* Variance
* Skewness
* Curtosis
* Entropy

Users can enter numerical values extracted from a banknote image.

<p align="center">
  <img src="output_Screenshots/input_fields.png" alt="Banknote Authentication Input Fields" width="900">
</p>

<p align="center">
  <em>Figure 2: Input form containing the four banknote features.</em>
</p>

---

### 3. User Input Interface

This screenshot demonstrates how users enter banknote feature values into the application.

The interface provides a structured input form with numerical fields and an Analyze Banknote button.

The submitted values are passed to the Flask backend for classification.

<p align="center">
  <img src="output_Screenshots/user_enter_fields.png" alt="User Entering Banknote Features" width="900">
</p>

<p align="center">
  <em>Figure 3: User entering numerical banknote feature values.</em>
</p>

---

### 4. Prediction Result

After submitting the input values, the Flask backend passes the features to the trained Decision Tree model.

The application displays the predicted banknote classification.

The result can be:

* Genuine Banknote
* Forged Banknote

The interface also displays the model's estimated prediction probability when supported by the backend implementation.

<p align="center">
  <img src="output_Screenshots/prediction.png" alt="Banknote Authentication Prediction Result" width="900">
</p>

<p align="center">
  <em>Figure 4: Banknote authentication result generated by the trained model.</em>
</p>

---

## 🧠 Machine Learning Algorithm

### Decision Tree Classification

A Decision Tree is a supervised Machine Learning algorithm used for classification and regression problems.

It represents the decision-making process in the form of a tree structure.

The tree contains:

* Root Node
* Internal Nodes
* Branches
* Leaf Nodes

The model learns decision rules from the training dataset.

Each internal node represents a condition based on an input feature.

Each branch represents the outcome of a decision.

Each leaf node represents the predicted class.

In this project, the Decision Tree model classifies banknotes based on four numerical features.

### Decision Tree Structure

```mermaid
flowchart TD
    A[Banknote Features] --> B[Root Node]
    B --> C[Variance Condition]
    C --> D[Skewness Condition]
    D --> E[Curtosis Condition]
    E --> F[Entropy Condition]
    F --> G[Genuine Banknote]
    F --> H[Forged Banknote]
```

The actual tree structure is learned automatically during training. The diagram above is a conceptual representation of the classification process.

---

### Entropy

Entropy is a measure of uncertainty or impurity in a dataset.

In Machine Learning, entropy is used to determine how mixed the classes are in a dataset.

For a binary classification problem, entropy is calculated as:

$$
H(S)=-p_0\log_2(p_0)-p_1\log_2(p_1)
$$

Where:

* \(H(S)\) represents the entropy of the dataset.
* \(p_0\) represents the proportion of genuine banknotes.
* \(p_1\) represents the proportion of forged banknotes.

#### Entropy Interpretation

| Dataset Distribution                     |         Entropy |
| ---------------------------------------- | --------------: |
| All observations belong to one class     |               0 |
| Equal distribution between two classes   |               1 |
| Unequal distribution between two classes | Between 0 and 1 |

A dataset with entropy equal to zero contains only one class.

A dataset with entropy equal to one contains an equal distribution of two classes.

The Decision Tree algorithm attempts to reduce uncertainty when selecting the best feature for splitting the dataset.

---

### Information Gain

Information Gain measures the reduction in entropy after splitting a dataset using a particular feature.

It is calculated as:

$$
IG(S,A)=H(S)-H(S|A)
$$

Where:

* \(IG(S,A)\) represents the information gain.
* \(H(S)\) represents the entropy before splitting.
* \(H(S|A)\) represents the weighted entropy after splitting using feature \(A\).

The feature with the highest information gain provides the greatest reduction in uncertainty.

The Decision Tree uses this information to identify suitable splitting conditions.

### Entropy-Based Decision Tree in Scikit-learn

The model is created using:

```python
from sklearn.tree import DecisionTreeClassifier

reg = DecisionTreeClassifier(
    criterion="entropy"
)
```

The `criterion="entropy"` parameter specifies entropy as the criterion for evaluating splits.

Scikit-learn's Decision Tree implementation is based on the CART framework, with entropy available as a splitting criterion. Therefore, this project is an entropy-based Decision Tree implementation inspired by the ID3 approach rather than a literal implementation of the original ID3 algorithm.

---

## 📊 Dataset Information

### Banknote Authentication Dataset

This project uses the Banknote Authentication dataset.

The dataset contains numerical features extracted from images of genuine and forged banknotes.

The features are obtained using a Wavelet Transform-based image-processing technique.

Each observation represents a banknote image.

The dataset is used to train a Machine Learning model that learns the relationship between banknote characteristics and their authentication class.

### Dataset Overview

| Attribute            | Description                     |
| -------------------- | ------------------------------- |
| Dataset Name         | Banknote Authentication Dataset |
| Dataset File         | `cash_note_fake_real.csv`       |
| Problem Type         | Binary Classification           |
| Input Features       | 4                               |
| Target Variable      | Class                           |
| Number of Classes    | 2                               |
| Algorithm            | Decision Tree                   |
| Splitting Criterion  | Entropy                         |
| Library              | Scikit-learn                    |
| Programming Language | Python                          |

The standard UCI Banknote Authentication dataset contains 1,372 observations. The actual number of observations used by this project depends on the contents of the local CSV file.

---

### Dataset Features

The dataset contains four independent variables.

#### 1. Variance

Variance represents the variance of the Wavelet-transformed image.

It measures how much the image values differ from their mean.

Higher or lower variance values can help distinguish genuine and forged banknotes.

#### 2. Skewness

Skewness represents the asymmetry of the Wavelet-transformed image-value distribution.

It helps describe the shape of the image-value distribution.

#### 3. Curtosis

Curtosis represents the kurtosis of the Wavelet-transformed image.

It describes the shape and tail characteristics of the image-value distribution.

The dataset commonly uses the spelling `curtosis` in its feature name.

#### 4. Entropy

Entropy represents the entropy of the image.

It measures the randomness or complexity of the image-value distribution.

---

### Independent and Dependent Variables

The dataset contains four independent variables and one dependent variable.

#### Independent Variables

The independent variables are stored in the capital variable `X`.

```python
X = df.iloc[:, :-1]
```

The independent columns are:

| Column | Feature  |
| ------ | -------- |
| 1      | Variance |
| 2      | Skewness |
| 3      | Curtosis |
| 4      | Entropy  |

These features are used by the model to predict whether a banknote is genuine or forged.

#### Dependent Variable

The dependent variable is stored in the variable `y`.

```python
y = df.iloc[:, -1]
```

The dependent column is:

| Column | Description                            |
| ------ | -------------------------------------- |
| Class  | Banknote authentication classification |

The `Class` column represents the target value that the model attempts to predict.

The standard dataset uses the following class encoding:

| Encoded Value | Classification   |
| ------------- | ---------------- |
| 0             | Genuine Banknote |
| 1             | Forged Banknote  |

The mapping should be verified against the class definitions used by the dataset.

---

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is used to understand the dataset before training the Machine Learning model.

EDA helps identify:

* Dataset structure.
* Number of observations and features.
* Data types.
* Missing values.
* Statistical distribution of numerical features.
* Relationships between input features.
* Distribution of genuine and forged banknotes.
* Potential outliers.

### 1. Dataset Inspection

The dataset is loaded using Pandas.

```python
import pandas as pd

df = pd.read_csv("cash_note_fake_real.csv")

print(df.head())

print(df.shape)

print(df.info())

print(df.describe())
```

These operations help understand the dataset structure and numerical characteristics.

### 2. Checking Dataset Columns

```python
print(df.columns)
```

The dataset contains four independent variables and one dependent variable.

### 3. Checking Missing Values

```python
print(df.isnull().sum())
```

This operation identifies missing values in each dataset column.

### 4. Checking Class Distribution

```python
print(df["Class"].value_counts())
```

This helps determine the number of genuine and forged banknotes.

### 5. Feature and Target Separation

```python
X = df.iloc[:, :-1]

y = df.iloc[:, -1]
```

The independent variables are stored in `X`.

The dependent variable is stored in `y`.

### 6. Training and Testing Data

The dataset is divided into training and testing datasets.

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The training dataset is used to train the model.

The testing dataset is used to evaluate the model's performance on unseen observations.

The `test_size=0.2` parameter allocates 20% of the observations to testing and 80% to training.

The `random_state=42` parameter makes the split reproducible.

---

## 📊 EDA Diagrams

The following diagrams represent the conceptual structure of the dataset.

### 1. Banknote Authentication Features

```mermaid
flowchart TD
    A[Banknote Authentication Dataset]

    A --> B[Variance]
    A --> C[Skewness]
    A --> D[Curtosis]
    A --> E[Entropy]

    B --> F[Decision Tree Classifier]
    C --> F
    D --> F
    E --> F

    F --> G[Genuine Banknote]
    F --> H[Forged Banknote]
```

### 2. Binary Classification

```mermaid
flowchart LR
    A[Banknote Image Features] --> B[Trained Decision Tree Model]

    B --> C{Predicted Class}

    C --> D[Class 0: Genuine]
    C --> E[Class 1: Forged]
```

### 3. Feature and Target Relationship

```mermaid
flowchart TD
    A[Independent Variables]

    A --> B[Variance]
    A --> C[Skewness]
    A --> D[Curtosis]
    A --> E[Entropy]

    B --> F[Entropy-Based Decision Tree]
    C --> F
    D --> F
    E --> F

    F --> G[Dependent Variable: Class]
```

---

## ⚙️ Machine Learning Workflow

The complete Machine Learning workflow is represented below.

```mermaid
flowchart TD
    A[Banknote Authentication Dataset] --> B[Data Inspection]

    B --> C[Data Preprocessing]

    C --> D[Feature and Target Separation]

    D --> E[Training and Testing Split]

    E --> F[Decision Tree Classifier]

    F --> G[Entropy-Based Model Training]

    G --> H[Model Evaluation]

    H --> I[Save Model Using Pickle]

    I --> J[Load Model in Flask]

    J --> K[HTML Input Form]

    K --> L[Enter Four Banknote Features]

    L --> M[Generate Prediction]

    M --> N[Display Authentication Result]
```

### Workflow Explanation

1. Load the Banknote Authentication dataset.
2. Inspect the dataset structure.
3. Check the dataset for missing values.
4. Separate independent and dependent variables.
5. Split the dataset into training and testing data.
6. Create the Decision Tree classifier.
7. Specify entropy as the splitting criterion.
8. Train the model using the training dataset.
9. Evaluate model performance using classification metrics.
10. Save the trained model using Pickle.
11. Load the model into the Flask application.
12. Accept four numerical banknote features.
13. Generate the prediction.
14. Display the predicted banknote classification.

---

## 📈 Model Evaluation

The Decision Tree model is evaluated using the following metrics.

### 1. Confusion Matrix

A confusion matrix compares the actual classifications with the predicted classifications.

For this binary classification project, the confusion matrix contains two rows and two columns.

The class order is:

| Encoded Value | Classification   |
| ------------- | ---------------- |
| 0             | Genuine Banknote |
| 1             | Forged Banknote  |

The confusion matrix is represented as:

|                | Predicted Genuine | Predicted Forged |
| -------------- | ----------------- | ---------------- |
| Actual Genuine | True Negative     | False Positive   |
| Actual Forged  | False Negative    | True Positive    |

The exact terminology depends on which class is selected as the positive class. In the conventional interpretation above, forged banknotes are treated as the positive class.

A confusion matrix helps identify correctly and incorrectly classified banknotes.

Python implementation:

```python
from sklearn.metrics import confusion_matrix

print(
    confusion_matrix(
        y_test,
        test_prediction_values
    )
)
```

### 2. Accuracy Score

Accuracy measures the percentage of correctly classified observations.

$$
Accuracy =
\frac{Correct\ Predictions}
{Total\ Predictions}
$$

Python implementation:

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(
    y_test,
    test_prediction_values
)

print(accuracy)
```

### 3. Classification Report

The classification report provides the following metrics:

* Precision
* Recall
* F1-score
* Support

Python implementation:

```python
from sklearn.metrics import classification_report

print(
    classification_report(
        y_test,
        test_prediction_values
    )
)
```

These metrics help evaluate the performance of the trained model for both genuine and forged banknotes.

### 4. Precision

Precision measures the proportion of correctly predicted positive observations.

$$
Precision =
\frac{TP}{TP+FP}
$$

A higher precision indicates fewer false-positive predictions.

### 5. Recall

Recall measures the proportion of actual positive observations correctly identified by the model.

$$
Recall =
\frac{TP}{TP+FN}
$$

Recall is particularly important when identifying forged banknotes.

### 6. F1-Score

The F1-score is the harmonic mean of precision and recall.

$$
F1 =
2 \times
\frac{Precision \times Recall}
{Precision + Recall}
$$

It provides a balanced measure of precision and recall.

**Note:** Actual performance values depend on the dataset, preprocessing, model configuration, and train-test split. No fixed accuracy value is assumed in this README.

---

## 💾 Model Serialization Using Pickle

After training, the Decision Tree model is saved using Pickle.

Pickle allows the trained model to be stored as a binary file and loaded later without retraining.

### Saving the Model

```python
import pickle

with open(
    "Decision_Tree_Banknote.pkl",
    "wb"
) as f:

    pickle.dump(reg, f)
```

### Loading the Model

```python
with open(
    "Decision_Tree_Banknote.pkl",
    "rb"
) as p:

    model = pickle.load(p)
```

The saved model can be used by the Flask backend to generate predictions.

### Model Prediction

```python
variance = 78.896

skewness = 34.345

curtosis = 32.908

entropy = 908.54

result = model.predict([
    [
        variance,
        skewness,
        curtosis,
        entropy
    ]
])[0]
```

The model returns the predicted class.

```python
if result == 0:

    print("Genuine Banknote")

else:

    print("Forged Banknote")
```

The input values must follow the same feature order used during model training:

1. Variance
2. Skewness
3. Curtosis
4. Entropy

### Important

Pickle files should only be loaded from trusted sources because loading an untrusted Pickle file can execute arbitrary code.

---

## 🌐 Flask Web Application

The project includes a Flask web application that connects the trained Machine Learning model with an HTML frontend.

The application is designed using a professional dark-themed interface.

### Frontend

The frontend is developed using:

* HTML
* CSS
* JavaScript

The interface includes:

* SecureVault branding.
* Banknote Authentication System heading.
* Four numerical input fields.
* Analyze Banknote button.
* Authentication result section.
* Model status indicator.
* Prediction probability display.
* Algorithm information cards.
* Responsive layout.
* Professional dark theme.

The frontend allows users to enter banknote characteristics and submit them for classification.

### Backend

The backend is developed using Flask.

The Flask application performs the following operations:

1. Loads the trained Decision Tree model.
2. Displays the HTML input form.
3. Receives numerical values from the frontend.
4. Validates the input values.
5. Converts the input into the required numerical format.
6. Passes the four features to the trained model.
7. Generates the classification prediction.
8. Calculates the estimated probability when supported by the model.
9. Returns the prediction result to the frontend.

### Prediction Process

```mermaid
sequenceDiagram
    participant U as User
    participant H as HTML Frontend
    participant F as Flask Backend
    participant M as Decision Tree Model

    U->>H: Enter four banknote features

    H->>F: Submit numerical values

    F->>F: Validate input

    F->>M: Pass four features

    M->>F: Return predicted class

    F->>H: Return prediction result

    H->>U: Display authentication result
```

---

## 🖥️ Application Features

### 1. Interactive Input Form

The application provides four numerical input fields:

* Variance
* Skewness
* Curtosis
* Entropy

Users can enter banknote feature values manually.

### 2. Banknote Analysis

The Analyze Banknote button submits the numerical input values to the Flask backend.

The trained Decision Tree model generates the classification result.

### 3. Prediction Generation

The model predicts whether the banknote belongs to the genuine or forged class.

The prediction is generated using the learned decision rules.

### 4. Authentication Result

The application displays the predicted banknote classification.

Possible results:

* Genuine Banknote
* Forged Banknote

### 5. Prediction Probability

The application can display the estimated probability associated with the predicted class.

This probability represents the model's estimated class probability.

It is not the same as the model's overall test accuracy.

A prediction probability of 100% does not guarantee that a banknote is genuine.

### 6. Model Status

The interface displays the model status to indicate that the trained classifier is ready for analysis.

### 7. Professional User Interface

The application uses a modern dark-themed interface designed for a currency authentication system.

The design includes:

* Dark background.
* Teal and green highlights.
* Structured input cards.
* Authentication result panel.
* Responsive layout.
* Clear result indicators.

---

## 📁 Project Structure

The project repository is organized as follows:

```text
Decision_Tree_ID3_Cash_Note_Fake_Real/
│
├── .venv/
│
├── output_Screenshots/
│   ├── Homepage.png
│   ├── input_fields.png
│   ├── prediction.png
│   └── user_enter_fields.png
│
├── templates/
│   └── index.html
│
├── app.py
│
├── main.py
│
├── Decision_Tree_Explanation_ID3_Entropy.py
│
├── cash_note_fake_real.csv
│
├── Decision_Tree_Banknote.pkl
│
├── Logistic_Regression_Multi_Label_Classification_Iris.pkl
│
├── requirements.txt
│
├── Procfile
│
└── README.md
```

### File Descriptions

| File                                       | Description                                                            |
| ------------------------------------------ | ---------------------------------------------------------------------- |
| `app.py`                                   | Flask backend for the web application                                  |
| `main.py`                                  | Decision Tree implementation using the Banknote Authentication dataset |
| `Decision_Tree_Explanation_ID3_Entropy.py` | Decision Tree algorithm explanation and implementation                 |
| `index.html`                               | Frontend interface                                                     |
| `cash_note_fake_real.csv`                  | Dataset used for training and testing                                  |
| `Decision_Tree_Banknote.pkl`               | Serialized Decision Tree model                                         |
| `requirements.txt`                         | Python dependencies                                                    |
| `Procfile`                                 | Deployment start command                                               |
| `output_Screenshots/`                      | Application screenshots                                                |
| `README.md`                                | Project documentation                                                  |

**Note:** The `.venv/` folder is a local virtual environment and generally should not be uploaded to GitHub.

The `Logistic_Regression_Multi_Label_Classification_Iris.pkl` file appears in the project directory, but it is not required for the SecureVault Banknote Authentication application unless it is used by another part of the project.

---

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### Step 2: Navigate to the Project Folder

```bash
cd Decision_Tree_ID3_Cash_Note_Fake_Real
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Flask Application

```bash
python app.py
```

### Step 7: Open the Application

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

The application will display the SecureVault Banknote Authentication interface.

---

## 🛠️ Technologies Used

| Technology   | Purpose                                           |
| ------------ | ------------------------------------------------- |
| Python       | Programming language                              |
| Pandas       | Dataset handling and preprocessing                |
| NumPy        | Numerical operations                              |
| Scikit-learn | Decision Tree classification and model evaluation |
| Flask        | Web application backend                           |
| HTML         | Frontend structure                                |
| CSS          | Frontend styling                                  |
| JavaScript   | Interactive frontend functionality                |
| Pickle       | Model serialization                               |
| Git          | Version control                                   |
| GitHub       | Project repository                                |

---

## 🔮 Future Improvements

The following improvements can be considered in future versions:

* Add more exploratory data analysis visualizations.
* Add feature distribution charts.
* Add a feature correlation heatmap.
* Visualize the trained Decision Tree.
* Compare Decision Tree with other classification algorithms.
* Implement cross-validation.
* Improve model evaluation and validation.
* Add automated input validation.
* Add unit testing for the Flask application.
* Improve frontend accessibility.
* Add a banknote image upload feature.
* Integrate automatic feature extraction from uploaded banknote images.
* Deploy the application to a cloud platform.
* Add model versioning and reproducibility.

---

## 👨‍💻 Developer

**Developed by M. Yuva Teja**

Machine Learning Project

| Attribute           | Details                         |
| ------------------- | ------------------------------- |
| Developer           | M. Yuva Teja                    |
| Algorithm           | Decision Tree                   |
| Splitting Criterion | Entropy                         |
| Problem Type        | Binary Classification           |
| Dataset             | Banknote Authentication Dataset |
| Application         | Banknote Authentication System  |
| Backend             | Flask                           |
| Frontend            | HTML, CSS, JavaScript           |

---

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only.

The predictions generated by this application are based on a Machine Learning model trained using historical banknote image data.

The model's predictions should not be considered a guarantee of banknote authenticity.

The application does not perform physical currency verification.

Actual banknote authentication requires appropriate security checks and verification procedures.

The prediction probability displayed by the application represents the model's estimated probability and does not guarantee the correctness of the prediction.

This application is intended to demonstrate the integration of a Machine Learning classification model with a Flask web application.

---

## ⭐ Support

If you find this project useful for learning Machine Learning, Python, Decision Tree classification, Flask, or web application development, consider giving the repository a star on GitHub.

Thank you for visiting the SecureVault Banknote Authentication System project!

---

<p align="center">
  <strong>SecureVault | Banknote Authentication System</strong>
  <br>
  Developed by M. Yuva Teja
</p>
