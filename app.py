"""
=========================================================
SecureVault - Banknote Authentication System
=========================================================

Machine Learning Algorithm:
Entropy-Based Decision Tree Classifier

Backend Framework:
Flask

Developer:
M. Yuva Teja
=========================================================
"""

# =======================================================
# IMPORT LIBRARIES
# =======================================================

import os
import pickle

import numpy as np
import pandas as pd

from flask import Flask, render_template, request

from sklearn.tree import DecisionTreeClassifier


# =======================================================
# INITIALIZE FLASK APPLICATION
# =======================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "Decision_Tree_Banknote.pkl"
)


# =======================================================
# LOAD TRAINED MODEL
# =======================================================

try:

    with open(MODEL_PATH, "rb") as file:

        model = pickle.load(file)

    print("========================================")
    print("SecureVault Application Started")
    print("Decision Tree Model Loaded Successfully")
    print("========================================")

except FileNotFoundError:

    raise FileNotFoundError(
        "Decision_Tree_Banknote.pkl not found. "
        "Please place the trained model beside app.py."
    )


# =======================================================
# MODEL FEATURE NAMES
# =======================================================

if hasattr(model, "feature_names_in_"):

    FEATURES = list(model.feature_names_in_)

else:

    FEATURES = [
        "Variance",
        "Skewness",
        "Curtosis",
        "Entropy"
    ]


# =======================================================
# FEATURE DESCRIPTIONS
# =======================================================

FEATURE_DESCRIPTIONS = {

    "Variance": "Wavelet variance of the banknote image.",

    "Skewness": "Asymmetry of the image-value distribution.",

    "Curtosis": "Distribution shape and tail characteristics.",

    "Entropy": "Randomness and complexity of the image."

}


# =======================================================
# HOME PAGE
# =======================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    error = None

    input_values = {}

    prediction_confidence = None

    result_probabilities = []

    if request.method == "POST":

        try:

            # -------------------------------------------
            # RECEIVE INPUT VALUES
            # -------------------------------------------

            values = []

            for feature in FEATURES:

                raw_value = request.form.get(
                    feature,
                    ""
                ).strip()

                if not raw_value:

                    raise ValueError(
                        f"Please enter a value for {feature}."
                    )

                value = float(raw_value)

                if not np.isfinite(value):

                    raise ValueError(
                        f"{feature} must be a valid number."
                    )

                values.append(value)

                input_values[feature] = raw_value


            # -------------------------------------------
            # CREATE INPUT DATAFRAME
            # -------------------------------------------

            input_data = pd.DataFrame(

                [values],

                columns=FEATURES

            )


            # -------------------------------------------
            # PREDICT BANKNOTE CLASS
            # -------------------------------------------

            result = model.predict(
                input_data
            )[0]


            # -------------------------------------------
            # CLASSIFICATION RESULT
            # -------------------------------------------

            if result == 0:

                prediction = {

                    "label": "Genuine Banknote",

                    "status": "genuine",

                    "icon": "✓",

                    "description": (
                        "The model classifies this banknote "
                        "as genuine."
                    )

                }

            elif result == 1:

                prediction = {

                    "label": "Forged Banknote",

                    "status": "forged",

                    "icon": "!",

                    "description": (
                        "The model classifies this banknote "
                        "as forged."
                    )

                }

            else:

                prediction = {

                    "label": str(result),

                    "status": "unknown",

                    "icon": "?",

                    "description": (
                        "The model returned an unexpected "
                        "class label."
                    )

                }


            # -------------------------------------------
            # PREDICTION PROBABILITY
            # -------------------------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                classes = list(model.classes_)

                result_index = classes.index(result)

                prediction_confidence = round(

                    float(
                        probabilities[result_index]
                    ) * 100,

                    2

                )


                # ---------------------------------------
                # ALL CLASS PROBABILITIES
                # ---------------------------------------

                for class_value, probability in zip(

                    classes,

                    probabilities

                ):

                    if class_value == 0:

                        class_name = "Genuine"

                    elif class_value == 1:

                        class_name = "Forged"

                    else:

                        class_name = str(class_value)


                    result_probabilities.append({

                        "name": class_name,

                        "value": round(
                            float(probability) * 100,
                            2
                        )

                    })


        except ValueError as e:

            error = str(e)

        except Exception as e:

            print("Prediction Error:", e)

            error = (
                "Something went wrong while processing "
                "the prediction."
            )


    # ===================================================
    # RENDER HTML TEMPLATE
    # ===================================================

    return render_template(

        "index.html",

        features=FEATURES,

        descriptions=FEATURE_DESCRIPTIONS,

        prediction=prediction,

        prediction_confidence=prediction_confidence,

        result_probabilities=result_probabilities,

        input_values=input_values,

        error=error

    )


# =======================================================
# APPLICATION ENTRY POINT
# =======================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )