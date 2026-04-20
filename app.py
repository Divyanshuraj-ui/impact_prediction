from flask import Flask, render_template, request

import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("pipe.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    feature1 = int(request.form["Age"])
    feature2 = request.form["Gender"]
    feature3 = request.form["Academic_Level"]
    feature4 = float(request.form["Avg_Daily_Usage_Hours"])
    feature5 = request.form["Most_Used_Platform"]
    feature6 = request.form["Affects_Academic_Performance"]
    feature7 = float(request.form["Sleep_Hours_Per_Night"])
    feature8 = float(request.form["Mental_Health_Score"])

    input_data = pd.DataFrame(
        [
            [
                feature1,
                feature2,
                feature3,
                feature4,
                feature5,
                feature6,
                feature7,
                feature8,
            ]
        ],
        columns=[
            "Age",
            "Gender",
            "Academic_Level",
            "Avg_Daily_Usage_Hours",
            "Most_Used_Platform",
            "Affects_Academic_Performance",
            "Sleep_Hours_Per_Night",
            "Mental_Health_Score",
        ],
    )

    prediction = model.predict(input_data)

    return render_template("index.html", result=prediction[0])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
