import pandas as pd
from django.shortcuts import render
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def train_model():

    data = pd.read_csv("fertility_dataset.csv")

    X = data.drop("Fertility_Status", axis=1)
    y = data["Fertility_Status"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model, encoder


def index(request):

    result = None

    if request.method == "POST":

        age = float(request.POST['age'])
        smoking = int(request.POST['smoking'])
        alcohol = int(request.POST['alcohol'])
        exercise = float(request.POST['exercise'])
        sleep = float(request.POST['sleep'])
        bmi = float(request.POST['bmi'])
        stress = float(request.POST['stress'])
        junk = int(request.POST['junk'])

        model, encoder = train_model()

        input_data = [[
            age, smoking, alcohol,
            exercise, sleep, bmi,
            stress, junk
        ]]

        prediction = model.predict(input_data)

        result = encoder.inverse_transform(prediction)[0]

    return render(request, "index.html", {"result": result})