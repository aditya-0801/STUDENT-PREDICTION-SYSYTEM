

import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


DATA_FILE = "STUDENT.CSV"
df = pd.read_csv(DATA_FILE)

# Encode categorical columns
le = LabelEncoder()
if 'Internet' in df.columns:
    df['Internet'] = le.fit_transform(df['Internet'])

df['Passed'] = le.fit_transform(df['Passed'])

features = ['StudyHours', 'Attendance', 'PastScore', 'SleepHours']

scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

X = df[features]
y = df['Passed']

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)


# Flask App

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Student  Prediction System </title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background-color: #eef1f5;
        }
        .container {
            width: 420px;
            background: #ffffff;
            padding: 25px 30px;
            margin: 80px auto;
            border-radius: 10px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }
        h2 {
            text-align: center;
            color: #2c3e50;
            margin-bottom: 25px;
        }
        .field {
            margin-bottom: 15px;
        }
        label {
            display: block;
            font-size: 14px;
            margin-bottom: 5px;
            color: #333;
        }
        input {
            width: 100%;
            padding: 9px;
            border-radius: 5px;
            border: 1px solid #bbb;
            font-size: 14px;
        }
        input:focus {
            outline: none;
            border-color: #2d89ef;
        }
        button {
            width: 100%;
            padding: 11px;
            margin-top: 10px;
            background-color: #2d89ef;
            color: #fff;
            border: none;
            border-radius: 5px;
            font-size: 15px;
            cursor: pointer;
        }
        button:hover {
            background-color: #1b5fc1;
        }
        .result {
            margin-top: 18px;
            padding: 10px;
            text-align: center;
            font-size: 17px;
            border-radius: 5px;
        }
        .pass {
            background-color: #e6f4ea;
            color: #1e7e34;
        }
        .fail {
            background-color: #fdecea;
            color: #c82333;
        }
    </style>
</head>
<body>

<div class="container">
    <h2>Student  Prediction system</h2>

    <form method="post">
        <div class="field">
            <label>Study Hours</label>
            <input type="number" step="0.1" name="study_hours" required>
        </div>
        <div class="field">
            <label>Attendance (%)</label>
            <input type="number" step="0.1" name="attendance" required>
        </div>
        <div class="field">
            <label>Past Score</label>
            <input type="number" step="0.1" name="past_score" required>
        </div>
        <div class="field">
            <label>Sleep Hours</label>
            <input type="number" step="0.1" name="sleep_hours" required>
        </div>

        <button type="submit">Predict</button>
    </form>

    {% if result %}
        <div class="result {{ css_class }}">
            {{ result }}
        </div>
    {% endif %}
</div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    css_class = ""

    if request.method == "POST":
        try:
            user_df = pd.DataFrame([{
                'StudyHours': float(request.form['study_hours']),
                'Attendance': float(request.form['attendance']),
                'PastScore': float(request.form['past_score']),
                'SleepHours': float(request.form['sleep_hours'])
            }])

            # Scale input
            user_df[features] = scaler.transform(user_df[features])

            # Prediction & probability
            prediction = model.predict(user_df)[0]
            probability = model.predict_proba(user_df)[0][1] * 100

            if prediction == 1:
                result = f"Pass ({probability:.2f}%)"
                css_class = "pass"
            else:
                result = f"Fail ({100 - probability:.2f}%)"
                css_class = "fail"

        except Exception as e:
            result = f"Error: {e}"
            css_class = "fail"

    return render_template_string(HTML, result=result, css_class=css_class)

if __name__ == "__main__":
    app.run(debug=True)
