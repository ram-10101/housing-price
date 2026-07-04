from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("placement_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    data = pd.DataFrame({
        'CGPA':[float(request.form['cgpa'])],
        'Internships':[int(request.form['internships'])],
        'Projects':[int(request.form['projects'])],
        'Workshops/Certifications':[int(request.form['workshops'])],
        'AptitudeTestScore':[float(request.form['aptitude'])],
        'SoftSkillsRating':[float(request.form['softskills'])],
        'ExtracurricularActivities':[int(request.form['extra'])],
        'PlacementTraining':[int(request.form['training'])],
        'SSC_Marks':[float(request.form['ssc'])],
        'HSC_Marks':[float(request.form['hsc'])]
    })

    prediction = model.predict(data)

    result = "PLACED 🎉" if prediction[0] == 1 else "NOT PLACED"

    return render_template(
        'index.html',
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)