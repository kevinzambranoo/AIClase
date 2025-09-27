import pickle

import numpy as np
from schemas.diabetes_schemas import PatientData

with open('RFDiabetesv132.pkl','rb') as file:
    model = pickle.load(file)

labels = ["sano","Enfermo"]    

def diabetes_prediction(data: PatientData):

    xin = np.array([
        data.pregnancies,
        data.glucose,
        data.bloodpressure,
        data.skinthickness,
        data.insulin,
        data.bmi,
        data.diabetespedigreefunction,
        data.age
    ]).reshape(1,8)

    prediction = model.predict(xin)

    print("prediccion: ", prediction)

    return labels[prediction[0]]

