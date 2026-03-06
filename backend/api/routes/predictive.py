from flask import Flask, jsonify, request
import joblib

app = Flask(__name__)

# Load the models
battery_model = joblib.load('models/battery_failure_model.pkl')
brake_model = joblib.load('models/brake_wear_model.pkl')
engine_model = joblib.load('models/engine_overheat_model.pkl')
fuel_injector_model = joblib.load('models/fuel_injector_model.pkl')

@app.route('/api/predict/battery_failure', methods=['POST'])
def predict_battery_failure():
    data = request.get_json()
    prediction = battery_model.predict([data['features']])
    return jsonify({'prediction': prediction.tolist()})

@app.route('/api/predict/brake_wear', methods=['POST'])
def predict_brake_wear():
    data = request.get_json()
    prediction = brake_model.predict([data['features']])
    return jsonify({'prediction': prediction.tolist()})

@app.route('/api/predict/engine_overheat', methods=['POST'])
def predict_engine_overheat():
    data = request.get_json()
    prediction = engine_model.predict([data['features']])
    return jsonify({'prediction': prediction.tolist()})

@app.route('/api/predict/fuel_injector', methods=['POST'])
def predict_fuel_injector():
    data = request.get_json()
    prediction = fuel_injector_model.predict([data['features']])
    return jsonify({'prediction': prediction.tolist()})

if __name__ == '__main__':
    app.run(debug=True)