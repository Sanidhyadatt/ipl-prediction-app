import os
import sys
import json
from flask import Flask, request, jsonify, render_template

# Make sure current folder is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from prediction_pipeline import PredictionPipeline

app = Flask(__name__)

# Initialize pipeline as None, loaded lazily or in before_first_request
pipeline = None

def get_pipeline():
    global pipeline
    if pipeline is None:
        # Check if model exists, if not, train it programmatically
        model_path = os.path.join('model', 'best_model.pkl')
        if not os.path.exists(model_path):
            print("Model files not found. Triggering training...")
            try:
                import train_model
                train_model.ensure_directories()
                train_model.generate_synthetic_data()
                df, teams, cities = train_model.load_and_preprocess()
                train_model.train_and_select_best(df, teams, cities)
            except Exception as e:
                print(f"Error training model on startup: {e}")
                
        pipeline = PredictionPipeline()
    return pipeline

@app.route('/')
def home():
    # Load metadata for teams and cities list
    try:
        with open(os.path.join('model', 'model_metadata.json'), 'r') as f:
            metadata = json.load(f)
        teams = metadata.get('teams', [])
        cities = metadata.get('cities', [])
    except Exception:
        # Fallback teams and cities if model is not trained yet
        teams = [
            'Chennai Super Kings', 'Delhi Capitals', 'Punjab Kings', 
            'Kolkata Knight Riders', 'Mumbai Indians', 'Rajasthan Royals', 
            'Royal Challengers Bangalore', 'Sunrisers Hyderabad'
        ]
        cities = ['Mumbai', 'Kolkata', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Jaipur', 'Chandigarh']
        
    return render_template('index.html', teams=teams, cities=cities)

@app.route('/api/metadata', methods=['GET'])
def get_metadata():
    try:
        metadata_path = os.path.join('model', 'model_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            return jsonify(metadata)
        else:
            return jsonify({'error': 'Model metadata not found. Please train the model.'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
            
        # 1. Input Validation
        required_fields = ['batting_team', 'bowling_team', 'city', 'target', 'current_score', 'overs_completed', 'wickets_lost']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
                
        batting_team = str(data['batting_team']).strip()
        bowling_team = str(data['bowling_team']).strip()
        city = str(data['city']).strip()
        
        try:
            target = int(data['target'])
            current_score = int(data['current_score'])
            wickets_lost = int(data['wickets_lost'])
            overs_completed = float(data['overs_completed'])
        except ValueError:
            return jsonify({'error': 'Target, current score, wickets, and overs completed must be numeric values'}), 400
            
        # Cross-field validations
        if batting_team == bowling_team:
            return jsonify({'error': 'Batting team and Bowling team cannot be the same'}), 400
            
        if target <= 0:
            return jsonify({'error': 'Target score must be greater than 0'}), 400
            
        if current_score < 0:
            return jsonify({'error': 'Current score cannot be negative'}), 400
            
        if wickets_lost < 0 or wickets_lost > 10:
            return jsonify({'error': 'Wickets lost must be between 0 and 10'}), 400
            
        if overs_completed < 0.0 or overs_completed > 20.0:
            return jsonify({'error': 'Overs completed must be between 0.0 and 20.0'}), 400
            
        # Parse fractional overs: 10.6 overs is actually 11 overs. 10.7 is invalid.
        overs_int = int(overs_completed)
        balls_part = round((overs_completed - overs_int) * 10)
        if balls_part > 6:
            return jsonify({'error': 'Balls in an over cannot exceed 6 (e.g., 10.6 represents 10 overs and 6 balls. 10.7 is invalid)'}), 400

        # Calculate balls bowled to check if match finished
        balls_bowled = overs_int * 6 + (balls_part if balls_part <= 5 else 6)
        balls_left = max(0, 120 - balls_bowled)
        
        # 2. Handle absolute game termination rules (no model needed)
        # Case A: Batting team already chased the target
        if current_score >= target:
            return jsonify({
                'win_probability_batting': 1.0,
                'win_probability_bowling': 0.0,
                'predicted_winner': batting_team,
                'confidence': 1.0,
                'features': {
                    'batting_team': batting_team, 'bowling_team': bowling_team, 'city': city,
                    'target': target, 'current_score': current_score, 'overs_completed': overs_completed,
                    'wickets_lost': wickets_lost, 'runs_left': 0, 'balls_left': balls_left,
                    'crr': round(current_score / overs_completed, 2) if overs_completed > 0 else 0.0, 'rrr': 0.0
                },
                'shap_explanation': [{'feature': 'Current Score', 'contribution': 0.5}]
            })
            
        # Case B: Batting team is all out
        if wickets_lost == 10:
            return jsonify({
                'win_probability_batting': 0.0,
                'win_probability_bowling': 1.0,
                'predicted_winner': bowling_team,
                'confidence': 1.0,
                'features': {
                    'batting_team': batting_team, 'bowling_team': bowling_team, 'city': city,
                    'target': target, 'current_score': current_score, 'overs_completed': overs_completed,
                    'wickets_lost': wickets_lost, 'runs_left': target - current_score, 'balls_left': balls_left,
                    'crr': round(current_score / overs_completed, 2) if overs_completed > 0 else 0.0,
                    'rrr': 99.9
                },
                'shap_explanation': [{'feature': 'Wickets Lost', 'contribution': -0.5}]
            })
            
        # Case C: Balls completed and score is less than target
        if balls_left == 0 and current_score < target:
            return jsonify({
                'win_probability_batting': 0.0,
                'win_probability_bowling': 1.0,
                'predicted_winner': bowling_team,
                'confidence': 1.0,
                'features': {
                    'batting_team': batting_team, 'bowling_team': bowling_team, 'city': city,
                    'target': target, 'current_score': current_score, 'overs_completed': overs_completed,
                    'wickets_lost': wickets_lost, 'runs_left': target - current_score, 'balls_left': 0,
                    'crr': round(current_score / overs_completed, 2) if overs_completed > 0 else 0.0, 'rrr': 99.9
                },
                'shap_explanation': [{'feature': 'Balls Left', 'contribution': -0.5}]
            })

        # 3. Predict using ML pipeline
        predictor = get_pipeline()
        prediction = predictor.predict({
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'city': city,
            'target': target,
            'current_score': current_score,
            'overs_completed': overs_completed,
            'wickets_lost': wickets_lost
        })
        
        return jsonify(prediction)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

if __name__ == '__main__':
    # Initialize pipeline on startup
    get_pipeline()
    # Start Flask
    app.run(host='0.0.0.0', port=5000, debug=True)
