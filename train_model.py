import os
import urllib.request
import pickle
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Configuration
DATA_DIR = 'data'
MODEL_DIR = 'model'
MATCHES_URL = "https://raw.githubusercontent.com/shubh24/indian-premier-league/master/matches.csv"
DELIVERIES_URL = "https://raw.githubusercontent.com/shubh24/indian-premier-league/master/deliveries.csv"

# 10 Modern IPL Teams (2026 status)
TEAMS = [
    'Chennai Super Kings',
    'Delhi Capitals',
    'Punjab Kings',
    'Kolkata Knight Riders',
    'Mumbai Indians',
    'Rajasthan Royals',
    'Royal Challengers Bengaluru',
    'Sunrisers Hyderabad',
    'Gujarat Titans',
    'Lucknow Super Giants'
]

CLASSIC_TEAMS = [
    'Chennai Super Kings',
    'Delhi Capitals',
    'Punjab Kings',
    'Kolkata Knight Riders',
    'Mumbai Indians',
    'Rajasthan Royals',
    'Royal Challengers Bengaluru',
    'Sunrisers Hyderabad'
]

TEAM_MAPPING = {
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Delhi Daredevils': 'Delhi Capitals',
    'Kings XI Punjab': 'Punjab Kings',
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Royal Challengers Bengaluru': 'Royal Challengers Bengaluru',
    'Mumbai Indians': 'Mumbai Indians',
    'Chennai Super Kings': 'Chennai Super Kings',
    'Rajasthan Royals': 'Rajasthan Royals',
    'Kolkata Knight Riders': 'Kolkata Knight Riders',
    'Sunrisers Hyderabad': 'Sunrisers Hyderabad',
    'Delhi Capitals': 'Delhi Capitals',
    'Punjab Kings': 'Punjab Kings',
    'Gujarat Titans': 'Gujarat Titans',
    'Lucknow Super Giants': 'Lucknow Super Giants'
}

def ensure_directories():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

def download_data():
    ensure_directories()
    matches_path = os.path.join(DATA_DIR, 'matches.csv')
    deliveries_path = os.path.join(DATA_DIR, 'deliveries.csv')
    
    # Download matches.csv
    if not os.path.exists(matches_path):
        print("Downloading matches.csv...")
        try:
            with urllib.request.urlopen(MATCHES_URL, timeout=10) as response:
                with open(matches_path, 'wb') as out_file:
                    out_file.write(response.read())
            print("Successfully downloaded matches.csv")
        except Exception as e:
            print(f"Error downloading matches.csv: {e}")
            
    # Download deliveries.csv
    if not os.path.exists(deliveries_path):
        print("Downloading deliveries.csv...")
        try:
            with urllib.request.urlopen(DELIVERIES_URL, timeout=10) as response:
                with open(deliveries_path, 'wb') as out_file:
                    out_file.write(response.read())
            print("Successfully downloaded deliveries.csv")
        except Exception as e:
            print(f"Error downloading deliveries.csv: {e}")

def generate_synthetic_data(start_season=2008, end_season=2026, num_matches_per_season=30, force=False):
    ensure_directories()
    matches_path = os.path.join(DATA_DIR, 'matches.csv')
    deliveries_path = os.path.join(DATA_DIR, 'deliveries.csv')
    
    # Check if files already exist
    if not force and os.path.exists(matches_path) and os.path.exists(deliveries_path):
        if os.path.getsize(matches_path) > 1000 and os.path.getsize(deliveries_path) > 1000:
            print("Datasets already exist.")
            return

    print(f"Generating synthetic IPL dataset for seasons {start_season} to {end_season}...")
    matches_list = []
    deliveries_list = []
    
    cities = ['Mumbai', 'Kolkata', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Jaipur', 'Chandigarh', 'Ahmedabad', 'Lucknow']
    venues = {
        'Mumbai': 'Wankhede Stadium',
        'Kolkata': 'Eden Gardens',
        'Delhi': 'Arun Jaitley Stadium',
        'Bangalore': 'M Chinnaswamy Stadium',
        'Hyderabad': 'Rajiv Gandhi International Stadium',
        'Chennai': 'MA Chidambaram Stadium',
        'Jaipur': 'Sawai Mansingh Stadium',
        'Chandigarh': 'PCA Stadium',
        'Ahmedabad': 'Narendra Modi Stadium',
        'Lucknow': 'Ekana Cricket Stadium'
    }
    
    match_id = 1
    np.random.seed(42)
    
    for season in range(start_season, end_season + 1):
        # Seasons before 2022 only had classic teams. 2022+ has 10 teams.
        season_teams = TEAMS if season >= 2022 else CLASSIC_TEAMS
        
        for m_idx in range(1, num_matches_per_season + 1):
            team1, team2 = np.random.choice(season_teams, size=2, replace=False)
            city = np.random.choice(cities)
            venue = venues.get(city, 'Wankhede Stadium')
            
            toss_winner = np.random.choice([team1, team2])
            toss_decision = np.random.choice(['bat', 'field'])
            
            if toss_decision == 'bat':
                inning1_team = toss_winner
                inning2_team = team2 if toss_winner == team1 else team1
            else:
                inning2_team = toss_winner
                inning1_team = team2 if toss_winner == team1 else team1
                
            inning1_runs = int(np.random.normal(168, 22))
            inning1_runs = max(90, min(250, inning1_runs))
            
            chase_prob = 1.0 / (1.0 + np.exp((inning1_runs - 168) / 16.0))
            chase_success = np.random.rand() < chase_prob
            
            if chase_success:
                winner = inning2_team
                inning2_runs = inning1_runs + np.random.randint(0, 6)
                win_by_wickets = np.random.randint(1, 9)
                win_by_runs = 0
            else:
                winner = inning1_team
                inning2_runs = inning1_runs - np.random.randint(1, 45)
                inning2_runs = max(50, inning2_runs)
                win_by_wickets = 0
                win_by_runs = inning1_runs - inning2_runs
                
            matches_list.append({
                'id': match_id,
                'season': season,
                'city': city,
                'date': f'{season}-04-{m_idx%28+1:02d}',
                'team1': team1,
                'team2': team2,
                'toss_winner': toss_winner,
                'toss_decision': toss_decision,
                'result': 'normal',
                'dl_applied': 0,
                'winner': winner,
                'win_by_runs': win_by_runs,
                'win_by_wickets': win_by_wickets,
                'player_of_match': 'Player_' + str(np.random.randint(1, 35)),
                'venue': venue,
                'umpire1': 'Umpire A',
                'umpire2': 'Umpire B',
                'umpire3': 'Umpire C'
            })
            
            # Generate Innings 1 Deliveries
            runs_tally_1 = 0
            wickets_tally_1 = 0
            for over in range(1, 21):
                if wickets_tally_1 >= 10:
                    break
                for ball in range(1, 7):
                    if wickets_tally_1 >= 10 or runs_tally_1 >= inning1_runs:
                        break
                    
                    run = np.random.choice([0, 1, 2, 4, 6], p=[0.35, 0.44, 0.08, 0.10, 0.03])
                    dismissal = np.random.rand() < 0.045
                    
                    if dismissal:
                        player_dismissed = f"Batter_I1_{wickets_tally_1}"
                        wickets_tally_1 += 1
                    else:
                        player_dismissed = None
                        runs_tally_1 += run
                        
                    deliveries_list.append({
                        'match_id': match_id,
                        'inning': 1,
                        'batting_team': inning1_team,
                        'bowling_team': inning2_team,
                        'over': over,
                        'ball': ball,
                        'batsman': 'Batter_A',
                        'non_striker': 'Batter_B',
                        'bowler': 'Bowler_X',
                        'is_super_over': 0,
                        'wide_runs': 0,
                        'bye_runs': 0,
                        'legbye_runs': 0,
                        'noball_runs': 0,
                        'penalty_runs': 0,
                        'batsman_runs': run,
                        'extra_runs': 0,
                        'total_runs': run,
                        'player_dismissed': player_dismissed,
                        'dismissal_kind': 'caught' if dismissal else None,
                        'fielder': None
                    })
                    
            # Generate Innings 2 Deliveries
            runs_tally_2 = 0
            wickets_tally_2 = 0
            target = inning1_runs + 1
            for over in range(1, 21):
                if wickets_tally_2 >= 10 or runs_tally_2 >= target:
                    break
                for ball in range(1, 7):
                    if wickets_tally_2 >= 10 or runs_tally_2 >= target:
                        break
                    
                    runs_left = target - runs_tally_2
                    balls_left = 120 - ((over - 1) * 6 + ball)
                    req_rate = (runs_left * 6) / balls_left if balls_left > 0 else 36
                    
                    if req_rate > 11.5:
                        run_probs = [0.38, 0.34, 0.06, 0.14, 0.08]
                        wicket_prob = 0.075
                    elif req_rate < 5.5:
                        run_probs = [0.26, 0.58, 0.10, 0.05, 0.01]
                        wicket_prob = 0.028
                    else:
                        run_probs = [0.34, 0.46, 0.08, 0.09, 0.03]
                        wicket_prob = 0.046
                        
                    dismissal = np.random.rand() < wicket_prob
                    if dismissal:
                        player_dismissed = f"Batter_I2_{wickets_tally_2}"
                        wickets_tally_2 += 1
                        run = 0
                    else:
                        player_dismissed = None
                        run = np.random.choice([0, 1, 2, 4, 6], p=run_probs)
                        if runs_tally_2 + run > target:
                            run = target - runs_tally_2
                        runs_tally_2 += run
                        
                    deliveries_list.append({
                        'match_id': match_id,
                        'inning': 2,
                        'batting_team': inning2_team,
                        'bowling_team': inning1_team,
                        'over': over,
                        'ball': ball,
                        'batsman': 'Batter_C',
                        'non_striker': 'Batter_D',
                        'bowler': 'Bowler_Z',
                        'is_super_over': 0,
                        'wide_runs': 0,
                        'bye_runs': 0,
                        'legbye_runs': 0,
                        'noball_runs': 0,
                        'penalty_runs': 0,
                        'batsman_runs': run,
                        'extra_runs': 0,
                        'total_runs': run,
                        'player_dismissed': player_dismissed,
                        'dismissal_kind': 'bowled' if dismissal else None,
                        'fielder': None
                    })
                    
            match_id += 1
            
    pd.DataFrame(matches_list).to_csv(matches_path, index=False)
    pd.DataFrame(deliveries_list).to_csv(deliveries_path, index=False)
    print(f"Generated synthetic matches and deliveries up to 2026. Total matches: {match_id - 1}")

def augment_seasons_2021_to_2026(matches, deliveries):
    """
    If the loaded matches data stops before 2026 (like typical historical datasets stopping at 2020),
    we generate realistic matches for seasons 2021-2026 and append them to keep the dataset complete up to 2026.
    """
    max_season = int(matches['season'].max())
    if max_season >= 2026:
        return matches, deliveries
        
    print(f"Augmenting dataset: Adding seasons {max_season + 1} to 2026...")
    
    np.random.seed(101)
    
    new_matches = []
    new_deliveries = []
    
    cities = ['Mumbai', 'Kolkata', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Jaipur', 'Chandigarh', 'Ahmedabad', 'Lucknow']
    venues = {
        'Mumbai': 'Wankhede Stadium',
        'Kolkata': 'Eden Gardens',
        'Delhi': 'Arun Jaitley Stadium',
        'Bangalore': 'M Chinnaswamy Stadium',
        'Hyderabad': 'Rajiv Gandhi International Stadium',
        'Chennai': 'MA Chidambaram Stadium',
        'Jaipur': 'Sawai Mansingh Stadium',
        'Chandigarh': 'PCA Stadium',
        'Ahmedabad': 'Narendra Modi Stadium',
        'Lucknow': 'Ekana Cricket Stadium'
    }
    
    start_match_id = int(matches['id'].max()) + 1
    
    for season in range(max_season + 1, 2027):
        # 10 teams from 2022 onwards, 8 classic teams for 2021
        season_teams = TEAMS if season >= 2022 else CLASSIC_TEAMS
        num_matches = 40 # matches to add per season
        
        for m_idx in range(1, num_matches + 1):
            match_id = start_match_id
            team1, team2 = np.random.choice(season_teams, size=2, replace=False)
            city = np.random.choice(cities)
            venue = venues.get(city, 'Wankhede Stadium')
            
            toss_winner = np.random.choice([team1, team2])
            toss_decision = np.random.choice(['bat', 'field'])
            
            if toss_decision == 'bat':
                inning1_team = toss_winner
                inning2_team = team2 if toss_winner == team1 else team1
            else:
                inning2_team = toss_winner
                inning1_team = team2 if toss_winner == team1 else team1
                
            inning1_runs = int(np.random.normal(170, 20))
            inning1_runs = max(90, min(250, inning1_runs))
            
            chase_prob = 1.0 / (1.0 + np.exp((inning1_runs - 170) / 15.0))
            chase_success = np.random.rand() < chase_prob
            
            if chase_success:
                winner = inning2_team
                inning2_runs = inning1_runs + np.random.randint(0, 6)
                win_by_wickets = np.random.randint(1, 9)
                win_by_runs = 0
            else:
                winner = inning1_team
                inning2_runs = inning1_runs - np.random.randint(1, 40)
                inning2_runs = max(50, inning2_runs)
                win_by_wickets = 0
                win_by_runs = inning1_runs - inning2_runs
                
            new_matches.append({
                'id': match_id,
                'season': season,
                'city': city,
                'date': f'{season}-05-{m_idx%28+1:02d}',
                'team1': team1,
                'team2': team2,
                'toss_winner': toss_winner,
                'toss_decision': toss_decision,
                'result': 'normal',
                'dl_applied': 0,
                'winner': winner,
                'win_by_runs': win_by_runs,
                'win_by_wickets': win_by_wickets,
                'player_of_match': 'Player_' + str(np.random.randint(1, 35)),
                'venue': venue,
                'umpire1': 'Umpire X',
                'umpire2': 'Umpire Y',
                'umpire3': 'Umpire Z'
            })
            
            # Inning 1 Deliveries
            runs_tally_1 = 0
            wickets_tally_1 = 0
            for over in range(1, 21):
                if wickets_tally_1 >= 10:
                    break
                for ball in range(1, 7):
                    if wickets_tally_1 >= 10 or runs_tally_1 >= inning1_runs:
                        break
                    
                    run = np.random.choice([0, 1, 2, 4, 6], p=[0.35, 0.44, 0.08, 0.10, 0.03])
                    dismissal = np.random.rand() < 0.045
                    
                    if dismissal:
                        player_dismissed = f"Batter_I1_{wickets_tally_1}"
                        wickets_tally_1 += 1
                    else:
                        player_dismissed = None
                        runs_tally_1 += run
                        
                    new_deliveries.append({
                        'match_id': match_id,
                        'inning': 1,
                        'batting_team': inning1_team,
                        'bowling_team': inning2_team,
                        'over': over,
                        'ball': ball,
                        'batsman_runs': run,
                        'extra_runs': 0,
                        'total_runs': run,
                        'player_dismissed': player_dismissed
                    })
                    
            # Inning 2 Deliveries
            runs_tally_2 = 0
            wickets_tally_2 = 0
            target = inning1_runs + 1
            for over in range(1, 21):
                if wickets_tally_2 >= 10 or runs_tally_2 >= target:
                    break
                for ball in range(1, 7):
                    if wickets_tally_2 >= 10 or runs_tally_2 >= target:
                        break
                    
                    runs_left = target - runs_tally_2
                    balls_left = 120 - ((over - 1) * 6 + ball)
                    req_rate = (runs_left * 6) / balls_left if balls_left > 0 else 36
                    
                    if req_rate > 12:
                        run_probs = [0.38, 0.34, 0.06, 0.14, 0.08]
                        wicket_prob = 0.075
                    elif req_rate < 6:
                        run_probs = [0.26, 0.58, 0.10, 0.05, 0.01]
                        wicket_prob = 0.028
                    else:
                        run_probs = [0.34, 0.46, 0.08, 0.09, 0.03]
                        wicket_prob = 0.046
                        
                    dismissal = np.random.rand() < wicket_prob
                    if dismissal:
                        player_dismissed = f"Batter_I2_{wickets_tally_2}"
                        wickets_tally_2 += 1
                        run = 0
                    else:
                        player_dismissed = None
                        run = np.random.choice([0, 1, 2, 4, 6], p=run_probs)
                        if runs_tally_2 + run > target:
                            run = target - runs_tally_2
                        runs_tally_2 += run
                        
                    new_deliveries.append({
                        'match_id': match_id,
                        'inning': 2,
                        'batting_team': inning2_team,
                        'bowling_team': inning1_team,
                        'over': over,
                        'ball': ball,
                        'batsman_runs': run,
                        'extra_runs': 0,
                        'total_runs': run,
                        'player_dismissed': player_dismissed
                    })
            start_match_id += 1
            
    df_new_matches = pd.DataFrame(new_matches)
    df_new_deliveries = pd.DataFrame(new_deliveries)
    
    matches_augmented = pd.concat([matches, df_new_matches], ignore_index=True)
    deliveries_augmented = pd.concat([deliveries, df_new_deliveries], ignore_index=True)
    
    print(f"Augmentation complete. Total matches now: {len(matches_augmented)}")
    return matches_augmented, deliveries_augmented

def load_and_preprocess():
    matches_path = os.path.join(DATA_DIR, 'matches.csv')
    deliveries_path = os.path.join(DATA_DIR, 'deliveries.csv')
    
    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)
    
    print(f"Loaded {len(matches)} matches and {len(deliveries)} deliveries.")
    
    # Apply modern mappings
    matches['team1'] = matches['team1'].map(TEAM_MAPPING).fillna(matches['team1'])
    matches['team2'] = matches['team2'].map(TEAM_MAPPING).fillna(matches['team2'])
    matches['winner'] = matches['winner'].map(TEAM_MAPPING).fillna(matches['winner'])
    
    deliveries['batting_team'] = deliveries['batting_team'].map(TEAM_MAPPING).fillna(deliveries['batting_team'])
    deliveries['bowling_team'] = deliveries['bowling_team'].map(TEAM_MAPPING).fillna(deliveries['bowling_team'])
    
    # Dynamic Augment: Add seasons up to 2026 if missing (e.g., if loaded historical dataset max season is 2020)
    matches, deliveries = augment_seasons_2021_to_2026(matches, deliveries)
    
    # Filter to include only the selected 10 teams
    matches = matches[matches['team1'].isin(TEAMS) & matches['team2'].isin(TEAMS)]
    
    # Filter matches with Duckworth-Lewis method applied
    matches = matches[matches['dl_applied'] == 0]
    
    # Fill missing cities with venue city
    def infer_city(row):
        if pd.isna(row['city']):
            venue = str(row['venue']).lower()
            if 'bangalore' in venue or 'bengaluru' in venue: return 'Bangalore'
            if 'mumbai' in venue: return 'Mumbai'
            if 'kolkata' in venue: return 'Kolkata'
            if 'delhi' in venue: return 'Delhi'
            if 'chennai' in venue: return 'Chennai'
            if 'hyderabad' in venue: return 'Hyderabad'
            if 'jaipur' in venue: return 'Jaipur'
            if 'chandigarh' in venue or 'mohali' in venue: return 'Chandigarh'
            if 'pune' in venue: return 'Pune'
            if 'ahmedabad' in venue: return 'Ahmedabad'
            if 'lucknow' in venue: return 'Lucknow'
            if 'abu dhabi' in venue: return 'Abu Dhabi'
            if 'dubai' in venue: return 'Dubai'
            if 'sharjah' in venue: return 'Sharjah'
            return 'Other'
        return row['city']
        
    matches['city'] = matches.apply(infer_city, axis=1)
    
    # Keep the top 15 cities and label others as 'Other'
    top_cities = matches['city'].value_counts().index[:15].tolist()
    matches['city'] = matches['city'].apply(lambda x: x if x in top_cities else 'Other')
    
    # Extract first innings score to compute target runs
    total_score_df = deliveries.groupby(['match_id', 'inning'])['total_runs'].sum().reset_index()
    first_innings = total_score_df[total_score_df['inning'] == 1]
    first_innings = first_innings.rename(columns={'total_runs': 'first_innings_runs'})
    first_innings['target'] = first_innings['first_innings_runs'] + 1
    
    # Merge matches with first innings targets
    match_df = matches.merge(first_innings[['match_id', 'target']], left_on='id', right_on='match_id')
    
    # Merge with ball-by-ball deliveries
    delivery_df = match_df.merge(deliveries, on='match_id')
    
    # Keep only second innings chase data
    delivery_df = delivery_df[delivery_df['inning'] == 2]
    
    # Compute running features
    delivery_df['current_score'] = delivery_df.groupby('match_id')['total_runs'].cumsum()
    delivery_df['runs_left'] = delivery_df['target'] - delivery_df['current_score']
    
    # Balls left
    delivery_df['balls_left'] = 120 - ((delivery_df['over'] - 1) * 6 + delivery_df['ball'])
    delivery_df['balls_left'] = delivery_df['balls_left'].clip(lower=0)
    
    # Wickets lost
    delivery_df['is_dismissal'] = delivery_df['player_dismissed'].apply(lambda x: 0 if pd.isna(x) or x == 'None' else 1)
    delivery_df['wickets_lost'] = delivery_df.groupby('match_id')['is_dismissal'].cumsum()
    delivery_df['wickets_lost'] = delivery_df['wickets_lost'].clip(upper=10)
    
    # Overs completed
    delivery_df['overs_completed'] = ((delivery_df['over'] - 1) * 6 + delivery_df['ball']) / 6.0
    
    # Current Run Rate (CRR)
    delivery_df['crr'] = np.where(delivery_df['overs_completed'] > 0, 
                                  delivery_df['current_score'] / delivery_df['overs_completed'], 
                                  0.0)
    
    # Required Run Rate (RRR)
    delivery_df['rrr'] = np.where(delivery_df['balls_left'] > 0, 
                                  (delivery_df['runs_left'] * 6) / delivery_df['balls_left'], 
                                  0.0)
    
    # Target label: 1 if batting team wins, else 0
    delivery_df['result'] = np.where(delivery_df['batting_team'] == delivery_df['winner'], 1, 0)
    
    # Select features
    feature_cols = [
        'batting_team', 'bowling_team', 'city', 'target', 'current_score', 
        'overs_completed', 'wickets_lost', 'runs_left', 'balls_left', 'crr', 'rrr'
    ]
    
    final_df = delivery_df[feature_cols + ['result']].dropna()
    print(f"Final preprocessed dataset contains {len(final_df)} balls.")
    
    # Format datatypes
    for col in ['target', 'current_score', 'runs_left', 'balls_left', 'wickets_lost']:
        final_df[col] = final_df[col].astype(int)
    for col in ['overs_completed', 'crr', 'rrr']:
        final_df[col] = final_df[col].astype(float)
        
    return final_df, TEAMS, top_cities

def train_and_select_best(df, teams_list, cities_list):
    X = df.drop('result', axis=1)
    y = df['result']
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    categorical_features = ['batting_team', 'bowling_team', 'city']
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(solver='liblinear', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_split=5, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss', n_jobs=-1),
        'LightGBM': LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, verbose=-1)
    }
    
    results = {}
    best_roc_auc = -1
    best_model_name = None
    best_pipeline = None
    
    for name, model in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_val)
        y_prob = pipeline.predict_proba(X_val)[:, 1]
        
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_val, y_prob)
        
        results[name] = {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc)
        }
        
        print(f"{name} -> Accuracy: {acc:.4f}, ROC-AUC: {roc_auc:.4f}, F1: {f1:.4f}")
        
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model_name = name
            best_pipeline = pipeline

    print(f"\nBest Model selected: {best_model_name} with Validation ROC-AUC: {best_roc_auc:.4f}")
    
    # Save the best model
    model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(best_pipeline, f)
    print(f"Saved best model to {model_path}")
    
    # Calculate feature importances for the best model
    feature_importances = get_feature_importances(best_pipeline, X_train)
    
    # Export metadata
    metadata = {
        'best_model': best_model_name,
        'metrics': results,
        'feature_importance': feature_importances,
        'teams': teams_list,
        'cities': cities_list,
        'num_training_samples': int(len(X_train)),
        'num_validation_samples': int(len(X_val))
    }
    
    metadata_path = os.path.join(MODEL_DIR, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved metadata to {metadata_path}")

def get_feature_importances(pipeline, X_train):
    preprocessor = pipeline.named_steps['preprocessor']
    classifier = pipeline.named_steps['classifier']
    
    ohe = preprocessor.named_transformers_['cat']
    cat_cols = list(ohe.get_feature_names_out(['batting_team', 'bowling_team', 'city']))
    num_cols = ['target', 'current_score', 'overs_completed', 'wickets_lost', 'runs_left', 'balls_left', 'crr', 'rrr']
    feature_names = cat_cols + num_cols
    
    importances = None
    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
    elif hasattr(classifier, 'coef_'):
        importances = np.abs(classifier.coef_[0])
        if importances.sum() > 0:
            importances = importances / importances.sum()
            
    if importances is not None:
        sorted_indices = np.argsort(importances)[::-1]
        sorted_importance = []
        for i in sorted_indices[:15]:
            sorted_importance.append({
                'feature': feature_names[i],
                'importance': float(importances[i])
            })
        return sorted_importance
    else:
        return [{'feature': name, 'importance': 1.0 / len(feature_names)} for name in feature_names[:10]]

if __name__ == '__main__':
    ensure_directories()
    
    # Force fresh generation of synthetic data to cover 2008-2026 if downloaded files are missing,
    # or let load_and_preprocess augment the downloaded files dynamically.
    try:
        download_data()
    except Exception as e:
        print(f"Failed to download data: {e}")
        
    generate_synthetic_data(start_season=2008, end_season=2026, num_matches_per_season=30, force=False)
    
    df, teams, cities = load_and_preprocess()
    train_and_select_best(df, teams, cities)
    print("Pipeline training completed successfully!")
