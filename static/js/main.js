// Enhanced JavaScript for IPL Match Predictor

document.addEventListener('DOMContentLoaded', function() {
    // Form and UI elements
    const form = document.getElementById('predictionForm');
    const battingSelect = document.getElementById('batting_team');
    const bowlingSelect = document.getElementById('bowling_team');
    const citySelect = document.getElementById('city');
    const targetInput = document.getElementById('target');
    const scoreInput = document.getElementById('current_score');
    const wicketsSelect = document.getElementById('wickets_lost');
    const oversIntSelect = document.getElementById('overs_int');
    const oversBallsSelect = document.getElementById('overs_balls');
    
    // Cards / Containers
    const formCard = document.getElementById('formCard');
    const placeholderCard = document.getElementById('placeholderCard');
    const loaderCard = document.getElementById('loaderCard');
    const resultDashboard = document.getElementById('resultDashboard');
    
    // Virtual Match Board elements
    const battingInitial = document.getElementById('battingInitial');
    const bowlingInitial = document.getElementById('bowlingInitial');
    const matchBoardBattingName = document.getElementById('matchBoardBattingName');
    const matchBoardTarget = document.getElementById('matchBoardTarget');
    const matchBoardScore = document.getElementById('matchBoardScore');
    const matchBoardOvers = document.getElementById('matchBoardOvers');
    
    // Circular Gauge elements
    const probGauge = document.getElementById('probGauge');
    const gaugeVal = document.getElementById('gaugeVal');
    const dashboardVerdict = document.getElementById('dashboardVerdict');
    
    // Result details (Text and Progress Bars)
    const resBattingTeam = document.getElementById('resBattingTeam');
    const resBattingProb = document.getElementById('resBattingProb');
    const resBattingProgress = document.getElementById('resBattingProgress');
    const resBowlingTeam = document.getElementById('resBowlingTeam');
    const resBowlingProb = document.getElementById('resBowlingProb');
    const resBowlingProgress = document.getElementById('resBowlingProgress');
    
    // Cards elements to style dynamically
    const battingProbCard = document.getElementById('battingProbCard');
    const bowlingProbCard = document.getElementById('bowlingProbCard');
    
    // Match Verdict text
    const matchStatusSummary = document.getElementById('matchStatusSummary');
    
    // Metrics tiles
    const metricRunsLeft = document.getElementById('metricRunsLeft');
    const metricBallsLeft = document.getElementById('metricBallsLeft');
    const metricCRR = document.getElementById('metricCRR');
    const metricRRR = document.getElementById('metricRRR');
    
    // Franchise styling dataset
    const teamColors = {
        'Chennai Super Kings': { primary: '#fdbd1a', secondary: '#005ca8', rgb: '253, 189, 26' },
        'Delhi Capitals': { primary: '#005ca8', secondary: '#d71920', rgb: '0, 92, 168' },
        'Punjab Kings': { primary: '#d71920', secondary: '#f1f2f2', rgb: '215, 25, 32' },
        'Kolkata Knight Riders': { primary: '#5c2d91', secondary: '#fdbd1a', rgb: '92, 45, 145' },
        'Mumbai Indians': { primary: '#004ba0', secondary: '#e4b025', rgb: '0, 75, 160' },
        'Rajasthan Royals': { primary: '#ea1b8e', secondary: '#254aa5', rgb: '234, 27, 142' },
        'Royal Challengers Bangalore': { primary: '#e62627', secondary: '#000000', rgb: '230, 38, 39' },
        'Sunrisers Hyderabad': { primary: '#ff822a', secondary: '#000000', rgb: '255, 130, 42' }
    };
    
    function getTeamInitials(team) {
        if (team === 'Chennai Super Kings') return 'CSK';
        if (team === 'Delhi Capitals') return 'DC';
        if (team === 'Punjab Kings') return 'PBKS';
        if (team === 'Kolkata Knight Riders') return 'KKR';
        if (team === 'Mumbai Indians') return 'MI';
        if (team === 'Rajasthan Royals') return 'RR';
        if (team === 'Royal Challengers Bangalore') return 'RCB';
        if (team === 'Sunrisers Hyderabad') return 'SRH';
        return team.substring(0, 3).toUpperCase();
    }

    // 1. Dynamic Dropdown Alignment (Prevent choosing same team for both roles)
    battingSelect.addEventListener('change', handleTeamSelectionChange);
    bowlingSelect.addEventListener('change', handleTeamSelectionChange);
    
    function handleTeamSelectionChange() {
        const battingVal = battingSelect.value;
        const bowlingVal = bowlingSelect.value;
        
        // Block chosen batting team in bowling list
        Array.from(bowlingSelect.options).forEach(opt => {
            if (opt.value !== "") {
                opt.disabled = (opt.value === battingVal);
            }
        });
        
        // Block chosen bowling team in batting list
        Array.from(battingSelect.options).forEach(opt => {
            if (opt.value !== "") {
                opt.disabled = (opt.value === bowlingVal);
            }
        });
        
        // Dynamically style the input form card border with the batting team's color
        if (battingVal && teamColors[battingVal]) {
            const team = teamColors[battingVal];
            formCard.style.borderColor = `rgba(${team.rgb}, 0.3)`;
            formCard.style.boxShadow = `0 10px 40px rgba(${team.rgb}, 0.1)`;
        } else {
            formCard.style.borderColor = '';
            formCard.style.boxShadow = '';
        }
    }

    // 2. Client Side Validations
    function validateInputs() {
        const battingTeam = battingSelect.value;
        const bowlingTeam = bowlingSelect.value;
        const city = citySelect.value;
        const target = parseInt(targetInput.value);
        const score = parseInt(scoreInput.value);
        
        if (!battingTeam || !bowlingTeam || !city) {
            showAlert('Please select both teams and the venue city.', 'warning');
            return false;
        }
        
        if (battingTeam === bowlingTeam) {
            showAlert('Batting team and Bowling team cannot be the same.', 'danger');
            return false;
        }
        
        if (isNaN(target) || target <= 0) {
            showAlert('Target score must be greater than 0.', 'warning');
            return false;
        }
        
        if (isNaN(score) || score < 0) {
            showAlert('Current score cannot be negative.', 'warning');
            return false;
        }
        
        if (oversIntSelect.value === "" || oversBallsSelect.value === "") {
            showAlert('Please specify the overs and balls completed.', 'warning');
            return false;
        }
        
        return true;
    }
    
    function showAlert(message, type) {
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show sticky-top mx-3 my-2 shadow-lg`;
        alertDiv.role = 'alert';
        alertDiv.style.zIndex = '9999';
        alertDiv.innerHTML = `
            <strong><i class="bi bi-info-circle-fill"></i> Info:</strong> ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
        `;
        document.body.prepend(alertDiv);
        window.scrollTo({ top: 0, behavior: 'smooth' });
        
        setTimeout(() => {
            alertDiv.classList.remove('show');
            setTimeout(() => alertDiv.remove(), 300);
        }, 4000);
    }

    // 3. Form Submit
    form.addEventListener('submit', function(e) {
        e.preventDefault();
        
        if (!validateInputs()) return;
        
        // Loading states
        placeholderCard.classList.add('d-none');
        resultDashboard.classList.add('d-none');
        loaderCard.classList.remove('d-none');
        
        const batting_team = battingSelect.value;
        const bowling_team = bowlingSelect.value;
        const city = citySelect.value;
        const target = parseInt(targetInput.value);
        const current_score = parseInt(scoreInput.value);
        const wickets_lost = parseInt(wicketsSelect.value);
        
        const overs = parseInt(oversIntSelect.value);
        const balls = parseInt(oversBallsSelect.value);
        const overs_completed = parseFloat(`${overs}.${balls}`);
        
        const payload = {
            batting_team,
            bowling_team,
            city,
            target,
            current_score,
            wickets_lost,
            overs_completed
        };
        
        fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || 'Server error'); });
            }
            return response.json();
        })
        .then(data => {
            loaderCard.classList.add('d-none');
            resultDashboard.classList.remove('d-none');
            
            renderResults(data, batting_team, bowling_team);
        })
        .catch(error => {
            loaderCard.classList.add('d-none');
            placeholderCard.classList.remove('d-none');
            showAlert(error.message, 'danger');
        });
    });
    
    // 4. Render results & updates
    function renderResults(data, battingTeam, bowlingTeam) {
        const pBatting = data.win_probability_batting * 100;
        const pBowling = data.win_probability_bowling * 100;
        
        // Fetch colors
        const batColor = teamColors[battingTeam] || { primary: '#00d2ff', rgb: '0, 210, 255' };
        const bowlColor = teamColors[bowlingTeam] || { primary: '#ff1744', rgb: '255, 23, 68' };
        
        // Inject color variables to stylesheet
        document.documentElement.style.setProperty('--batting-theme-color', batColor.primary);
        document.documentElement.style.setProperty('--bowling-theme-color', bowlColor.primary);
        
        // Apply team color glows to progress cards
        battingProbCard.style.borderColor = `rgba(${batColor.rgb}, 0.25)`;
        battingProbCard.style.boxShadow = `0 4px 15px rgba(${batColor.rgb}, 0.08)`;
        
        bowlingProbCard.style.borderColor = `rgba(${bowlColor.rgb}, 0.25)`;
        bowlingProbCard.style.boxShadow = `0 4px 15px rgba(${bowlColor.rgb}, 0.08)`;
        
        // Update Live Match Board Mockup
        battingInitial.textContent = getTeamInitials(battingTeam);
        battingInitial.style.backgroundColor = batColor.primary;
        battingInitial.style.color = (battingTeam === 'Chennai Super Kings') ? '#000000' : '#ffffff';
        
        bowlingInitial.textContent = getTeamInitials(bowlingTeam);
        bowlingInitial.style.backgroundColor = bowlColor.primary;
        bowlingInitial.style.color = '#ffffff';
        
        matchBoardBattingName.textContent = getTeamInitials(battingTeam);
        matchBoardTarget.textContent = `Target: ${data.features.target}`;
        matchBoardScore.textContent = `${data.features.current_score}/${data.features.wickets_lost}`;
        matchBoardOvers.textContent = `(${data.features.overs_completed.toFixed(1)} overs)`;
        
        // Update Circular Gauge
        probGauge.style.setProperty('--gauge-percent', `${pBatting}%`);
        gaugeVal.innerHTML = `<span>${pBatting.toFixed(0)}%</span><span class="gauge-label">${getTeamInitials(battingTeam)} Win</span>`;
        
        // Set verdict text
        if (pBatting >= 50) {
            dashboardVerdict.textContent = `VERDICT: ${getTeamInitials(battingTeam)} FAVORED`;
            dashboardVerdict.className = "badge mt-3 text-uppercase tracking-wider py-2 w-100";
            dashboardVerdict.style.backgroundColor = batColor.primary;
            dashboardVerdict.style.color = (battingTeam === 'Chennai Super Kings') ? '#000000' : '#ffffff';
        } else {
            dashboardVerdict.textContent = `VERDICT: ${getTeamInitials(bowlingTeam)} FAVORED`;
            dashboardVerdict.className = "badge mt-3 text-uppercase tracking-wider py-2 w-100";
            dashboardVerdict.style.backgroundColor = bowlColor.primary;
            dashboardVerdict.style.color = '#ffffff';
        }
        
        // Text values
        resBattingTeam.textContent = battingTeam;
        resBattingProb.textContent = `${pBatting.toFixed(1)}%`;
        resBattingProgress.style.width = `${pBatting}%`;
        resBattingProgress.style.backgroundColor = batColor.primary;
        
        resBowlingTeam.textContent = bowlingTeam;
        resBowlingProb.textContent = `${pBowling.toFixed(1)}%`;
        resBowlingProgress.style.width = `${pBowling}%`;
        resBowlingProgress.style.backgroundColor = bowlColor.primary;
        
        // Metrics Tiles
        metricRunsLeft.textContent = data.features.runs_left;
        metricBallsLeft.textContent = data.features.balls_left;
        metricCRR.textContent = data.features.crr.toFixed(2);
        metricRRR.textContent = data.features.rrr.toFixed(2);
        
        // Set verdict description
        let verdictDesc = "";
        if (data.win_probability_batting === 1.0) {
            verdictDesc = `${battingTeam} won the match!`;
        } else if (data.win_probability_bowling === 1.0 && data.features.wickets_lost === 10) {
            verdictDesc = `${battingTeam} is all out. ${bowlingTeam} won!`;
        } else if (data.win_probability_bowling === 1.0 && data.features.balls_left === 0) {
            verdictDesc = `Overs completed. ${bowlingTeam} won by ${data.features.runs_left} runs!`;
        } else {
            verdictDesc = `${getTeamInitials(battingTeam)} needs ${data.features.runs_left} runs off ${data.features.balls_left} balls (RRR: ${data.features.rrr.toFixed(2)})`;
        }
        matchStatusSummary.textContent = verdictDesc;
        
        // Render SHAP Bar Chart
        renderSHAPChart(data.shap_explanation);
    }
    
    // 5. Draw SHAP Horizontal Bar Chart using Plotly
    function renderSHAPChart(explanations) {
        const sortedExps = [...explanations].reverse();
        
        const yLabels = sortedExps.map(e => e.feature);
        const xValues = sortedExps.map(e => e.contribution);
        
        // Green color for positive contribution, red for negative
        const colors = xValues.map(val => val >= 0 ? '#00e676' : '#ff1744');
        
        const trace = {
            type: 'bar',
            x: xValues,
            y: yLabels,
            orientation: 'h',
            marker: {
                color: colors,
                line: { width: 1.5, color: 'rgba(255,255,255,0.1)' }
            }
        };
        
        const layout = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#a0aec0', family: 'Inter, system-ui, sans-serif', size: 11 },
            xaxis: {
                gridcolor: 'rgba(255,255,255,0.03)',
                zerolinecolor: 'rgba(255,255,255,0.1)',
                tickformat: '+.2f',
                title: { text: 'Win Probability Shift Weight', font: { size: 10, color: '#7e87b2' } }
            },
            yaxis: {
                automargin: true,
                gridcolor: 'rgba(255,255,255,0.03)'
            },
            margin: { t: 5, b: 35, l: 120, r: 10 },
            height: Math.max(250, yLabels.length * 24)
        };
        
        Plotly.newPlot('shapChartContainer', [trace], layout, { responsive: true, displayModeBar: false });
    }
});
