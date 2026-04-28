/**
 * AeroBayes - Turbofan Fault Diagnosis System
 * Simulation & Bayesian Inference Engine
 * 
 * Mimics CMAPSS dataset characteristics for turbofan degradation.
 */

// --- Simulation State & Config ---
let simulationInterval;
let isSimulating = false;
let cycle = 0;
const MAX_CYCLES = 250; // Expected life limit before complete failure

// Baseline sensor values (healthy engine)
const baselineSensors = {
    t50: 1400.0,  // Temperature LPT
    ps30: 47.0,   // Static Pressure HPC
    nc: 9000.0,   // Core Speed
    bpr: 8.4      // Bypass Ratio
};

// Current sensor state
let currentSensors = { ...baselineSensors };

// History for sparklines (keep last 20 data points)
const history = {
    t50: Array(20).fill(1400.0),
    ps30: Array(20).fill(47.0),
    nc: Array(20).fill(9000.0),
    bpr: Array(20).fill(8.4)
};

// --- Bayesian Inference Engine (Mock) ---
// In a real system, this would use a library or Python backend to calculate Pr(Fault | Evidence)
// Here, we use a deterministic formulation mimicking naive bayes posterior probabilities based on sensor deviation.

function calculatePosteriorProbabilities(sensors) {
    // Calculate deviations from healthy baseline (%)
    const devT50 = Math.max(0, (sensors.t50 - baselineSensors.t50) / baselineSensors.t50);
    const devPs30 = Math.max(0, (baselineSensors.ps30 - sensors.ps30) / baselineSensors.ps30); // Pressure drops as HPC degrades
    const devNc = Math.max(0, (sensors.nc - baselineSensors.nc) / baselineSensors.nc);
    const devBpr = Math.max(0, (sensors.bpr - baselineSensors.bpr) / baselineSensors.bpr);

    // Probability Models (Heuristics mimicking Bayesian Weights)
    // HPC Degradation strongly tied to Ps30 drop and T50 rise
    let probHPC = 0.05 + (devPs30 * 15) + (devT50 * 5);
    
    // Fan Degradation strongly tied to BPR changes and core speed compensation
    let probFan = 0.02 + (devBpr * 20) + (devNc * 8);
    
    // LPT Degradation tied to T50 rise
    let probLPT = 0.01 + (devT50 * 18);

    // Add some noise to probabilities
    probHPC += (Math.random() * 0.02 - 0.01);
    probFan += (Math.random() * 0.02 - 0.01);
    probLPT += (Math.random() * 0.02 - 0.01);

    // Clamp between 0.01 and 0.99
    const clamp = (val) => Math.max(0.01, Math.min(0.99, val));

    return {
        hpc: clamp(probHPC),
        fan: clamp(probFan),
        lpt: clamp(probLPT)
    };
}

// Calculate Health Score (0-100) and RUL based on probabilities
function calculateHealth(probs) {
    // Max probability of any fault determines overall health drop
    const maxProb = Math.max(probs.hpc, probs.fan, probs.lpt);
    
    const healthScore = Math.max(0, Math.round(100 - (maxProb * 100)));
    
    // RUL calculation heuristic
    let rul = MAX_CYCLES - cycle;
    if (healthScore < 50) {
        rul = Math.round(rul * (healthScore / 50)); // Accelerate RUL drop
    }
    rul = Math.max(0, rul);

    return { healthScore, rul, maxProb };
}

// --- Simulation Logic ---
function simulateCycle() {
    cycle++;
    
    // Degrade engine parameters non-linearly (mimicking real CMAPSS data)
    // As cycles increase, degradation accelerates (exponential curve)
    const degradationFactor = Math.pow((cycle / MAX_CYCLES), 2.5);

    // Apply degradation + noise
    currentSensors.t50 = baselineSensors.t50 + (degradationFactor * 100) + (Math.random() * 5 - 2.5);
    currentSensors.ps30 = baselineSensors.ps30 - (degradationFactor * 5) + (Math.random() * 0.5 - 0.25);
    currentSensors.nc = baselineSensors.nc + (degradationFactor * 300) + (Math.random() * 20 - 10);
    currentSensors.bpr = baselineSensors.bpr + (degradationFactor * 0.8) + (Math.random() * 0.05 - 0.025);

    // Update history arrays
    for (let key in history) {
        history[key].shift();
        history[key].push(currentSensors[key]);
    }

    // Run Inference
    const probabilities = calculatePosteriorProbabilities(currentSensors);
    const healthData = calculateHealth(probabilities);

    // Update DOM
    updateDashboard(probabilities, healthData);
    updateSparklines();

    // Logging
    if (cycle % 10 === 0) {
        logMessage(`Cycle ${cycle} completed. Inference updated.`, 'sys');
    }

    if (healthData.healthScore < 40 && healthData.healthScore > 35) {
         logMessage(`WARNING: Significant deviation detected. High probability of HPC/Fan fault.`, 'warn');
    }

    if (healthData.healthScore === 0) {
        stopSimulation();
        logMessage(`CRITICAL: System failure imminent. Simulation stopped.`, 'danger');
    }
}

// --- DOM Update Functions ---
function updateDashboard(probs, healthData) {
    // 1. Update Health Circle
    const healthText = document.getElementById('health-score-text');
    const healthCircle = document.getElementById('health-progress');
    const rulText = document.getElementById('rul-text');

    healthText.innerText = healthData.healthScore;
    rulText.innerText = healthData.rul;

    // Calculate stroke dashoffset (283 is full circle)
    const offset = 283 - (283 * (healthData.healthScore / 100));
    healthCircle.style.strokeDashoffset = offset;

    // Change colors based on health
    healthText.className = '';
    healthCircle.classList.remove('warning-state', 'danger-state');
    
    if (healthData.healthScore < 30) {
        healthText.classList.add('text-danger');
        healthCircle.classList.add('danger-state');
    } else if (healthData.healthScore < 60) {
        healthText.classList.add('text-warning');
        healthCircle.classList.add('warning-state');
    }

    // 2. Update Bayesian Probabilities
    const updateProb = (id, val) => {
        document.getElementById(`prob-${id}`).innerText = val.toFixed(3);
        const bar = document.getElementById(`bar-${id}`);
        bar.style.width = `${val * 100}%`;
        
        bar.className = 'prob-bar';
        document.getElementById(`prob-${id}`).className = 'prob-val';

        if (val > 0.6) {
            bar.classList.add('danger-state');
            document.getElementById(`prob-${id}`).classList.add('text-danger');
        } else if (val > 0.3) {
            bar.classList.add('warning-state');
            document.getElementById(`prob-${id}`).classList.add('text-warning');
        }
    };

    updateProb('hpc', probs.hpc);
    updateProb('fan', probs.fan);
    updateProb('lpt', probs.lpt);

    // 3. Update Sensor Values
    document.getElementById('sensor-t50').innerText = currentSensors.t50.toFixed(1);
    document.getElementById('sensor-ps30').innerText = currentSensors.ps30.toFixed(2);
    document.getElementById('sensor-nc').innerText = currentSensors.nc.toFixed(0);
    document.getElementById('sensor-bpr').innerText = currentSensors.bpr.toFixed(3);
}

function updateSparklines() {
    const drawSparkline = (id, data, min, max) => {
        const container = document.getElementById(`graph-${id}`);
        container.innerHTML = ''; // clear
        
        const range = max - min;
        
        data.forEach(val => {
            const bar = document.createElement('div');
            bar.className = 'spark-bar';
            
            // Normalize height (between 10% and 100%)
            let pct = ((val - min) / range) * 100;
            pct = Math.max(5, Math.min(100, pct));
            
            bar.style.height = `${pct}%`;
            
            // Color based on deviation
            if (pct > 80 || pct < 20) {
                bar.style.background = 'var(--accent-warning)';
            }
            if (pct > 95 || pct < 5) {
                 bar.style.background = 'var(--accent-danger)';
            }

            container.appendChild(bar);
        });
    };

    // Calculate ranges for sparklines
    drawSparkline('t50', history.t50, baselineSensors.t50 - 5, baselineSensors.t50 + 105);
    drawSparkline('ps30', history.ps30, baselineSensors.ps30 - 6, baselineSensors.ps30 + 1);
    drawSparkline('nc', history.nc, baselineSensors.nc - 50, baselineSensors.nc + 350);
    drawSparkline('bpr', history.bpr, baselineSensors.bpr - 0.1, baselineSensors.bpr + 0.9);
}

function logMessage(msg, type = 'info') {
    const container = document.getElementById('log-container');
    const el = document.createElement('div');
    el.className = `log-entry ${type}`;
    const timestamp = new Date().toISOString().substring(11, 19);
    el.innerText = `[${timestamp}] ${msg}`;
    container.appendChild(el);
    container.scrollTop = container.scrollHeight;
}

// --- Control Flow ---
function startSimulation() {
    if (isSimulating) return;
    if (cycle >= MAX_CYCLES || calculateHealth(calculatePosteriorProbabilities(currentSensors)).healthScore === 0) {
        resetSimulation();
    }
    isSimulating = true;
    document.getElementById('btn-simulate').innerText = 'Pause Simulation';
    logMessage('Simulation started.', 'info');
    simulationInterval = setInterval(simulateCycle, 500); // 1 cycle every 500ms
}

function stopSimulation() {
    isSimulating = false;
    clearInterval(simulationInterval);
    document.getElementById('btn-simulate').innerText = 'Resume Simulation';
    logMessage('Simulation paused.', 'sys');
}

function resetSimulation() {
    stopSimulation();
    cycle = 0;
    currentSensors = { ...baselineSensors };
    for (let key in history) {
        history[key] = Array(20).fill(baselineSensors[key]);
    }
    
    updateDashboard(calculatePosteriorProbabilities(currentSensors), {healthScore: 100, rul: MAX_CYCLES});
    updateSparklines();
    document.getElementById('btn-simulate').innerText = 'Start Simulation';
    
    const container = document.getElementById('log-container');
    container.innerHTML = '';
    logMessage('System reset to baseline.', 'sys');
}

// --- Event Listeners ---
document.getElementById('btn-simulate').addEventListener('click', () => {
    if (isSimulating) {
        stopSimulation();
    } else {
        startSimulation();
    }
});

document.getElementById('btn-reset').addEventListener('click', resetSimulation);

// Initialize UI
updateSparklines();
