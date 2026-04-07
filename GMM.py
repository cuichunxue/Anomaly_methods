“””
Anomaly Detection using Mixture Normal Distribution Model
Optimized for stability, speed, and accuracy with interactive HTML visualization
Converted from R to Python
“””

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import warnings
import time
from typing import Tuple, Optional, Dict, List

warnings.filterwarnings(‘ignore’)

# Set random seed for reproducibility

np.random.seed(42)

class AnomalyDetector:
“””
Optimized Anomaly Detector using Gaussian Mixture Models

```
Features:
- Fast and stable GMM fitting with proper initialization
- Automatic hyperparameter selection using BIC
- Robust to outliers during model fitting
- Efficient computation with caching
"""

def __init__(
    self, 
    n_components_range: range = range(1, 8),
    covariance_type: str = 'full',
    random_state: int = 42,
    normalize: bool = True
):
    self.n_components_range = n_components_range
    self.covariance_type = covariance_type
    self.random_state = random_state
    self.normalize = normalize
    
    self.scaler = StandardScaler() if normalize else None
    self.model = None
    self.best_n_components = None
    self.bic_scores = []
    self.X_normalized = None
    self.anomaly_scores_ = None
    
def fit(self, X: np.ndarray) -> 'AnomalyDetector':
    start_time = time.time()
    X = self._clean_data(X)
    
    if self.normalize:
        X_normalized = self.scaler.fit_transform(X)
    else:
        X_normalized = X.copy()
    
    self.X_normalized = X_normalized
    
    print("Finding optimal number of components...")
    self.model, self.best_n_components, self.bic_scores = self._find_best_model(
        X_normalized
    )
    
    elapsed_time = time.time() - start_time
    print(f"Model fitting completed in {elapsed_time:.2f} seconds")
    
    return self

def _clean_data(self, X: np.ndarray) -> np.ndarray:
    mask = ~np.isnan(X).any(axis=1)
    X = X[mask]
    mask = ~np.isinf(X).any(axis=1)
    X = X[mask]
    
    if len(X) == 0:
        raise ValueError("No valid data remaining after cleaning")
    
    return X

def _find_best_model(
    self, 
    X: np.ndarray
) -> Tuple[GaussianMixture, int, List[float]]:
    best_bic = np.inf
    best_model = None
    best_n_components = None
    bic_scores = []
    
    for n_components in self.n_components_range:
        try:
            model = GaussianMixture(
                n_components=n_components,
                covariance_type=self.covariance_type,
                random_state=self.random_state,
                max_iter=300,
                n_init=10,
                init_params='k-means++',
                tol=1e-4,
                reg_covar=1e-6
            )
            
            model.fit(X)
            bic = model.bic(X)
            bic_scores.append(bic)
            
            if bic < best_bic:
                best_bic = bic
                best_model = model
                best_n_components = n_components
                
        except Exception as e:
            print(f"Warning: Failed to fit model with {n_components} components: {e}")
            bic_scores.append(np.inf)
            continue
    
    if best_model is None:
        raise ValueError("Failed to fit any model. Check your data.")
    
    print(f"Best number of components: {best_n_components}")
    print(f"Best BIC score: {best_bic:.2f}")
    
    return best_model, best_n_components, bic_scores

def predict_anomaly_scores(self, X: Optional[np.ndarray] = None) -> np.ndarray:
    if self.model is None:
        raise ValueError("Model not fitted yet. Call fit() first.")
    
    if X is None:
        X_normalized = self.X_normalized
    else:
        X = self._clean_data(X)
        if self.normalize:
            X_normalized = self.scaler.transform(X)
        else:
            X_normalized = X
    
    log_likelihood = self.model.score_samples(X_normalized)
    anomaly_scores = -log_likelihood
    
    if X is None:
        self.anomaly_scores_ = anomaly_scores
    
    return anomaly_scores

def predict_anomalies(
    self, 
    X: Optional[np.ndarray] = None, 
    threshold_percentile: float = 95
) -> Tuple[np.ndarray, float]:
    anomaly_scores = self.predict_anomaly_scores(X)
    threshold = np.percentile(anomaly_scores, threshold_percentile)
    is_anomaly = anomaly_scores > threshold
    
    return is_anomaly, threshold

def get_top_anomalies(
    self, 
    X: np.ndarray, 
    n_top: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    anomaly_scores = self.predict_anomaly_scores(X)
    top_indices = np.argsort(anomaly_scores)[-n_top:][::-1]
    
    return top_indices, anomaly_scores[top_indices], X[top_indices]
```

def load_or_create_davis_data(file_path: Optional[str] = None) -> pd.DataFrame:
if file_path:
try:
data = pd.read_csv(file_path)
print(f”Loaded data from {file_path}”)
return data
except Exception as e:
print(f”Could not load file: {e}”)
print(“Creating sample data instead”)

```
n_samples = 200
n_normal = int(n_samples * 0.9)

male_weight = np.random.normal(75, 8, n_normal // 2)
male_height = np.random.normal(175, 7, n_normal // 2)
female_weight = np.random.normal(60, 7, n_normal // 2)
female_height = np.random.normal(165, 6, n_normal // 2)

normal_weight = np.concatenate([male_weight, female_weight])
normal_height = np.concatenate([male_height, female_height])

n_anomaly = n_samples - n_normal
anomaly_types = [
    (np.random.uniform(40, 50, n_anomaly // 3), np.random.uniform(150, 160, n_anomaly // 3)),
    (np.random.uniform(95, 110, n_anomaly // 3), np.random.uniform(160, 170, n_anomaly // 3)),
    (np.random.uniform(60, 70, n_anomaly - 2 * (n_anomaly // 3)), np.random.uniform(185, 200, n_anomaly - 2 * (n_anomaly // 3)))
]

anomaly_weight = np.concatenate([w for w, h in anomaly_types])
anomaly_height = np.concatenate([h for w, h in anomaly_types])

weight = np.concatenate([normal_weight, anomaly_weight])
height = np.concatenate([normal_height, anomaly_height])

df = pd.DataFrame({
    'weight': weight,
    'height': height
})

return df
```

def create_interactive_html_plot(
X: np.ndarray,
anomaly_scores: np.ndarray,
threshold: float,
is_anomaly: np.ndarray,
feature_names: List[str] = [‘Weight’, ‘Height’],
save_path: str = ‘/mnt/user-data/outputs/anomaly_detection_interactive.html’
) -> str:
data_dict = {
‘samples’: [
{
‘id’: int(i),
‘score’: float(score),
‘weight’: float(X[i, 0]),
‘height’: float(X[i, 1]),
‘isAnomaly’: bool(is_anom)
}
for i, (score, is_anom) in enumerate(zip(anomaly_scores, is_anomaly))
],
‘threshold’: float(threshold),
‘featureNames’: feature_names
}

```
html_content = """<!DOCTYPE html>
```

<html lang="ja">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>異常検知分析 - インタラクティブ可視化</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 30px;
            margin-bottom: 20px;
        }
        .chart {
            background-color: #fafafa;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
        }
        .chart-title {
            font-size: 16px;
            font-weight: bold;
            margin-bottom: 15px;
            color: #444;
        }
        svg {
            display: block;
            margin: 0 auto;
        }
        .axis {
            font-size: 12px;
        }
        .axis-label {
            font-size: 13px;
            font-weight: bold;
        }
        .threshold-line {
            stroke: red;
            stroke-width: 2;
            stroke-dasharray: 5,5;
        }
        .normal-point {
            fill: rgba(0, 100, 200, 0.6);
            cursor: pointer;
        }
        .anomaly-point {
            fill: red;
            cursor: pointer;
        }
        .normal-point:hover, .anomaly-point:hover {
            stroke: #333;
            stroke-width: 2;
        }
        .tooltip {
            position: absolute;
            padding: 10px;
            background-color: rgba(0, 0, 0, 0.8);
            color: white;
            border-radius: 5px;
            pointer-events: none;
            font-size: 12px;
            opacity: 0;
            transition: opacity 0.2s;
        }
        .legend {
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 20px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .legend-color {
            width: 15px;
            height: 15px;
            border-radius: 3px;
        }
        .stats {
            background-color: #e3f2fd;
            padding: 20px;
            border-radius: 8px;
            margin-top: 20px;
        }
        .stats h3 {
            margin-top: 0;
            color: #1976d2;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 15px;
            margin-top: 15px;
        }
        .stat-item {
            text-align: center;
            padding: 15px;
            background-color: white;
            border-radius: 5px;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #1976d2;
        }
        .stat-label {
            font-size: 12px;
            color: #666;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 異常検知分析 - 混合正規分布モデル</h1>

```
    <div class="stats">
        <h3>📊 分析サマリー</h3>
        <div class="stats-grid">
            <div class="stat-item">
                <div class="stat-value" id="total-samples">0</div>
                <div class="stat-label">総サンプル数</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="normal-count">0</div>
                <div class="stat-label">正常サンプル</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="anomaly-count">0</div>
                <div class="stat-label">異常サンプル</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="threshold-value">0</div>
                <div class="stat-label">閾値</div>
            </div>
        </div>
    </div>
    
    <div class="grid">
        <div class="chart">
            <div class="chart-title">図 3.9 混合正規分布モデルによる異常度の計算結果</div>
            <svg id="chart1" width="600" height="400"></svg>
        </div>
        <div class="chart">
            <div class="chart-title">体重 vs 身長 (異常点をハイライト)</div>
            <svg id="chart2" width="600" height="400"></svg>
        </div>
        <div class="chart">
            <div class="chart-title">異常度の分布</div>
            <svg id="chart3" width="600" height="400"></svg>
        </div>
        <div class="chart">
            <div class="chart-title">異常度の箱ひげ図</div>
            <svg id="chart4" width="600" height="400"></svg>
        </div>
    </div>
    
    <div class="legend">
        <div class="legend-item">
            <div class="legend-color" style="background-color: rgba(0, 100, 200, 0.6);"></div>
            <span>正常</span>
        </div>
        <div class="legend-item">
            <div class="legend-color" style="background-color: red;"></div>
            <span>異常</span>
        </div>
        <div class="legend-item">
            <div style="width: 30px; height: 2px; background-color: red; border-top: 2px dashed red;"></div>
            <span>閾値</span>
        </div>
    </div>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
    const data = """ + json.dumps(data_dict, indent=2, ensure_ascii=False) + """;
    
    // Update stats
    document.getElementById('total-samples').textContent = data.samples.length;
    document.getElementById('normal-count').textContent = data.samples.filter(d => !d.isAnomaly).length;
    document.getElementById('anomaly-count').textContent = data.samples.filter(d => d.isAnomaly).length;
    document.getElementById('threshold-value').textContent = data.threshold.toFixed(3);
    
    const tooltip = d3.select("#tooltip");
    
    function showTooltip(event, content) {
        tooltip
            .style("opacity", 1)
            .html(content)
            .style("left", (event.pageX + 10) + "px")
            .style("top", (event.pageY - 10) + "px");
    }
    
    function hideTooltip() {
        tooltip.style("opacity", 0);
    }
    
    // Chart 1: Anomaly Score vs Sample Number
    {
        const svg = d3.select("#chart1");
        const width = 600;
        const height = 400;
        const margin = {top: 20, right: 30, bottom: 50, left: 60};
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        
        const g = svg.append("g")
            .attr("transform", `translate(${margin.left},${margin.top})`);
        
        const xScale = d3.scaleLinear()
            .domain([0, data.samples.length])
            .range([0, plotWidth]);
        
        const yScale = d3.scaleLinear()
            .domain([0, d3.max(data.samples, d => d.score) * 1.1])
            .range([plotHeight, 0]);
        
        g.append("g")
            .attr("class", "axis")
            .attr("transform", `translate(0,${plotHeight})`)
            .call(d3.axisBottom(xScale));
        
        g.append("g")
            .attr("class", "axis")
            .call(d3.axisLeft(yScale));
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("x", plotWidth / 2)
            .attr("y", plotHeight + 40)
            .attr("text-anchor", "middle")
            .text("Sample Number");
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("transform", "rotate(-90)")
            .attr("x", -plotHeight / 2)
            .attr("y", -45)
            .attr("text-anchor", "middle")
            .text("Anomaly Score");
        
        g.append("line")
            .attr("class", "threshold-line")
            .attr("x1", 0)
            .attr("x2", plotWidth)
            .attr("y1", yScale(data.threshold))
            .attr("y2", yScale(data.threshold));
        
        g.selectAll("circle")
            .data(data.samples)
            .join("circle")
            .attr("class", d => d.isAnomaly ? "anomaly-point" : "normal-point")
            .attr("cx", d => xScale(d.id))
            .attr("cy", d => yScale(d.score))
            .attr("r", d => d.isAnomaly ? 5 : 3)
            .on("mouseover", (event, d) => {
                showTooltip(event, `
                    <strong>Sample ${d.id}</strong><br>
                    Score: ${d.score.toFixed(3)}<br>
                    Status: ${d.isAnomaly ? 'Anomaly' : 'Normal'}
                `);
            })
            .on("mouseout", hideTooltip);
    }
    
    // Chart 2: Scatter plot
    {
        const svg = d3.select("#chart2");
        const width = 600;
        const height = 400;
        const margin = {top: 20, right: 30, bottom: 50, left: 60};
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        
        const g = svg.append("g")
            .attr("transform", `translate(${margin.left},${margin.top})`);
        
        const xScale = d3.scaleLinear()
            .domain([d3.min(data.samples, d => d.weight) * 0.95, d3.max(data.samples, d => d.weight) * 1.05])
            .range([0, plotWidth]);
        
        const yScale = d3.scaleLinear()
            .domain([d3.min(data.samples, d => d.height) * 0.95, d3.max(data.samples, d => d.height) * 1.05])
            .range([plotHeight, 0]);
        
        g.append("g")
            .attr("class", "axis")
            .attr("transform", `translate(0,${plotHeight})`)
            .call(d3.axisBottom(xScale));
        
        g.append("g")
            .attr("class", "axis")
            .call(d3.axisLeft(yScale));
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("x", plotWidth / 2)
            .attr("y", plotHeight + 40)
            .attr("text-anchor", "middle")
            .text("Weight (kg)");
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("transform", "rotate(-90)")
            .attr("x", -plotHeight / 2)
            .attr("y", -45)
            .attr("text-anchor", "middle")
            .text("Height (cm)");
        
        g.selectAll("circle")
            .data(data.samples)
            .join("circle")
            .attr("class", d => d.isAnomaly ? "anomaly-point" : "normal-point")
            .attr("cx", d => xScale(d.weight))
            .attr("cy", d => yScale(d.height))
            .attr("r", d => d.isAnomaly ? 6 : 4)
            .on("mouseover", (event, d) => {
                showTooltip(event, `
                    <strong>Sample ${d.id}</strong><br>
                    Weight: ${d.weight.toFixed(1)} kg<br>
                    Height: ${d.height.toFixed(1)} cm<br>
                    Score: ${d.score.toFixed(3)}<br>
                    Status: ${d.isAnomaly ? 'Anomaly' : 'Normal'}
                `);
            })
            .on("mouseout", hideTooltip);
    }
    
    // Chart 3: Histogram
    {
        const svg = d3.select("#chart3");
        const width = 600;
        const height = 400;
        const margin = {top: 20, right: 30, bottom: 50, left: 60};
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        
        const g = svg.append("g")
            .attr("transform", `translate(${margin.left},${margin.top})`);
        
        const scores = data.samples.map(d => d.score);
        const bins = d3.bin()
            .domain([d3.min(scores), d3.max(scores)])
            .thresholds(30)(scores);
        
        const xScale = d3.scaleLinear()
            .domain([d3.min(scores), d3.max(scores)])
            .range([0, plotWidth]);
        
        const yScale = d3.scaleLinear()
            .domain([0, d3.max(bins, d => d.length)])
            .range([plotHeight, 0]);
        
        g.append("g")
            .attr("class", "axis")
            .attr("transform", `translate(0,${plotHeight})`)
            .call(d3.axisBottom(xScale));
        
        g.append("g")
            .attr("class", "axis")
            .call(d3.axisLeft(yScale));
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("x", plotWidth / 2)
            .attr("y", plotHeight + 40)
            .attr("text-anchor", "middle")
            .text("Anomaly Score");
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("transform", "rotate(-90)")
            .attr("x", -plotHeight / 2)
            .attr("y", -45)
            .attr("text-anchor", "middle")
            .text("Frequency");
        
        g.selectAll("rect")
            .data(bins)
            .join("rect")
            .attr("x", d => xScale(d.x0))
            .attr("y", d => yScale(d.length))
            .attr("width", d => xScale(d.x1) - xScale(d.x0) - 1)
            .attr("height", d => plotHeight - yScale(d.length))
            .attr("fill", "skyblue")
            .attr("stroke", "black")
            .attr("stroke-width", 0.5)
            .on("mouseover", (event, d) => {
                showTooltip(event, `
                    Range: ${d.x0.toFixed(2)} - ${d.x1.toFixed(2)}<br>
                    Frequency: ${d.length}
                `);
            })
            .on("mouseout", hideTooltip);
        
        g.append("line")
            .attr("class", "threshold-line")
            .attr("x1", xScale(data.threshold))
            .attr("x2", xScale(data.threshold))
            .attr("y1", 0)
            .attr("y2", plotHeight);
    }
    
    // Chart 4: Box plot
    {
        const svg = d3.select("#chart4");
        const width = 600;
        const height = 400;
        const margin = {top: 20, right: 30, bottom: 50, left: 60};
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        
        const g = svg.append("g")
            .attr("transform", `translate(${margin.left},${margin.top})`);
        
        const normalScores = data.samples.filter(d => !d.isAnomaly).map(d => d.score).sort(d3.ascending);
        const anomalyScores = data.samples.filter(d => d.isAnomaly).map(d => d.score).sort(d3.ascending);
        
        function calculateBoxPlot(scores) {
            const q1 = d3.quantile(scores, 0.25);
            const median = d3.quantile(scores, 0.5);
            const q3 = d3.quantile(scores, 0.75);
            const iqr = q3 - q1;
            const min = d3.max([d3.min(scores), q1 - 1.5 * iqr]);
            const max = d3.min([d3.max(scores), q3 + 1.5 * iqr]);
            return { q1, median, q3, min, max };
        }
        
        const normalBox = calculateBoxPlot(normalScores);
        const anomalyBox = calculateBoxPlot(anomalyScores);
        
        const yScale = d3.scaleLinear()
            .domain([0, d3.max(data.samples, d => d.score) * 1.1])
            .range([plotHeight, 0]);
        
        const boxWidth = 80;
        const normalX = plotWidth / 3;
        const anomalyX = 2 * plotWidth / 3;
        
        g.append("g")
            .attr("class", "axis")
            .call(d3.axisLeft(yScale));
        
        g.append("text")
            .attr("class", "axis-label")
            .attr("transform", "rotate(-90)")
            .attr("x", -plotHeight / 2)
            .attr("y", -45)
            .attr("text-anchor", "middle")
            .text("Anomaly Score");
        
        function drawBox(x, box, color, label) {
            g.append("rect")
                .attr("x", x - boxWidth / 2)
                .attr("y", yScale(box.q3))
                .attr("width", boxWidth)
                .attr("height", yScale(box.q1) - yScale(box.q3))
                .attr("fill", color)
                .attr("stroke", "black")
                .attr("opacity", 0.7);
            
            g.append("line")
                .attr("x1", x - boxWidth / 2)
                .attr("x2", x + boxWidth / 2)
                .attr("y1", yScale(box.median))
                .attr("y2", yScale(box.median))
                .attr("stroke", "black")
                .attr("stroke-width", 2);
            
            g.append("line")
                .attr("x1", x)
                .attr("x2", x)
                .attr("y1", yScale(box.q3))
                .attr("y2", yScale(box.max))
                .attr("stroke", "black");
            
            g.append("line")
                .attr("x1", x)
                .attr("x2", x)
                .attr("y1", yScale(box.q1))
                .attr("y2", yScale(box.min))
                .attr("stroke", "black");
            
            g.append("line")
                .attr("x1", x - 10)
                .attr("x2", x + 10)
                .attr("y1", yScale(box.max))
                .attr("y2", yScale(box.max))
                .attr("stroke", "black");
            
            g.append("line")
                .attr("x1", x - 10)
                .attr("x2", x + 10)
                .attr("y1", yScale(box.min))
                .attr("y2", yScale(box.min))
                .attr("stroke", "black");
            
            g.append("text")
                .attr("x", x)
                .attr("y", plotHeight + 30)
                .attr("text-anchor", "middle")
                .attr("font-weight", "bold")
                .text(label);
        }
        
        drawBox(normalX, normalBox, "skyblue", "Normal");
        drawBox(anomalyX, anomalyBox, "red", "Anomaly");
    }
</script>
```

</body>
</html>"""

```
with open(save_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"Interactive HTML plot saved to: {save_path}")
return save_path
```

def create_static_plot(
X: np.ndarray,
anomaly_scores: np.ndarray,
threshold: float,
is_anomaly: np.ndarray,
save_path: str = ‘/mnt/user-data/outputs/anomaly_detection_static.png’
):
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
sample_numbers = np.arange(len(anomaly_scores))

```
# Chart 1
axes[0, 0].scatter(sample_numbers[~is_anomaly], anomaly_scores[~is_anomaly], 
                   c='royalblue', s=30, alpha=0.6, label='Normal')
axes[0, 0].scatter(sample_numbers[is_anomaly], anomaly_scores[is_anomaly], 
                   c='red', s=80, marker='x', linewidths=2, label='Anomaly')
axes[0, 0].axhline(y=threshold, color='r', linestyle='--', linewidth=2, label='Threshold')
axes[0, 0].set_xlabel('Sample Number', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Anomaly Score', fontsize=14, fontweight='bold')
axes[0, 0].set_title('Fig 3.9 Anomaly Score by Sample', fontsize=13, pad=10)
axes[0, 0].legend(fontsize=11)
axes[0, 0].grid(True, alpha=0.3)

# Chart 2
axes[0, 1].scatter(X[~is_anomaly, 0], X[~is_anomaly, 1], 
                   c='royalblue', s=40, alpha=0.6, label='Normal')
axes[0, 1].scatter(X[is_anomaly, 0], X[is_anomaly, 1], 
                   c='red', s=100, marker='x', linewidths=2, label='Anomaly')
axes[0, 1].set_xlabel('Weight (kg)', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Height (cm)', fontsize=14, fontweight='bold')
axes[0, 1].set_title('Weight vs Height', fontsize=13, pad=10)
axes[0, 1].legend(fontsize=11)
axes[0, 1].grid(True, alpha=0.3)

# Chart 3
axes[1, 0].hist(anomaly_scores, bins=40, color='skyblue', edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=threshold, color='r', linestyle='--', linewidth=2, label='Threshold')
axes[1, 0].set_xlabel('Anomaly Score', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('Frequency', fontsize=14, fontweight='bold')
axes[1, 0].set_title('Distribution of Anomaly Scores', fontsize=13, pad=10)
axes[1, 0].legend(fontsize=11)
axes[1, 0].grid(True, alpha=0.3)

# Chart 4
box_data = [anomaly_scores[~is_anomaly], anomaly_scores[is_anomaly]]
bp = axes[1, 1].boxplot(box_data, labels=['Normal', 'Anomaly'], 
                         patch_artist=True, widths=0.6)
bp['boxes'][0].set_facecolor('skyblue')
bp['boxes'][1].set_facecolor('red')
for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
    plt.setp(bp[element], color='black', linewidth=1.5)
axes[1, 1].set_ylabel('Anomaly Score', fontsize=14, fontweight='bold')
axes[1, 1].set_title('Box Plot Comparison', fontsize=13, pad=10)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Static plot saved to: {save_path}")
plt.close()
```

def main():
print(”=” * 70)
print(“異常検知 - 混合正規分布モデル (最適化版)”)
print(“Optimized Anomaly Detection using Mixture Normal Distribution Model”)
print(”=” * 70)
print()

```
print("📊 データを読み込み中...")
df = load_or_create_davis_data()
print(f"データサイズ: {df.shape}")
print(f"データプレビュー:\n{df.head()}\n")

X = df[['weight', 'height']].values
mask = ~np.isnan(X).any(axis=1)
X = X[mask]
print(f"クリーニング後のデータサイズ: {X.shape}\n")

print("🔧 モデルを構築中...")
detector = AnomalyDetector(
    n_components_range=range(1, 8),
    covariance_type='full',
    random_state=42,
    normalize=True
)

detector.fit(X)
print()

print("📈 異常度を計算中...")
anomaly_scores = detector.predict_anomaly_scores()

print(f"異常度 - 最小: {anomaly_scores.min():.3f}, "
      f"最大: {anomaly_scores.max():.3f}, "
      f"平均: {anomaly_scores.mean():.3f}")
print()

threshold_percentile = 95
is_anomaly, threshold = detector.predict_anomalies(
    threshold_percentile=threshold_percentile
)

print(f"閾値 ({threshold_percentile}パーセンタイル): {threshold:.3f}")
print(f"検出された異常数: {is_anomaly.sum()}")
print(f"異常の割合: {100 * is_anomaly.sum() / len(is_anomaly):.2f}%")
print()

if is_anomaly.sum() > 0:
    print("🔍 トップ10の異常:")
    top_indices, top_scores, top_data = detector.get_top_anomalies(X, n_top=10)
    
    for i, (idx, score, data) in enumerate(zip(top_indices, top_scores, top_data), 1):
        print(f"  {i:2d}. サンプル {idx:3d}: "
              f"体重={data[0]:.1f}kg, 身長={data[1]:.1f}cm, "
              f"異常度={score:.3f}")
    print()

print("🎨 可視化を作成中...")

html_path = create_interactive_html_plot(
    X=X,
    anomaly_scores=anomaly_scores,
    threshold=threshold,
    is_anomaly=is_anomaly,
    feature_names=['Weight', 'Height']
)

create_static_plot(
    X=X,
    anomaly_scores=anomaly_scores,
    threshold=threshold,
    is_anomaly=is_anomaly
)

results_df = pd.DataFrame({
    'sample_id': np.arange(len(X)),
    'weight': X[:, 0],
    'height': X[:, 1],
    'anomaly_score': anomaly_scores,
    'is_anomaly': is_anomaly
})

results_path = '/mnt/user-data/outputs/anomaly_detection_results_optimized.csv'
results_df.to_csv(results_path, index=False)
print(f"💾 結果を保存: {results_path}")

print()
print("=" * 70)
print("✅ 分析完了!")
print(f"   - モデル: ガウス混合モデル ({detector.best_n_components}コンポーネント)")
print(f"   - 正常サンプル: {(~is_anomaly).sum()}")
print(f"   - 異常サンプル: {is_anomaly.sum()}")
print(f"   - 閾値: {threshold:.3f}")
print(f"   - インタラクティブHTML: {html_path}")
print("=" * 70)

return detector, anomaly_scores, results_df
```

if **name** == “**main**”:
detector, anomaly_scores, results = main()
