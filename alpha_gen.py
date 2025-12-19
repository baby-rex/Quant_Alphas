"""
WorldQuant Brain Autonomous Alpha Research Engine (2025)
=========================================================
Jointly searches over Fast Expression formulas × Brain simulation settings
to discover high-probability alpha survivors that pass Brain thresholds.
"""

import random
import numpy as np
import pandas as pd
from itertools import product
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# 1. BRAIN SETTINGS SEARCH SPACE (COMPLETE)
# =====================================================

REGIONS = ["USA", "CHN", "IND", "EUR", "GLB", "ASI"]
UNIVERSES = ["TOP3000", "TOP1000", "TOP500", "TOP200", "TOPSP500","ILLIQUID_MINVOL1M"]
DELAYS = [0, 1]
DECAYS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 60, 120, 256, 512]
TRUNCATIONS = [0.00, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
NEUTRALIZATIONS = [
    "None", "Market", "Sector", "Industry", "Subindustry",
    "Statistical", "RAM", "Fast Factor", "Slow Factor"
]
PASTEURIZATION = [True, False]
NAN_HANDLING = ["off", "on"]
MAX_STOCK_WEIGHT = [0.01, 0.02, 0.05, 0.10]
TEST_PERIODS = [1, 2, 3, 4, 5, 6]  # years

# Operator primitives (2025-safe, no deprecated operators)
OPS_UNARY = ["abs", "sign", "rank", "log"]
OPS_BINARY = ["+", "-", "*", "/"]
OPS_WINDOW = ["rolling", "shift", "pct_change"]
FIELDS = ["close", "open", "high", "low", "vwap", "returns", "volume"]
WINDOWS = [5, 10, 20, 40, 60, 120, 200]

# =====================================================
# 2. ADVANCED FAST EXPRESSION GENERATOR
# =====================================================

def compute_signal(df, expr_type, params, panel=False):
    """
    Compute signal directly from dataframe.
    Supports panel data (symbol × date) via groupby transforms.
    Returns (signal_series, brain_expression_string).
    """
    field = params.get('field', 'close')
    w1 = params.get('w1', 20)
    w2 = params.get('w2', 60)

    if panel:
        g = df.groupby('symbol')[field]
        base = g.transform('last') if field not in df else df[field]
        rolling = lambda series, w: df.groupby('symbol')[series.name].transform(lambda s: s.rolling(w, min_periods=1).mean())
        rolling_std = lambda series, w: df.groupby('symbol')[series.name].transform(lambda s: s.rolling(w, min_periods=1).std())
        shift_fn = lambda series, l: df.groupby('symbol')[series.name].shift(l)
    else:
        base = df[field]
        rolling = lambda series, w: series.rolling(w, min_periods=1).mean()
        rolling_std = lambda series, w: series.rolling(w, min_periods=1).std()
        shift_fn = lambda series, l: series.shift(l)

    data = base.copy()

    if expr_type == "momentum":
        signal = rolling(data, w1) / rolling(data, w2) - 1
        brain_expr = f"ts_mean({field}, {w1}) / ts_mean({field}, {w2}) - 1"

    elif expr_type == "reversal":
        signal = -(data - rolling(data, w1))
        brain_expr = f"-({field} - ts_mean({field}, {w1}))"

    elif expr_type == "vol_adj":
        signal = rolling(data, w1) / (rolling_std(data, w1) + 1e-6)
        brain_expr = f"ts_mean({field}, {w1}) / ts_std({field}, {w1})"

    elif expr_type == "zscore":
        signal = (data - rolling(data, w1)) / (rolling_std(data, w1) + 1e-6)
        brain_expr = f"({field} - ts_mean({field}, {w1})) / ts_std({field}, {w1})"

    elif expr_type == "crossover":
        signal = rolling(data, w1) - rolling(data, w2)
        brain_expr = f"ts_mean({field}, {w1}) - ts_mean({field}, {w2})"

    elif expr_type == "vol_weighted":
        vol = df['volume']
        signal = rolling(data, w1) * vol / rolling(vol, w2)
        brain_expr = f"ts_mean({field}, {w1}) * volume / ts_mean(volume, {w2})"

    elif expr_type == "trend":
        signal = data / rolling(data, w2) - 1
        brain_expr = f"{field} / ts_mean({field}, {w2}) - 1"

    else:
        signal = data.pct_change(w1)
        brain_expr = f"delta({field}, {w1}) / {field}"

    return signal.fillna(0), brain_expr

def generate_expression():
    """Generate alpha parameters."""
    expr_type = random.choice([
        "momentum", "reversal", "vol_adj", "zscore", 
        "crossover", "vol_weighted", "trend"
    ])
    
    field = random.choice(FIELDS)
    w1 = random.choice(WINDOWS)
    w2 = random.choice([w for w in WINDOWS if w > w1]) if w1 < max(WINDOWS) else random.choice(WINDOWS)
    
    params = {
        'field': field,
        'w1': w1,
        'w2': w2
    }
    
    return expr_type, params

# =====================================================
# 3. BRAIN SETTINGS GENERATOR
# =====================================================

def generate_settings():
    """
    Generate complete Brain simulation settings.
    All settings applied externally to keep expressions pure.
    """
    return {
        "region": random.choice(REGIONS),
        "universe": random.choice(UNIVERSES),
        "delay": random.choice(DELAYS),
        "decay": random.choice(DECAYS),
        "truncation": random.choice(TRUNCATIONS),
        "neutralization": random.choice(NEUTRALIZATIONS),
        "pasteurization": random.choice(PASTEURIZATION),
        "nan_handling": random.choice(NAN_HANDLING),
        "max_stock_weight": random.choice(MAX_STOCK_WEIGHT),
        "test_period": random.choice(TEST_PERIODS),
    }

# Focused settings grid to push candidates toward strict thresholds
def generate_focus_settings(base_settings):
    decays = [0, 20, 60]
    truncs = [0.0, 0.01]
    neutrals = ["Statistical", "Industry", "None"]
    delays = [0]
    pasteurs = [True]
    max_weights = [0.02, 0.1, 0.5, 1.0]

    focused = []
    for d in decays:
        for t in truncs:
            for n in neutrals:
                for dl in delays:
                    for p in pasteurs:
                        for mw in max_weights:
                            s = dict(base_settings)
                            s.update({
                                "decay": d,
                                "truncation": t,
                                "neutralization": n,
                                "delay": dl,
                                "pasteurization": p,
                                "max_stock_weight": mw,
                            })
                            focused.append(s)
    return focused

# =====================================================
# 4. PROXY BRAIN SIMULATOR (ENHANCED)
# =====================================================

def apply_settings(signal, settings, returns_data, panel=False):
    """
    Apply Brain simulation settings to raw signal.
    panel=True enables cross-sectional neutralization per date.
    """
    signal = signal.copy()

    # Handle NaN
    if settings["nan_handling"] == "on":
        signal = signal.fillna(0)

    # Delay
    signal = signal.shift(settings["delay"])

    # Decay (exponential smoothing) applied per symbol if panel
    if settings["decay"] > 0:
        if panel:
            signal = signal.groupby('symbol').apply(lambda s: s.ewm(span=settings["decay"], adjust=False).mean()).reset_index(level=0, drop=True)
        else:
            signal = signal.ewm(span=settings["decay"], adjust=False).mean()

    # Truncation (winsorization) per date for panel, global for single series
    if settings["truncation"] > 0:
        if panel:
            def trunc_date(s):
                ql = s.quantile(settings["truncation"])
                qh = s.quantile(1 - settings["truncation"])
                return s.clip(ql, qh)
            signal = signal.groupby('date').transform(trunc_date)
        else:
            q_low = signal.quantile(settings["truncation"])
            q_high = signal.quantile(1 - settings["truncation"])
            signal = signal.clip(q_low, q_high)

    # Neutralization (proxy) per date for panel
    if settings["neutralization"] == "Market":
        if panel:
            signal = signal.groupby('date').transform(lambda s: s - s.mean())
        else:
            signal = signal - signal.mean()
    elif settings["neutralization"] == "Statistical":
        if panel:
            signal = signal.groupby('date').transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        else:
            signal = (signal - signal.mean()) / (signal.std() + 1e-9)
    elif settings["neutralization"] in ["Sector", "Industry", "Subindustry"]:
        # Simplified proxy: date-wise de-mean
        if panel:
            signal = signal.groupby('date').transform(lambda s: s - s.mean())
        else:
            signal = signal - signal.mean()

    # Position sizing with max stock weight (no over-normalization)
    signal = signal * settings["max_stock_weight"]

    # Pasteurization (smoothing to reduce outliers)
    if settings["pasteurization"]:
        if panel:
            signal = signal.groupby('symbol').transform(lambda s: s.rolling(3, min_periods=1).mean())
        else:
            signal = signal.rolling(3, min_periods=1).mean()

    return signal

def compute_metrics(signal, returns, panel=False):
    """Compute proxy metrics (with 2Y window). Panel uses date-level portfolio weights."""
    signal = signal.fillna(0)
    returns = returns.fillna(0)

    if panel:
        # Normalize weights cross-sectionally each date to sum of abs = 1
        w = signal.groupby('date').transform(lambda s: s / (s.abs().sum() + 1e-9))
        pnl = (w.shift(1) * returns).groupby('date').sum().fillna(0)
        turnover = w.groupby('symbol').diff().abs().groupby('date').sum().mean()
    else:
        pnl = (signal.shift(1) * returns).fillna(0)
        turnover = signal.diff().abs().mean()

    sharpe = pnl.mean() / (pnl.std() + 1e-9) * np.sqrt(252)
    cum_pnl = pnl.cumsum()
    running_max = cum_pnl.expanding().max()
    drawdown = (cum_pnl - running_max).min()
    fitness = sharpe / (turnover * 10 + abs(drawdown) + 1e-9)
    ir = sharpe
    total_return = pnl.sum()
    volatility = pnl.std() * np.sqrt(252)
    ret_risk = total_return / (volatility + 1e-9)
    consistency = (pnl > 0).sum() / len(pnl) if len(pnl) > 0 else 0

    window = min(len(pnl), 504)
    pnl_2y = pnl.tail(window)
    sharpe_2y = pnl_2y.mean() / (pnl_2y.std() + 1e-9) * np.sqrt(252)

    return {
        "sharpe": sharpe,
        "sharpe_2y": sharpe_2y,
        "turnover": turnover,
        "drawdown": drawdown,
        "fitness": fitness,
        "ir": ir,
        "ret_risk": ret_risk,
        "consistency": consistency,
        "total_return": total_return,
    }

# =====================================================
# 5. ADAPTIVE THRESHOLD SYSTEM
# =====================================================

class ThresholdFilter:
    """
    Empirically-learned thresholds from WorldQuant Brain acceptance patterns.
    Based on observed surviving alphas (2024-2025).
    """
    
    # Conservative thresholds (high-confidence survivors)
    STRICT = {
        "sharpe": 2.5,
        "sharpe_2y": 2.0,
        "turnover_max": 0.15,
        "drawdown_max": 0.05,
        "fitness": 2.0,
        "consistency": 0.53,
        "total_return_min": 0.12,
    }
    
    # Moderate thresholds (good chance)
    MODERATE = {
        "sharpe": 1.2,
        "sharpe_2y": 1.0,
        "turnover_max": 0.35,
        "drawdown_max": 0.15,
        "fitness": 0.6,
        "consistency": 0.50,
        "total_return_min": 0.02,
    }
    
    # Relaxed thresholds (worth testing)
    RELAXED = {
        "sharpe": 1.2,
        "sharpe_2y": 1.0,
        "turnover_max": 0.40,
        "drawdown_max": 0.20,
        "fitness": 0.5,
        "consistency": 0.50,
        "total_return_min": 0.02,
    }
    
    @staticmethod
    def passes(metrics, level="MODERATE"):
        """Check if metrics pass threshold level."""
        thresh = getattr(ThresholdFilter, level)
        return (
            metrics["sharpe"] > thresh["sharpe"] and
            metrics["sharpe_2y"] > thresh["sharpe_2y"] and
            metrics["turnover"] < thresh["turnover_max"] and
            abs(metrics["drawdown"]) < thresh["drawdown_max"] and
            metrics["fitness"] > thresh["fitness"] and
            metrics["consistency"] > thresh["consistency"] and
            metrics["total_return"] > thresh["total_return_min"]
        )

# =====================================================
# 6. AUTONOMOUS SEARCH ENGINE
# =====================================================

class AlphaSearchEngine:
    """
    Autonomous search over (expression × settings) space.
    """
    
    def __init__(self, data, threshold_level="MODERATE"):
        self.data = data
        self.panel = 'symbol' in data.columns
        self.threshold_level = threshold_level
        self.survivors = []
        self.tested_count = 0
        self.valid_count = 0
        
    def search(self, trials=50000, verbose=True, target_survivors=10):
        """
        Run autonomous search.
        
        Args:
            trials: Number of (expression × settings) pairs to test
            verbose: Print progress
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"WorldQuant Brain Autonomous Alpha Discovery")
            print(f"{'='*70}")
            print(f"Threshold Level: {self.threshold_level}")
            print(f"Trials: {trials:,}")
            print(f"Data: {len(self.data)} days")
            print(f"{'='*70}\n")
        
        for i in range(trials):
            if verbose and (i + 1) % 500 == 0:
                print(f"Progress: {i+1:,}/{trials:,} | "
                      f"Valid: {self.valid_count} | "
                      f"Survivors: {len(self.survivors)}")
            
            # Generate candidate
            expression = generate_expression()
            settings = generate_settings()
            
            # Test candidate
            result = self._test_candidate(expression, settings)
            
            if result:
                self.survivors.append(result)
                if len(self.survivors) >= target_survivors:
                    break
        
        # Sort by fitness (descending)
        self.survivors.sort(key=lambda x: x["metrics"]["fitness"], reverse=True)
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Search Complete!")
            print(f"Tested: {self.tested_count:,} pairs")
            print(f"Valid: {self.valid_count} ({self.valid_count/self.tested_count*100:.1f}%)")
            print(f"Survivors: {len(self.survivors)} ({len(self.survivors)/self.tested_count*100:.2f}%)")
            print(f"{'='*70}\n")
        
        return self.survivors
    
    def _test_candidate(self, expression, settings):
        """Test a single (expression × settings) pair."""
        self.tested_count += 1
        
        try:
            expr_type, params = expression
            
            # Compute signal directly
            raw_signal, brain_expr = compute_signal(self.data, expr_type, params, panel=self.panel)
            
            # Check for validity
            if raw_signal.isna().all() or (raw_signal.abs().sum() < 1e-9):
                return None
            
            self.valid_count += 1
            
            # Explore focused settings grid to push metrics up
            focused_settings = generate_focus_settings(settings)
            for fs in focused_settings:
                signal = apply_settings(raw_signal, fs, self.data["returns"], panel=self.panel)
                metrics = compute_metrics(signal, self.data["returns"], panel=self.panel)
                if ThresholdFilter.passes(metrics, self.threshold_level):
                    return {
                        "expression": brain_expr,
                        "expr_type": expr_type,
                        "params": params,
                        "settings": fs,
                        "metrics": {k: round(v, 4) for k, v in metrics.items()}
                    }
            
        except Exception as e:
            pass
        
        return None
    
    def export_survivors(self, top_n=20, filename="alpha_survivors.txt"):
        """
        Export top survivors in Brain-pasteable format.
        """
        with open(filename, "w") as f:
            f.write("WorldQuant Brain Alpha Survivors\n")
            f.write("="*70 + "\n\n")
            
            for i, alpha in enumerate(self.survivors[:top_n], 1):
                f.write(f"Alpha #{i}\n")
                f.write("-" * 70 + "\n")
                f.write(f"Expression (paste in Brain):\n")
                f.write(f"{alpha['expression']}\n\n")
                f.write(f"Settings:\n")
                for k, v in alpha['settings'].items():
                    f.write(f"  {k:20s}: {v}\n")
                f.write(f"\nMetrics:\n")
                for k, v in alpha['metrics'].items():
                    f.write(f"  {k:20s}: {v}\n")
                f.write("\n" + "="*70 + "\n\n")
        
        print(f"✓ Exported top {top_n} survivors to {filename}")

# =====================================================
# 7. DATA LOADER & PREPROCESSOR
# =====================================================

def load_and_prepare_data(filepath="market_data.csv"):
    """
    Load and prepare data for backtesting.
    Supports panel data with columns: date, symbol, close, volume[, vwap, open, high, low].
    """
    df = pd.read_csv(filepath, parse_dates=["date"])

    if "symbol" in df.columns:
        df = df.sort_values(["symbol", "date"])
        df["returns"] = df.groupby("symbol")["close"].pct_change()
        df["log_returns"] = df.groupby("symbol")["close"].apply(lambda s: np.log(s / s.shift(1)))
        df = df.groupby("symbol").apply(lambda g: g.ffill()).reset_index(drop=True)
    else:
        df = df.sort_values("date")
        df["returns"] = df["close"].pct_change()
        df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
        df = df.ffill()

    df = df.fillna(0)
    return df

# =====================================================
# 8. MAIN EXECUTION
# =====================================================

def main():
    """
    Main execution: Run autonomous alpha discovery.
    """
    print("\n" + "="*70)
    print(" WorldQuant Brain Autonomous Alpha Research Engine (2025)")
    print("="*70)
    
    # Load data
    print("\nLoading market data...")
    df = load_and_prepare_data("market_data.csv")
    print(f"✓ Loaded {len(df)} days of data")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"  Fields: {', '.join(df.columns)}")
    
    # Initialize search engine
    engine = AlphaSearchEngine(df, threshold_level="MODERATE")
    
    # Run search
    survivors = engine.search(trials=400, verbose=True, target_survivors=6)
    
    # Display results
    print("\n" + "="*70)
    print(" TOP 10 SURVIVOR ALPHAS")
    print("="*70 + "\n")
    
    for i, alpha in enumerate(survivors[:10], 1):
        print(f"\n[Alpha #{i}]")
        print(f"Expression: {alpha['expression']}")
        print(f"Settings: {alpha['settings']}")
        print(f"Metrics:")
        for k, v in alpha['metrics'].items():
            print(f"  {k:15s}: {v}")
        print("-" * 70)
    
    # Export to file
    if len(survivors) > 0:
        engine.export_survivors(top_n=20, filename="alpha_survivors.txt")
        print(f"\n✓ Complete! Found {len(survivors)} surviving alphas.")
        print(f"✓ Top 20 exported to alpha_survivors.txt")
    else:
        print("\n⚠ No survivors found. Try:")
        print("  1. Relaxing thresholds (change to 'RELAXED')")
        print("  2. Increasing trials")
        print("  3. Using more/better market data")

if __name__ == "__main__":
    main()
