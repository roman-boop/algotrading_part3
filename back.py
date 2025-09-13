import pandas as pd
import numpy as np
from binance.client import Client
from scipy.stats import zscore
import time

# === НАСТРОЙКИ ===
symbol = "ETHUSDT"
interval = "5m"
bb_period = 40
bb_std = 1
STOP_LOSS_PCT = 0.004
client = Client()
config = {
    'min_cluster': 3,
    'bull_quant': 0.75,
    'bear_quant': 0.25,
    'rsi': 60
}

def compute_rsi(df, period=450):
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=1).mean()
    avg_loss = loss.rolling(period, min_periods=1).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df['RSI'] = df['RSI'].fillna(method='bfill')
    return df

def compute_csc(df, min_cluster, bull_quant, bear_quant):
    bull_thr = df['CSI'].quantile(bull_quant)
    bear_thr = df['CSI'].quantile(bear_quant)

    df['sentiment'] = np.where(df['CSI'] >= bull_thr, 'bull',
                        np.where(df['CSI'] <= bear_thr, 'bear', 'neutral'))
    df['cluster_id'] = pd.Series(dtype='object')
    curr_type, curr_start, length = None, None, 0

    for i, s in df['sentiment'].items():
        if s == curr_type and s in ['bull', 'bear']:
            length += 1
        else:
            if curr_type in ['bull', 'bear'] and length >= min_cluster:
                df.loc[curr_start:i-1, 'cluster_id'] = f"{curr_type}_{curr_start}"
            if s in ['bull', 'bear']:
                curr_type, curr_start, length = s, i, 1
            else:
                curr_type, length = None, 0

    if curr_type in ['bull', 'bear'] and length >= min_cluster:
        df.loc[curr_start:df.index[-1], 'cluster_id'] = f"{curr_type}_{curr_start}"

    return df

def fetch_klines_paged(symbol=symbol, interval=interval, total_bars=10000, client=None):
    if client is None:
        client = Client()

    limit = 1000
    data = []
    end_time = int(time.time() * 1000)

    while len(data) < total_bars:
        bars_to_fetch = min(limit, total_bars - len(data))
        try:
            klines = client.futures_klines(symbol=symbol, interval=interval, limit=bars_to_fetch, endTime=end_time)
        except Exception as e:
            print("Ошибка Binance API:", e)
            break

        if not klines:
            break

        data = data + klines
        end_time = klines[0][0] - 1
        time.sleep(0.2)

    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base', 'taker_buy_quote', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df[['open','high','low','close','volume']] = df[['open','high','low','close','volume']].astype(float)
    df = df.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
    return df

def compute_bollinger(df, bb_period, bb_std):
    df['ma'] = df['close'].rolling(bb_period).mean()
    df['std'] = df['close'].rolling(bb_period).std()
    df['upper'] = df['ma'] + bb_std * df['std']
    df['lower'] = df['ma'] - bb_std * df['std']
    return df

def get_csi(df):
    body = (df['close'] - df['open']).abs()
    rng = (df['high'] - df['low']).replace(0, np.nan)
    body_ratio = body / rng
    direction = np.where(df['close'] > df['open'], 1, -1)
    vol_score = df['volume'] / df['volume'].rolling(50).max()
    range_z = zscore(df['high'] - df['low']).clip(-3, 3)

    tr = pd.DataFrame({
        'hl': df['high'] - df['low'],
        'hc': (df['high'] - df['close'].shift(1)).abs(),
        'lc': (df['low'] - df['close'].shift(1)).abs()
    }).max(axis=1)

    atr = tr.rolling(14).mean().bfill()
    df['CSI'] = direction * (0.5 * body_ratio + 0.3 * vol_score + 0.2 * range_z) / atr
    return df

def check_signal_row(row, prev_row, rsi_thr):
    if np.isnan(row['lower']) or np.isnan(prev_row['CSI']) or np.isnan(row['CSI']):
        return None
    cluster = row['cluster_id']
    if not isinstance(cluster, str):
        return None

    long_cond = (
        row['close'] < row['lower'] and
        row['CSI'] > 0 and row['CSI'] > prev_row['CSI'] and
        cluster.startswith('bull') and row['RSI'] < rsi_thr
    )
    short_cond = (
        row['close'] > row['upper'] and
        row['CSI'] < 0 and row['CSI'] < prev_row['CSI'] and
        cluster.startswith('bear') and row['RSI'] > (100 - rsi_thr)
    )

    if long_cond:
        return 'buy'
    elif short_cond:
        return 'sell'
    return None
 
def run_backtest(symbol, interval, bb_period, bb_std, rsi_thr, min_cluster):
    # === Загрузка и подготовка данных ===
    df = fetch_klines_paged(symbol, interval, 10000, client)
    df = compute_rsi(df)
    df = compute_bollinger(df, bb_period, bb_std)
    df = get_csi(df)
    df = compute_csc(df, min_cluster, config['bull_quant'], config['bear_quant'])

    # === Генерация сигналов ===
    signals = [None]
    for i in range(1, len(df)):
        signals.append(check_signal_row(df.iloc[i], df.iloc[i - 1], rsi_thr))
    df['signal'] = signals

    # === Бэктест по сигналам ===
    in_position = False
    entry_price = None
    entry_index = None
    position_type = None
    completed_trades = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        signal = row['signal']

        if not in_position and signal in ['buy', 'sell']:
            in_position = True
            entry_index = i
            entry_price = row['close']
            position_type = 'long' if signal == 'buy' else 'short'
            stop_price = (
                entry_price * (1 - STOP_LOSS_PCT) if position_type == 'long'
                else entry_price * (1 + STOP_LOSS_PCT)
            )

        elif in_position:
            exit_index = entry_index + 15
            exit_row = df.iloc[i]
            low, high = exit_row['low'], exit_row['high']
            hit_stop = (
                low <= stop_price if position_type == 'long'
                else high >= stop_price
            )

            if hit_stop or i >= exit_index:
                exit_price = stop_price if hit_stop else exit_row['close']
                pnl = (
                    (exit_price - entry_price) / entry_price * 100
                    if position_type == 'long'
                    else (entry_price - exit_price) / entry_price * 100
                )
                completed_trades.append({
                    'entry_time': df.iloc[entry_index]['timestamp'],
                    'exit_time': df.iloc[i]['timestamp'],
                    'position_type': position_type,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl_%': pnl,
                    'reason': 'stop_loss' if hit_stop else 'time_exit'
                })
                in_position = False

    trades_df = pd.DataFrame(completed_trades)
    if trades_df.empty:
        return None

    # === Расчёт PnL с учётом комиссии и плеча ===
    LEVERAGE = 10
    TAKER_FEE = 0.00033
    trades_df['pnl_%'] = trades_df['pnl_%'] * LEVERAGE
    trades_df['fee_%'] = (TAKER_FEE + TAKER_FEE) * LEVERAGE * 100
    trades_df['net_pnl_%'] = trades_df['pnl_%'] - trades_df['fee_%']

    # === Статистика ===
    total_net_pnl = trades_df['net_pnl_%'].sum()
    win_rate = (trades_df['net_pnl_%'] > 0).mean() * 100
    profit_factor = trades_df.loc[trades_df['net_pnl_%'] > 0, 'net_pnl_%'].sum() / abs(
        trades_df.loc[trades_df['net_pnl_%'] < 0, 'net_pnl_%'].sum()
    ) if (trades_df['net_pnl_%'] < 0).any() else np.inf
    avg_win = trades_df.loc[trades_df['net_pnl_%'] > 0, 'net_pnl_%'].mean()
    avg_loss = trades_df.loc[trades_df['net_pnl_%'] < 0, 'net_pnl_%'].mean()

    equity_curve = trades_df['net_pnl_%'].cumsum()
    max_drawdown = (equity_curve.cummax() - equity_curve).max()

    equity_curve.index = pd.to_datetime(trades_df['entry_time'])
    daily_returns = equity_curve.resample('1D').last().pct_change().dropna()
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if not daily_returns.empty else 0

    return {
        'bb_period': bb_period,
        'bb_std': bb_std,
        'rsi': rsi_thr,
        'min_cluster': min_cluster,
        'trades': len(trades_df),
        'winrate': win_rate,
        'profit_factor': profit_factor,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'sharpe': sharpe_ratio,
        'max_dd': max_drawdown,
        'net_pnl': total_net_pnl
    }

# === Перебор параметров ===
param_grid = {
    'bb_period': [20, 40, 60],
    'bb_std': [1, 1.5, 2],
    'rsi': [55, 65, 75],
    'min_cluster': [2, 3, 4]
}

results = []
for bb_p in param_grid['bb_period']:
    for bb_s in param_grid['bb_std']:
        for rsi_thr in param_grid['rsi']:
            for cluster in param_grid['min_cluster']:
                stats = run_backtest(symbol, interval, bb_p, bb_s, rsi_thr, cluster)
                if stats:
                    results.append(stats)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='net_pnl', ascending=False)

print("\n===== ТОП-10 КОМБИНАЦИЙ =====")
print(results_df.head(10))

# Сохраним все результаты
results_df.to_csv("param_optimization.csv", sep=";", index=False)