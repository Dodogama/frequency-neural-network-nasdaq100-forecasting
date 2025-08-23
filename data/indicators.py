import numpy as np  
import numba 

# ==================================================================
# Trend Indicators
# ==================================================================

@numba.jit(nopython=True)
def ema(data: np.array, alpha: float=0.1):
    """Calculates EMA using Numba."""
    ema = np.zeros_like(data, dtype=np.float64)
    ema[0] = data[0]
    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
    return ema

@numba.jit(nopython=True)
def __sma(data: np.array, window: int=10):
    """Calculates SMA."""
    sma = np.zeros(len(data) - window + 1)
    for i in range(len(sma)):
        sma[i] = np.mean(data[i:i + window])
    return sma

def sma(data: np.array, window: int=10):
    """Calculates SMA. Returns array of same length as data."""
    result = np.full_like(data, np.nan)
    result[window - 1:] = __sma(data, window)
    return result

@numba.jit(nopython=True)
def __bbands(data: np.array, window: int=10, num_std: int=2):
    """Calculates Bollinger Bands."""
    sma_val = __sma(data, window)
    std_dev = np.zeros_like(sma_val)
    for i in range(len(sma_val)):
        std_dev[i] = np.std(data[i:i + window])
    upper_band = sma_val + num_std * std_dev
    lower_band = sma_val - num_std * std_dev
    return upper_band, lower_band

def bbands(data: np.array, window: int=10, num_std: int=2):
    """Calculates Bollinger Bands. Returns arrays of same length as data."""
    upper = np.full_like(data, np.nan)
    lower = np.full_like(data, np.nan)
    up, low = __bbands(data, window, num_std)
    upper[window - 1:] = up
    lower[window - 1:] = low
    return upper, lower

@numba.jit(nopython=True)
def true_range(high: np.array, low: np.array, close: np.array):
    """Calculates True Range."""
    tr = np.zeros(len(high))
    tr[0] = high[0] - low[0]
    for i in range(1, len(high)):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return tr

@numba.jit(nopython=True)
def __adx(high: np.array, low: np.array, close: np.array, window: int=10):
    """Calculates ADX."""
    tr = true_range(high, low, close)
    plus_dm = np.zeros(len(high))
    minus_dm = np.zeros(len(high))
    for i in range(1, len(high)):
        move_up = high[i] - high[i - 1]
        move_down = low[i - 1] - low[i]
        if move_up > move_down and move_up > 0:
            plus_dm[i] = move_up
        if move_down > move_up and move_down > 0:
            minus_dm[i] = move_down
    tr_smooth = __sma(tr, window)
    plus_dm_smooth = __sma(plus_dm, window)
    minus_dm_smooth = __sma(minus_dm, window)
    plus_di = plus_dm_smooth / tr_smooth * 100
    minus_di = minus_dm_smooth / tr_smooth * 100
    dx = np.abs(plus_di - minus_di) / (plus_di + minus_di) * 100
    adx_val = __sma(dx, window)
    return adx_val

def adx(high: np.array, low: np.array, close: np.array, window: int=10):
    """Calculates ADX. Returns array of same length as data."""
    result = np.full_like(high, np.nan)
    result[window * 2 - 2:] = __adx(high, low, close, window)
    return result

@numba.jit(nopython=True)
def __aroon(high: np.array, low: np.array, window: int=20):
    """Calculates Aroon Up and Down."""
    aroon_up = np.zeros(len(high) - window + 1)
    aroon_down = np.zeros(len(low) - window + 1)
    for i in range(len(aroon_up)):
        high_slice = high[i:i + window]
        low_slice = low[i:i + window]
        high_index = window - np.argmax(high_slice[::-1])
        low_index = window - np.argmax(low_slice[::-1])
        aroon_up[i] = high_index / window * 100
        aroon_down[i] = low_index / window * 100
    return aroon_up, aroon_down

def aroon(high: np.array, low: np.array, window: int=20):
    """Calculates aroon up and down. Returns arrays of same length as data."""
    aroon_up = np.full_like(high, np.nan)
    aroon_down = np.full_like(low, np.nan)
    up, down = __aroon(high, low, window)
    aroon_up[window - 1:] = up
    aroon_down[window - 1:] = down
    return aroon_up, aroon_down

# ==================================================================
# Momentum Indicators
# ==================================================================

@numba.jit(nopython=True)
def __rsi(close: np.array, window: int=10):
    """Calculates RSI."""
    delta = np.zeros(len(close) - 1, dtype=np.float64)
    for i in range(len(delta)):
        delta[i] = close[i+1] - close[i]
    up = np.zeros_like(delta, dtype=np.float64)
    down = np.zeros_like(delta, dtype=np.float64)
    up[delta > 0] = delta[delta > 0]
    down[delta < 0] = -delta[delta < 0]
    avg_gain = __sma(up, window)
    avg_loss = __sma(down, window)
    rs = avg_gain / avg_loss
    rsi_val = 100 - (100 / (1 + rs))
    return rsi_val

def rsi(close: np.array, window: int=10):
    """Calculates RSI. Returns array of same length as data."""
    result = np.full_like(close, np.nan)
    result[window:] = __rsi(close, window)
    return result

@numba.jit(nopython=True)
def __stoch(high: np.array, low: np.array, close: np.array, window: int=10, smooth_window: int=3):
    """Calculates Stochastic Oscillator fast and slow."""
    k = np.zeros(len(close) - window + 1)
    for i in range(len(k)):
        slice_high = high[i:i + window]
        slice_low = low[i:i + window]
        k[i] = (close[i + window - 1] - np.min(slice_low)) / (np.max(slice_high) - np.min(slice_low)) * 100
    d = __sma(k, smooth_window)
    return k, d

def stoch(high: np.array, low: np.array, close: np.array, window: int=10, smooth_window: int=3):
    """Calculates stoch fast and slow. Returns arrays of same length as data."""
    stoch_k = np.full_like(close, np.nan)
    stoch_d = np.full_like(close, np.nan)
    k, d = __stoch(high, low, close, window, smooth_window)
    stoch_k[window - 1:] = k
    stoch_d[window + smooth_window - 2:] = d
    return stoch_k, stoch_d

@numba.jit(nopython=True)
def macd(close: np.array, fast_period: int=12, slow_period: int=26, signal_period: int=9):
    """Calculates MACD, Signal, and Histogram."""
    fast_ema = ema(close, 2 / (fast_period + 1))
    slow_ema = ema(close, 2 / (slow_period + 1))
    macd_line = fast_ema - slow_ema 
    signal_line = ema(macd_line, 2 / (signal_period + 1))
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram
  
# ==================================================================
# Oscillator Indicators
# ==================================================================

@numba.jit(nopython=True)
def __cci(high: np.array, low: np.array, close: np.array, window: int=20):
    """Calculates CCI."""
    typical_price = (high + low + close) / 3
    ma = __sma(typical_price, window)
    mean_deviation = np.zeros(len(ma))
    for i in range(len(ma)):
        mean_deviation[i] = np.mean(np.abs(typical_price[i:i + window] - ma[i]))
    cci_val = (typical_price[window - 1:] - ma) / (0.015 * mean_deviation)
    return cci_val

def cci(high: np.array, low: np.array, close: np.array, window: int=20):
    """Calculates CCI. Returns array of same length as data."""
    result = np.full_like(close, np.nan)
    result[window - 1:] = __cci(high, low, close, window)
    return result

# ==================================================================
# Volume Indicators
# ==================================================================

@numba.jit(nopython=True)
def obv(close: np.array, volume: np.array):
  """Calculates OBV."""
  obv_val = np.zeros_like(close, dtype=np.float64)
  obv_val[0] = volume[0]
  for i in range(1, len(close)):
    if close[i] > close[i - 1]:
      obv_val[i] = obv_val[i - 1] + volume[i]
    elif close[i] < close[i - 1]:
      obv_val[i] = obv_val[i - 1] - volume[i]
    else:
      obv_val[i] = obv_val[i - 1]
  return obv_val

@numba.jit(nopython=True)
def vwap(high: np.array, low: np.array, close: np.array, volume: np.array):
    """Calculates VWAP."""
    typical_price = (high + low + close) / 3
    cumulative_volume = np.cumsum(volume)
    cumulative_tpv = np.cumsum(typical_price * volume)
    vwap_val = cumulative_tpv / cumulative_volume
    return vwap_val

@numba.jit(nopython=True)
def ad(high: np.array, low: np.array, close: np.array, volume: np.array):
    """Calculates Accumulation/Distribution."""
    ad_val = np.zeros_like(close, dtype=np.float64)
    ad_val[0] = ((close[0] - low[0]) - (high[0] - close[0])) / (high[0] - low[0]) * volume[0]
    for i in range(1, len(close)):
        money_flow_multiplier = ((close[i] - low[i]) - (high[i] - close[i])) / (high[i] - low[i])
        money_flow_volume = money_flow_multiplier * volume[i]
        ad_val[i] = ad_val[i - 1] + money_flow_volume
    return ad_val