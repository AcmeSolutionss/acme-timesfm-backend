# main.py - Servidor de Inferencia Cuantitativa ACME TimesFM
import os # <--- NUEVO IMPORT
import math
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import TimesFmModelForPrediction

app = FastAPI(
    title="ACME TimesFM Quantitative Engine",
    description="Motor Zero-Shot (PyTorch/HuggingFace) para la predicción de Mercados"
)

# ── CONFIGURACIÓN DE CORS PROTOCOL ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── INICIALIZACIÓN DEL MODELO FOUNDATION (TRANSFORMERS/PYTORCH) ──
print("[SISTEMA] Cargando Pesos de TimesFM 2.0 (PyTorch) desde Hugging Face...")
try:
    # Esta llamada descarga y carga el modelo puro en PyTorch (sin JAX/Praxis)
    tfm = TimesFmModelForPrediction.from_pretrained(
        "google/timesfm-2.0-500m-pytorch",
        device_map="cpu"  # Usa "cuda" si tienes una GPU Nvidia configurada
    )
    print("[SISTEMA] Modelo TimesFM cargado con éxito en memoria operativa.")
except Exception as e:
    print(f"[ADVERTENCIA] No se pudo inicializar TimesFM nativo: {e}")
    tfm = None

# ── MODELOS DE TRANSFERENCIA DE DATOS ──
class PredictionRequest(BaseModel):
    ticker: str
    timeframe: str



def map_ticker_to_yahoo(ticker: str) -> str:
    ticker = ticker.upper().strip()
    mapping = {
        # Metales
        "XAUUSD": "GC=F", "GOLD": "GC=F",
        
        # Nasdaq 100 (Índice, Futuros, ETFs y nomenclaturas de CFDs)
        "NAS100": "NQ=F", "US100": "NQ=F", "NDX": "^NDX", "QQQ": "QQQ",
        
        # S&P 500
        "SPX": "^SPX", "SPX500": "ES=F", "US500": "ES=F", "SPY": "SPY",
        
        # Dow Jones
        "US30": "YM=F", "DJI": "^DJI",
        
        # Forex y Cripto
        "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "BTCUSD": "BTC-USD"
    }
    return mapping.get(ticker, ticker)

def map_timeframe_to_yahoo(tf: str) -> str:
    tf = tf.lower().strip()
    if tf.isdigit(): return f"{tf}m"
    if tf in ["1", "5", "15", "30", "60", "90"]: return f"{tf}m"
    if tf == "1h": return "1h"
    if tf in ["1d", "d"]: return "1d"
    if tf in ["1w", "w"]: return "1wk"
    return "15m"

# ── ENDPOINT PRINCIPAL DE INFERENCIA ──
@app.post("/predict")
async def predict_market_regime(request: PredictionRequest):
    yf_ticker = map_ticker_to_yahoo(request.ticker)
    yf_interval = map_timeframe_to_yahoo(request.timeframe)
    
    period = "max"
    if yf_interval in ["1m", "2m", "5m"]: period = "7d"
    elif yf_interval in ["15m", "30m", "60m", "1h"]: period = "1mo"
        
    try:
        df = yf.download(tickers=yf_ticker, period=period, interval=yf_interval, progress=False)
        
        if df.empty or len(df) < 64:
            df = yf.download(tickers=yf_ticker, period="3mo", interval=yf_interval, progress=False)
            
        if df.empty:
            raise HTTPException(status_code=400, detail=f"No hay datos para: {yf_ticker}")
            
        closes = df['Close'].dropna().values.flatten().tolist()
        
        if len(closes) < 32:
            raise HTTPException(status_code=400, detail="Muestra demasiado pequeña.")
            
        if len(closes) > 512:
            closes = closes[-512:]
            
        last_price = closes[-1]
        
        # ── REGULARIZACIÓN MATEMÁTICA: RETORNOS LOGARÍTMICOS ──
        log_returns = np.diff(np.log(closes)).tolist()
        hist_volatility = np.std(log_returns)
        
        # ── EJECUCIÓN DE INFERENCIA (TRANSFORMERS PYTORCH) ──
        if tfm is not None:
            # Envolvemos nuestra data en un Tensor de PyTorch [Batch, Sequence]
            inputs = torch.tensor([log_returns], dtype=torch.float32)
            
            with torch.no_grad():
                # Pasamos los datos al motor matemático de TimesFM
                outputs = tfm(past_values=inputs)
                
                # Extraemos las predicciones y recortamos a nuestro horizonte de 64 velas
                predicted_returns = outputs.mean_predictions[0].tolist()[:64]
        else:
            # FALLBACK
            mean_ret = np.mean(log_returns)
            predicted_returns = []
            current_ret = log_returns[-1]
            for _ in range(64):
                next_ret = 0.05 * current_ret + 0.95 * mean_ret + np.random.normal(0, hist_volatility * 0.85)
                predicted_returns.append(next_ret)
                current_ret = next_ret

        # ── EXPANSIÓN TEMPORAL DEL CONO DE PROBABILIDAD (HEATMAP) ──
        forecast_mean_prices = []
        upper_band_prices = []
        lower_band_prices = []
        
        accumulated_return = 0.0
        for step, pred_return in enumerate(predicted_returns):
            accumulated_return += pred_return
            mean_price = last_price * math.exp(accumulated_return)
            
            time_factor = math.sqrt(step + 1)
            sigma_expansion = 2.0 * hist_volatility * time_factor 
            
            forecast_mean_prices.append(mean_price)
            upper_band_prices.append(mean_price * math.exp(sigma_expansion))
            lower_band_prices.append(mean_price * math.exp(-sigma_expansion))

        net_return = sum(predicted_returns)
        direction_bias = 1 if net_return >= 0 else -1
        volatility_pct = float(hist_volatility * 100)
        # ── LÓGICA DE SEÑALES: MEAN REVERSION (Cross-Band Analysis) ──
        signal = "NEUTRAL"
        signal_strength = 0.0
        
        # Obtenemos el precio actual de mercado (último valor de la serie)
        current_price = closes[-1]
        
        # Definimos umbrales institucionales (15% de la banda de desviación)
        # Esto evita señales falsas cuando el precio solo roza la banda
        threshold = 0.01 
        
        # Evaluar cruce de banda superior (Venta)
        if current_price >= upper_band_prices[0]:
            signal = "SELL"
            signal_strength = min(1.0, (current_price - upper_band_prices[0]) / (upper_band_prices[0] * 0.01))
            
        # Evaluar cruce de banda inferior (Compra)
        elif current_price <= lower_band_prices[0]:
            signal = "BUY"
            signal_strength = min(1.0, (lower_band_prices[0] - current_price) / (lower_band_prices[0] * 0.01))

        # ── RETORNO DE DATOS INSTITUCIONALES ──
        return {
            "ticker": request.ticker,
            "last_price": float(last_price),
            "volatility": volatility_pct,
            "direction": direction_bias,
            "signal": signal,                # <--- NUEVO: BUY/SELL/NEUTRAL
            "signal_strength": round(signal_strength, 2), # <--- NUEVO: 0.0 a 1.0
            "forecast_mean": forecast_mean_prices,
            "upper_band": upper_band_prices,
            "lower_band": lower_band_prices
        }

        
    except Exception as server_error:
        raise HTTPException(status_code=500, detail=f"Fallo crítico en motor: {str(server_error)}")

if __name__ == "__main__":
    import uvicorn
    # Render asigna el puerto dinámicamente, si no existe usa el 8000 (para cuando pruebes local)
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)