import requests
from datetime import datetime
from typing import Dict, Any
from fin_agent_fastapi.backend.src.logger import setup_logger

logger = setup_logger(__name__)

class StockDataTool:
    # Tool for fetching real-time stock data
    
    def __init__(self, config):
        self.config = config
        self.base_url = "https://www.alphavantage.co/query"
    
    def get_stock_price(self, symbol: str) -> Dict[str, Any]:
        # Fetch current stock price and basic info
        try:
            params = {
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": self.config.alpha_vantage_api_key
            }
            
            response = requests.get(self.base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if "Global Quote" in data:
                quote = data["Global Quote"]
                return {
                    "symbol": quote.get("01. symbol", symbol),
                    "price": float(quote.get("05. price", 0)),
                    "change": float(quote.get("09. change", 0)),
                    "change_percent": quote.get("10. change percent", "0%"),
                    "volume": int(quote.get("06. volume", 0)),
                    "latest_trading_day": quote.get("07. latest trading day", ""),
                    "timestamp": datetime.now().isoformat()
                }
            else:
                logger.error(f"API Error: {data}")
                return {"error": "Unable to fetch stock data"}
                
        except Exception as e:
            logger.error(f"Error fetching stock data: {str(e)}")
            return {"error": str(e)}
