import json
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import fin_agent_fastapi.backend.src.ollama as ollama
import fin_agent_fastapi.backend.src.gemini as gemini
from fin_agent_fastapi.backend.src.logger import setup_logger
from langchain_core.utils.function_calling import convert_to_openai_function
from langchain_core.output_parsers.openai_functions import JsonOutputFunctionsParser

logger = setup_logger(__name__)

class QueryAnalyzer:
    def __init__(self, config):
        if config.model_type == "openai":
            self.llm = ChatOpenAI(
                model_name=config.openai_model_name,
                openai_api_key=config.openai_api_key,
                temperature=0
            )
        elif config.model_type == "google":
            self.llm = gemini.GeminiLLM(
                api_key=config.google_api_key,
                model_name=config.google_model_name
            )
        elif config.model_type == "local":
            self.llm = ollama.OllamaLLM(model_name="llama3")
        else:
            raise ValueError(f"Unknown model_type: {config.model_type}")
        self.config = config
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        # analyze query using LLM with multiple fallback strategies
        if self.config.model_type == "openai":
            try:
                return self._analyze_with_openai_structured(query)
            except Exception as e:
                logger.warning(f"OpenAI structured output failed: {e}, falling back to prompt-based approach")
        
        # fallback to enhanced prompting approach
        try:
            return self._analyze_with_enhanced_prompting(query)
        except Exception as e:
            logger.error(f"Enhanced prompting failed: {e}, using rule-based fallback")
            return self._fallback_classification(query)
    
    def _analyze_with_openai_structured(self, query: str) -> Dict[str, Any]:
        # Use OpenAI function calling for guaranteed JSON structure

        
        # define the expected output schema
        def classify_financial_query(
            needs_rag: bool,
            needs_stock_data: bool, 
            stock_symbol: str,
            reasoning: str
        ) -> Dict[str, Any]:
            """Classify a financial query to determine required tools.

           You are a financial query classifier. Analyze the user's query and determine which tools are needed to provide a complete answer.

            CLASSIFICATION RULES:

            RAG Tool (Document Analysis) - Set to True when query asks about:
            - Historical financial data (revenue, earnings, cash flow)
            - Annual/quarterly report information (10-K, 10-Q content)
            - Company fundamentals (business segments, risk factors, management discussion)
            - Year-over-year comparisons or multi-period analysis
            - Financial ratios or accounting metrics

            Stock Data Tool (Real-time Market Data) - Set to True when query asks about:
            - Current/live stock price or market cap
            - Today's trading activity (volume, price changes, highs/lows)
            - Real-time market performance
            - Current valuation metrics (P/E based on current price)

            Stock Symbol Extraction:
            - Extract the primary company symbol mentioned in the query
            - If multiple companies mentioned, choose the main focus
            - If no symbol mentioned but company name given, infer the symbol
            - If completely ambiguous, set to null and explain in reasoning

            IMPORTANT: Many queries will need BOTH tools (e.g., "Compare Apple's current stock price to their last quarter's revenue"). Some may need NEITHER (e.g., general market questions).
            
            Args:
                query: The user's financial query string            
                needs_rag: True if query requires DOCUMENT ANALYSIS (revenue, earnings, 10-K, risk factors, business segments, financial statements, annual data)
                needs_stock_data: True if query requires REAL-TIME MARKET DATA (current price, today's trading, live market cap, volume)
                stock_symbol: Stock symbol mentioned in query or "NVDA" as default
                reasoning: Brief explanation of classification decision
            """
            return {
                "needs_rag": needs_rag,
                "needs_stock_data": needs_stock_data,
                "stock_symbol": stock_symbol,
                "reasoning": reasoning
            }     
        
        # cnvert function to OpenAI function spec
        openai_function = convert_to_openai_function(classify_financial_query)
        
        # create chain with function calling
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query classifier for a financial analysis system with TWO distinct data sources:

    DOCUMENT DATABASE (RAG): Historical financial reports, 10-K filings, earnings data
    LIVE MARKET API: Real-time stock prices, current trading data
             
    CLASSIFICATION RULES:

    SET needs_rag=TRUE for HISTORICAL/REPORTED DATA:
    Revenue (last year, annual, quarterly) 
    Earnings, profit, income statements
    10-K filings, annual reports
    Risk factors, business segments
    Financial statements, balance sheet
    Historical performance, growth rates
    Company fundamentals, strategy
    "What was", "last year", "annual", "quarterly"

    SET needs_stock_data=TRUE for LIVE MARKET DATA:
    Current stock price, today's price
    Real-time market cap, live valuation  
    Trading volume today, current volume
    Price movement today, intraday changes
    "Current", "now", "today", "live", "real-time"

    KEY DISTINCTION:
    - "Revenue last year" → RAG (from financial reports)  
    - "Current stock price" → Stock API (live market data)
    - "What was NVDA's revenue?" → RAG (historical data)
    - "What is NVDA's price now?" → Stock API (real-time data)

    Both can be TRUE if query needs both historical reports AND current market data.
    
    Args:
        query: The user's financial query string
        
    Returns:
        dict: Classification result with keys:
            - needs_rag: True if query requires DOCUMENT DATABASE access
            - needs_stock_data: True if query requires LIVE MARKET API access  
            - stock_symbol: Stock symbol mentioned in query or null if ambiguous
            - reasoning: Brief explanation of classification decision
             
    Respond with ONLY the JSON:             
    """),
            ("human", f"Classify this query: {query}")
        ])
        
        # Create chain
        chain = prompt | self.llm.bind(functions=[openai_function], function_call={"name": "classify_financial_query"})
        parser = JsonOutputFunctionsParser()
        chain_with_parser = chain | parser
        
        result = chain_with_parser.invoke({"query": query})
        
        # safety checks
        result = self._apply_safety_checks(query, result)
        logger.info(f"OpenAI structured classification: {result}")
        
        return result
    
    def _analyze_with_enhanced_prompting(self, query: str) -> Dict[str, Any]:
        #enhanced prompting with clearer distinction between data sources
        
        # modified Different prompts for different model types
        if self.config.model_type == "openai":
            classification_prompt = ChatPromptTemplate.from_messages([
                ("system", """[OpenAI system prompt - same as original]"""),
                ("human", f"Query: {query}")
            ])
        else:
            # modified String-based prompt for Gemini and Ollama
            classification_prompt = f"""TASK: Classify this financial query. Respond with ONLY JSON.

    Query: "{query}"

    TWO DATA SOURCES:
    DOCUMENTS (RAG): Revenue, earnings, 10-K filings, financial reports, annual data
    LIVE MARKET (API): Current stock price, today's trading, real-time market cap

    RULES:
    - Revenue/earnings/financial data = RAG (from documents)  
    - Current price/live market data = Stock API
    - "What was revenue?" = RAG
    - "What is current price?" = Stock API

    STOCK SYMBOLS:
    - Extract actual ticker: Nvidia→NVDA, Apple→AAPL, Infosys→INFY, TCS→TCS
    - For unknown companies, guess the ticker symbol
    - Default to "NVDA" only if no company is mentioned

    EXAMPLES:
    - "NVDA revenue last year" → {{"needs_rag": true, "needs_stock_data": false, "stock_symbol": "NVDA"}}
    - "Infosys current price" → {{"needs_rag": false, "needs_stock_data": true, "stock_symbol": "INFY"}}

    JSON Template (fill true/false and correct symbol):
    {{"needs_rag": boolean, "needs_stock_data": boolean, "stock_symbol": "SYMBOL", "reasoning": "STRING"}}

    Respond with ONLY the JSON:"""
        
        try:
            # get LLM response with multiple retry attempts
            for attempt in range(1):
                try:
                    if self.config.model_type == "openai":
                        response = self.llm.invoke(classification_prompt.format_messages())
                    else:
                        # modified Direct string invocation for Gemini/Ollama
                        response = self.llm.invoke(classification_prompt)
                    
                    # Parse and validate response
                    result = self._parse_classification_response(response.content)
                    
                    # Ensure all required fields are present
                    result = self._ensure_required_fields(result, query)
                    
                    logger.info(f"LLM Classification (attempt {attempt + 1}): {result}")
                    
                    # Apply safety checks to ensure correct classification
                    result = self._apply_safety_checks(query, result)
                    logger.info(f"Final Classification after safety checks: {result}")
                    
                    return result
                    
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                    if attempt == 2:  # Last attempt
                        raise e
                    continue
            
        except Exception as e:
            logger.error(f"All LLM classification attempts failed: {str(e)}")
            # Fallback to rule-based classification
            return self._fallback_classification(query)
        
    def _ensure_required_fields(self, result: Dict[str, Any], query: str) -> Dict[str, Any]:
        # Ensure all required fields are present with valid defaults
        required_fields = {
            "needs_rag": False,
            "needs_stock_data": False, 
            "stock_symbol": "NVDA",
            "reasoning": "Auto-completed missing fields"
        }
        
        # Fill in any missing fields
        for field, default_value in required_fields.items():
            if field not in result:
                logger.warning(f"Missing field '{field}', using default: {default_value}")
                result[field] = default_value
        
        # Validate data types
        result["needs_rag"] = bool(result["needs_rag"])
        result["needs_stock_data"] = bool(result["needs_stock_data"])
        result["stock_symbol"] = str(result["stock_symbol"]).upper()
        result["reasoning"] = str(result["reasoning"])
        
        return result

    def _parse_classification_response(self, response: str) -> Dict[str, Any]:
        # Parse LLM JSON response with enhanced error handling and field completion
        try:
            # Clean response (remove markdown, extra text)
            response = response.strip()
            
            # Remove common markdown formatting
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            
            # Try to extract JSON from response if it contains extra text
            import re
            
            # Look for JSON object pattern
            json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
            json_matches = re.findall(json_pattern, response, re.DOTALL)
            
            if json_matches:
                # Use the first/longest JSON match
                json_str = max(json_matches, key=len)
                result = json.loads(json_str)
            else:
                # Try parsing the entire response as JSON
                result = json.loads(response)
            
            # Validate that it's a dictionary
            if not isinstance(result, dict):
                raise ValueError("Response is not a JSON object")
            
            return result
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"JSON parsing failed: {e}")
            logger.error(f"Raw response was: {response}")
            
            # Try to extract fields manually using regex as last resort
            return self._extract_fields_with_regex(response)
    
    def _extract_fields_with_regex(self, response: str) -> Dict[str, Any]:
        #Last resort: extract fields using regex when JSON parsing fails
        import re
        
        logger.info("Attempting regex field extraction as fallback...")
        
        result = {
            "needs_rag": False,
            "needs_stock_data": False,
            "stock_symbol": "NVDA", 
            "reasoning": "Regex extraction fallback"
        }
        
        # Extract needs_rag
        rag_match = re.search(r'"?needs_rag"?\s*:\s*(true|false)', response, re.IGNORECASE)
        if rag_match:
            result["needs_rag"] = rag_match.group(1).lower() == "true"
        
        # Extract needs_stock_data
        stock_match = re.search(r'"?needs_stock_data"?\s*:\s*(true|false)', response, re.IGNORECASE)
        if stock_match:
            result["needs_stock_data"] = stock_match.group(1).lower() == "true"
        
        # Extract stock_symbol
        symbol_match = re.search(r'"?stock_symbol"?\s*:\s*"?([A-Z]{2,5})"?', response, re.IGNORECASE)
        if symbol_match:
            result["stock_symbol"] = symbol_match.group(1).upper()
        
        # Extract reasoning
        reasoning_match = re.search(r'"?reasoning"?\s*:\s*"([^"]+)"', response)
        if reasoning_match:
            result["reasoning"] = reasoning_match.group(1)
        
        logger.info(f"Regex extraction result: {result}")
        return result
    
    def _apply_safety_checks(self, query: str, result: Dict[str, Any]) -> Dict[str, Any]:
        # Enhanced safety checks with specific focus on revenue/financial data
        query_lower = query.lower()
        
        # CRITICAL: Revenue/earnings/financial data should ALWAYS use RAG
        financial_data_keywords = [
            "revenue", "earnings", "profit", "income", "sales", 
            "financial statements", "income statement", "balance sheet",
            "annual", "quarterly", "last year", "fiscal year",
            "what was", "historical", "reported", "annual report", 
            "quarterly report", "10-k", "10-q", "risk factors", "business segments",
            "growth rates", "fundamentals", "strategy", "past", "previous", "filing"

        ]
        
        # Historical time indicators that suggest document data
        historical_indicators = [
            "last year", "previous year", "fiscal", "annual", "quarterly",
            "was", "reported", "historical", "past", "year ending"
        ]
        
        # Critical RAG triggers - document analysis
        critical_rag_keywords = [
            "10-k", "10k", "annual report", "risk factors", "risks",
            "business segments", "revenue breakdown", "financial statements",
            "strategy", "competitive", "management discussion", "md&a",
            "business model", "operations", "fundamentals"
        ]
        
        # Critical stock triggers - real-time market data only
        critical_stock_keywords = [
            "current price", "stock price now", "today's price", "live price",
            "current market cap", "trading volume today", "price right now",
            "real-time", "intraday", "current valuation", "current stock price",
            "live", "now", "today", "live valuation", "current volume",
            "price movement today", "what is", "present", "right now"

        ]
        
        # Check for financial data - should trigger RAG
        has_financial_data = any(keyword in query_lower for keyword in financial_data_keywords)
        has_historical_indicator = any(indicator in query_lower for indicator in historical_indicators)
        
        if (has_financial_data or has_historical_indicator) and not result["needs_rag"]:
            logger.warning(f"Safety check: Query contains financial/historical data keywords but RAG=False. Overriding to True.")
            result["needs_rag"] = True
            result["reasoning"] += " [Auto-corrected: Financial/historical data requires document analysis]"
        
        # Check for critical RAG keywords
        has_critical_rag = any(keyword in query_lower for keyword in critical_rag_keywords)
        if has_critical_rag and not result["needs_rag"]:
            logger.warning(f"Safety check: Query contains critical RAG keywords but RAG=False. Overriding to True.")
            result["needs_rag"] = True
            result["reasoning"] += " [Auto-corrected: RAG required for document analysis]"
        
        # Check for critical stock keywords - should ONLY trigger stock API
        has_critical_stock = any(keyword in query_lower for keyword in critical_stock_keywords)
        if has_critical_stock and not result["needs_stock_data"]:
            logger.warning(f"Safety check: Query contains critical stock keywords but stock_data=False. Overriding to True.")
            result["needs_stock_data"] = True
            result["reasoning"] += " [Auto-corrected: Stock API required for real-time market data]"
        
        # Special case: "current market cap" needs stock API, but "market cap" analysis might need RAG
        if "current market cap" in query_lower or "live market cap" in query_lower:
            result["needs_stock_data"] = True
        
        # If neither tool is selected, default based on query type
        if not result["needs_rag"] and not result["needs_stock_data"]:
            # If it looks like a price query, use stock API
            if any(word in query_lower for word in ["price", "cost", "worth", "trading"]):
                result["needs_stock_data"] = True
                result["reasoning"] += " [Auto-corrected: Price query defaulting to Stock API]"
            else:
                # Otherwise default to RAG for financial analysis
                result["needs_rag"] = True
                result["reasoning"] += " [Auto-corrected: Defaulting to RAG for financial queries]"
        
        return result
    
    def _fallback_classification(self, query: str) -> Dict[str, Any]:
        # Enhanced rule-based fallback with better revenue/financial data detection
        query_lower = query.lower()
        
        # Financial/document data keywords (should trigger RAG)
        financial_keywords = [
           "revenue", "earnings", "profit", "income", "sales", 
            "financial statements", "income statement", "balance sheet",
            "annual", "quarterly", "last year", "fiscal year",
            "what was", "historical", "reported", "annual report", 
            "quarterly report", "10-k", "10-q", "risk factors", "business segments",
            "growth rates", "fundamentals", "strategy", "past", "previous", "filing"
        ]
        
        # Real-time market data keywords (should trigger stock API)
        market_keywords = [
            "current price", "stock price now", "today's price", "live price",
            "current market cap", "trading volume today", "price right now",
            "real-time", "intraday", "current valuation", "current stock price",
            "live", "now", "today", "live valuation", "current volume",
            "price movement today", "what is", "present", "right now"
        ]
        
        # Historical indicators (should trigger RAG)
        historical_indicators = [
            "last year", "previous year", "fiscal", "annual", "quarterly",
            "was", "reported", "historical", "past", "year ending"
        ]
        
        # Determine needs
        needs_rag = any(keyword in query_lower for keyword in financial_keywords)
        needs_stock = any(keyword in query_lower for keyword in market_keywords)
        
        # If query has historical context, prefer RAG
        if any(indicator in query_lower for indicator in historical_indicators):
            needs_rag = True
            logger.info("Fallback: Detected historical context, enabling RAG")
        
        # Special handling for revenue queries
        if "revenue" in query_lower:
            needs_rag = True
            logger.info("Fallback: Revenue query detected, enabling RAG")
        
        # If current/now/today mentioned with price, enable stock API
        current_indicators = ["current", "now", "today", "live", "real-time"]
        price_indicators = ["price", "cost", "worth", "market cap"]
        if (any(curr in query_lower for curr in current_indicators) and 
            any(price in query_lower for price in price_indicators)):
            needs_stock = True
            logger.info("Fallback: Current price query detected, enabling Stock API")
        
        # If neither detected, default to RAG (safer for financial queries)
        if not needs_stock and not needs_rag:
            needs_rag = True
            logger.info("Fallback: No clear classification, defaulting to RAG")
        
        # Enhanced stock symbol extraction
        stock_symbol = self._extract_stock_symbol_intelligent(query_lower)
        
        # Note: Stock symbol is always extracted even for RAG-only queries
        # because it helps identify which company's documents to search
        
        return {
            "needs_rag": needs_rag,
            "needs_stock_data": needs_stock,
            "stock_symbol": stock_symbol,
            "reasoning": f"Fallback rule-based classification: RAG={needs_rag}, Stock={needs_stock}"
        }
    
    def _extract_stock_symbol_intelligent(self, query_lower: str) -> str:
        # Enhanced stock symbol extraction that handles any company
        
        # Known mappings (for quick lookup)
        company_to_symbol = {
            "nvidia": "NVDA", "nvda": "NVDA",
            "apple": "AAPL", "aapl": "AAPL", 
            "microsoft": "MSFT", "msft": "MSFT",
            "google": "GOOGL", "googl": "GOOGL", "alphabet": "GOOGL",
            "amazon": "AMZN", "amzn": "AMZN",
            "tesla": "TSLA", "tsla": "TSLA",
            "meta": "META", "facebook": "META",
            "netflix": "NFLX", "nflx": "NFLX",
            "salesforce": "CRM", "crm": "CRM",
            "oracle": "ORCL", "orcl": "ORCL",
            "infosys": "INFY", "infy": "INFY",
            "tcs": "TCS", "tata consultancy": "TCS",
            "wipro": "WIPRO", "reliance": "RELIANCE",
            "icici": "ICICIBANK", "hdfc": "HDFCBANK",
            "bharti airtel": "BHARTIARTL", "airtel": "BHARTIARTL",
            "itc": "ITC", "bajaj finance": "BAJFINANCE",
            "larsen": "LT", "l&t": "LT",
            "asian paints": "ASIANPAINT",
            "maruti": "MARUTI", "maruti suzuki": "MARUTI"
        }
        
        # First, check known mappings
        for company_name, symbol in company_to_symbol.items():
            if company_name in query_lower:
                logger.info(f"Found known company '{company_name}' → {symbol}")
                return symbol
        
        # Look for ticker symbols (2-5 capital letters)
        import re
        ticker_patterns = [
            r'\b([A-Z]{2,5})\b',  # Exact ticker symbols like NVDA, AAPL
            r'\b([A-Z][A-Z0-9]{1,4})\b'  # Mixed alphanumeric tickers
        ]
        
        for pattern in ticker_patterns:
            matches = re.findall(pattern, query_lower.upper())
            if matches:
                # Filter out common false positives
                false_positives = ['API', 'CEO', 'CFO', 'USA', 'NYSE', 'PDF', 'SEC', 'IPO', 'ETF']
                valid_tickers = [match for match in matches if match not in false_positives]
                if valid_tickers:
                    logger.info(f"Extracted ticker symbol: {valid_tickers[0]}")
                    return valid_tickers[0]
        
        # Try to extract company name and let the LLM help
        # Look for patterns like "price of XYZ" or "XYZ stock" or "XYZ company"
        company_patterns = [
            r'(?:price of|stock of|shares of)\s+([a-zA-Z\s]+?)(?:\s|$)',
            r'([a-zA-Z\s]+?)\s+(?:stock|price|shares|company)',
            r'([a-zA-Z]{3,})\s+(?:current|today|now)',
        ]
        
        for pattern in company_patterns:
            matches = re.findall(pattern, query_lower, re.IGNORECASE)
            if matches:
                company_name = matches[0].strip()
                # Clean up the company name
                company_name = re.sub(r'\b(stock|price|current|today|now|company|ltd|limited|inc|corp)\b', '', company_name).strip()
                if len(company_name) > 2:
                    logger.info(f"Extracted company name: '{company_name}' - will need manual symbol lookup")
                    # For unknown companies, we can return the company name and let downstream handle it
                    # Or we could make an API call to get the symbol, but that's complex
                    return company_name.upper().replace(' ', '')[:5]  # Simple fallback
        
        # Default fallback
        logger.warning("Could not extract stock symbol, defaulting to NVDA")
        return "NVDA"
