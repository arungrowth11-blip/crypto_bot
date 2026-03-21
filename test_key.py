import ccxt

exchange = ccxt.binance({
    'apiKey': '2s8doE4tJDJOBUq3VgYaXkSPEP0FCat47uoD9bKCPj9VKjmyBd2Xw9EHDzog1CMN',
    'secret': 'ZmnRB88SgCM7kuskVnxzyZDVNIC9GAiQNsynz83zBaqjX1NmfJpE6dwS8BF8sVHY',
    'options': {'defaultType': 'future'}
})

try:
    ticker = exchange.fetch_ticker('BTC/USDT')
    print("✅ API key works!")
    print(f"BTC/USDT: {ticker['last']}")
except Exception as e:
    print("❌ API key failed:")
    print(e)