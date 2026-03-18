from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from fastapi import FastAPI
import yfinance as yf
import threading
import time
import requests
from fastapi.responses import HTMLResponse

app = FastAPI()

latest_data = {}
accuracy_log = []
model = None
previous_nifty = None


# ✅ TRAIN MODEL
def train_model():
    global model

    nifty = yf.download("^NSEI", period="3mo")
    sp500 = yf.download("^GSPC", period="3mo")
    usd_inr = yf.download("INR=X", period="3mo")
    crude = yf.download("CL=F", period="3mo")

    df = pd.DataFrame()

    df['nifty_close'] = nifty['Close']
    df['us_return'] = sp500['Close'].pct_change()
    df['usd_return'] = usd_inr['Close'].pct_change()
    df['crude_return'] = crude['Close'].pct_change()

    df = df.ffill()

    df['target'] = (df['nifty_close'].shift(-1) > df['nifty_close']).astype(int)

    df = df.dropna()

    if len(df) < 10:
        print("Not enough data")
        return

    X = df[['us_return', 'usd_return', 'crude_return']]
    y = df['target']

    model = RandomForestClassifier()
    model.fit(X, y)

    print("Model trained!")


# ✅ TELEGRAM
def send_telegram(msg):
    TOKEN = "REPLACE_THIS"
    CHAT_ID = "REPLACE_THIS"

    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": msg})


# ✅ UPDATE DATA
def update_data():
    global latest_data, model, previous_nifty

    while True:

        if model is None:
            print("Model not ready yet...")
            time.sleep(5)
            continue

        try:
            nifty = yf.download("^NSEI", period="2d")
            sp500 = yf.download("^GSPC", period="2d")
            usd_inr = yf.download("INR=X", period="2d")
            crude = yf.download("CL=F", period="2d")

            nifty['Return'] = nifty['Close'].pct_change()
            sp500['Return'] = sp500['Close'].pct_change()
            usd_inr['Return'] = usd_inr['Close'].pct_change()
            crude['Return'] = crude['Close'].pct_change()

            us_move = sp500['Return'].iloc[-1].item()
            usd_move = usd_inr['Return'].iloc[-1].item()
            crude_move = crude['Return'].iloc[-1].item()
            nifty_last = nifty['Close'].iloc[-1].item()

            # ✅ STEP 1 — Update actual
            if previous_nifty is not None and len(accuracy_log) > 0:
                actual = "UP" if nifty_last > previous_nifty else "DOWN"
                accuracy_log[-1]["actual"] = actual
                print("Updated actual:", actual)

            # ✅ STEP 2 — ML input
            input_data = pd.DataFrame([{
                "us_return": us_move,
                "usd_return": usd_move,
                "crude_return": crude_move
            }])

            pred = model.predict(input_data)[0]
            prediction = "UP" if pred == 1 else "DOWN"

            prob = model.predict_proba(input_data)[0][1]
            confidence = round(prob * 100, 2)

            # ✅ STEP 3 — Store prediction
            accuracy_log.append({
                "prediction": prediction,
                "actual": None
            })

            # ✅ STEP 4 — UI data
            latest_data = {
                "prediction": prediction,
                "confidence": confidence,
                "us_change": us_move,
                "usd_inr_change": usd_move,
                "crude_change": crude_move,
                "nifty_last": nifty_last
            }

            print("Updated:", latest_data)

            # ✅ STEP 5 — Update reference
            previous_nifty = nifty_last

            send_telegram(f"{prediction} | {confidence}%")

        except Exception as e:
            print("Error:", e)

        time.sleep(300)

def calculate_accuracy():
    correct = 0
    total = 0

    for item in accuracy_log:
        if item["actual"] is not None:
            total += 1
            if item["prediction"] == item["actual"]:
                correct += 1

    if total == 0:
        return 0

    return round((correct / total) * 100, 2)


# ✅ CALL ORDER (IMPORTANT)
train_model()
threading.Thread(target=update_data, daemon=True).start()


@app.get("/predict")
def predict():
    return latest_data


@app.get("/history")
def history():
    nifty = yf.download("^NSEI", period="5d")
    usd = yf.download("INR=X", period="5d")
    crude = yf.download("CL=F", period="5d")

    def get_close(data):
        close = data['Close']

        # If multi-column, select correct column
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        return [float(x) for x in close]

    return {
        "dates": nifty.index.strftime("%Y-%m-%d").tolist(),
        "nifty": get_close(nifty),
        "usd": get_close(usd),
        "crude": get_close(crude)
    }


@app.get("/accuracy")
def accuracy():
    return {"accuracy": calculate_accuracy()}

# ✅ UI FIXED
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
    body { background:#0f172a; color:white; text-align:center; }
    .card { padding:20px; margin:50px auto; width:400px; background:#1e293b; border-radius:10px;}
    .up { color:green; }
    .down { color:red; }
    </style>
    </head>

    <body>
        <div class="card">
            <h2 id="prediction">Loading...</h2>
            <h3 id="confidence"></h3>
            <div id="accuracy"></div>
            <canvas id="niftyChart"></canvas>
        </div>

        <script>
        async function fetchData(){
    const res = await fetch('/predict');
    const data = await res.json();

    if(!data.prediction) return;

    let p = document.getElementById("prediction");
    p.innerText = data.prediction;

    p.className = data.prediction === "UP" ? "up" : "down";

    document.getElementById("confidence").innerText =
        "Confidence: " + data.confidence + "%";

    // ✅ NEW
    const accRes = await fetch('/accuracy');
    const accData = await accRes.json();

    document.getElementById("accuracy").innerText =
        "Accuracy: " + accData.accuracy + "%";
}

        setInterval(fetchData,3000);
        fetchData();

        async function loadChart(){
            const res = await fetch('/history');
            const data = await res.json();

            new Chart(document.getElementById('niftyChart'), {
    type: 'line',
    data: {
        labels: data.dates,
        datasets: [
            {
                label: 'NIFTY',
                data: data.nifty,
                borderColor: '#22c55e',
                yAxisID: 'y1',
                tension: 0.4
            },
            {
                label: 'USD/INR',
                data: data.usd,
                borderColor: '#3b82f6',
                yAxisID: 'y2',
                tension: 0.4
            },
            {
                label: 'Crude Oil',
                data: data.crude,
                borderColor: '#f59e0b',
                yAxisID: 'y2',
                tension: 0.4
            }
        ]
    },
    options: {
        plugins: {
            legend: {
                labels: { color: 'white' }
            }
        },
        scales: {
            y1: {
                type: 'linear',
                position: 'left',
                ticks: { color: '#22c55e' }
            },
            y2: {
                type: 'linear',
                position: 'right',
                ticks: { color: '#3b82f6' },
                grid: { drawOnChartArea: false }
            },
            x: {
                ticks: { color: 'white' }
            }
        }
    }
});
        }

        loadChart();
        </script>
    </body>
    </html>
    """