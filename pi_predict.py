"""Raspberry Pi side: sensor messages -> model inputs -> DO estimate.
Run live:   python pi_predict.py          (needs: pip install paho-mqtt, and a Mosquitto broker)
Test only:  python pi_predict.py --demo   (simulated sensor data, no broker)"""
import json, sys, time, collections, statistics
import numpy as np, pandas as pd, joblib
from datetime import datetime, timedelta

MODEL = joblib.load("do_model_final.joblib")        # the file you trained in Colab
TOPIC = "aquamind/T1/telemetry"                     # ESP32 publishes here

class Tank:
    def __init__(self):
        self.readings = []                          # sensor messages for the current hour
        self.prev_hour = None                       # last hour's (temp, ph), for the "change" inputs
        self.do_queue = collections.deque(maxlen=3) # MEASURED DO only: (timestamp, mg/L) from reagent test or farmer
        self.feeds, self.water_changes = [], []     # feeding times; (time, percent) water changes

    # ---- data in --------------------------------------------------------------------------
    def add_sensor(self, msg):                      # msg = {"ts": "...", "temp_c": 27.5, "ph": 8.1}
        t, p = msg.get("temp_c"), msg.get("ph")
        if t is None or p is None or not (10 <= t <= 40) or not (4 <= p <= 11):
            return False                            # validation: reject impossible values
        self.readings.append((datetime.fromisoformat(msg["ts"]), t, p)); return True

    def add_measured_do(self, ts, value):           # called by the reagent-test result or the dashboard entry
        if 0 < value <= 20: self.do_queue.append((ts, value)); return True
        return False

    # ---- build the 12 model inputs --------------------------------------------------------
    def features(self, now):
        if len(self.readings) < 10 or not self.do_queue: return None, "not enough data (need sensor readings and one measured DO)"
        temp = statistics.median(r[1] for r in self.readings); ph = statistics.median(r[2] for r in self.readings)
        pt, pp = self.prev_hour or (temp, ph)
        q = list(self.do_queue); last_ts, last_do = q[-1]
        hours = (q[-1][0] - q[0][0]).total_seconds() / 3600
        slope = (q[-1][1] - q[0][1]) / hours if len(q) >= 2 and hours > 0 else 0.0
        age = (now - last_ts).total_seconds() / 60
        since_feed = min(1440, (now - max(self.feeds)).total_seconds() / 60) if self.feeds else 1440
        f24 = sum(1 for f in self.feeds if now - timedelta(hours=24) < f <= now)
        wc24 = sum(p for t, p in self.water_changes if now - timedelta(hours=24) < t <= now)
        hr = now.hour + now.minute / 60
        row = dict(last_do=last_do, slope_per_h=slope, mean_3=float(np.mean([v for _, v in q])), temp_c=temp,
                   temp_change_1h=temp - pt, ph=ph, ph_change_1h=ph - pp, hour_sin=np.sin(2*np.pi*hr/24),
                   hour_cos=np.cos(2*np.pi*hr/24), min_since_feed=since_feed, feeds_last_24h=f24, water_change_pct_24h=wc24)
        return row, age

    def close_hour(self):                           # call at the end of each hour
        if self.readings:
            self.prev_hour = (statistics.median(r[1] for r in self.readings), statistics.median(r[2] for r in self.readings))
        self.readings = []

def estimate(tank, now):
    row, age = tank.features(now)
    if row is None: return {"status": "no_estimate", "reason": age}
    X = pd.DataFrame([row])[MODEL["features"]]
    out = {k: round(float(row["last_do"] + MODEL[m].predict(X)[0]), 2) for k, m in (("est_do", "mid"), ("low", "lo"), ("high", "hi"))}
    out.update(model_id=MODEL["model_id"], timestamp=now.isoformat(timespec="minutes"), last_do=row["last_do"], do_age_min=round(age))
    # rules that sit AROUND the model
    flags = []
    if age > 120: flags.append("STALE_LAST_DO: model was trained on 1-hour-old readings, request a reagent test")
    if abs(row["ph_change_1h"]) > 0.5: flags.append("SUDDEN_PH_CHANGE: request a reagent test")
    out["flags"] = flags; out["status"] = "ok"
    return out

# ---- live MQTT loop -------------------------------------------------------------------------
def run_live():
    import paho.mqtt.client as mqtt
    tank = Tank(); state = {"hour": datetime.now().hour}
    def on_message(client, userdata, m):
        if tank.add_sensor(json.loads(m.payload)) is False: print("rejected bad reading"); return
        now = datetime.now()
        if now.hour != state["hour"]:               # new hour: make an estimate, then reset the buffer
            print(estimate(tank, now)); tank.close_hour(); state["hour"] = now.hour
    c = mqtt.Client(); c.on_message = on_message; c.connect("localhost", 1883); c.subscribe(TOPIC); c.loop_forever()

# ---- demo with simulated sensors ------------------------------------------------------------
def demo():
    tank = Tank(); t0 = datetime(2026, 12, 27, 2, 0)
    tank.add_measured_do(t0 - timedelta(hours=3), 6.9); tank.add_measured_do(t0 - timedelta(hours=2), 6.5); tank.add_measured_do(t0 - timedelta(hours=1), 6.2)
    tank.feeds.append(t0 - timedelta(hours=8)); tank.water_changes.append((t0 - timedelta(hours=30), 20))
    for hour in range(2):                           # two hours of fake ESP32 messages, one per minute
        for minute in range(60):
            ts = t0 + timedelta(hours=hour, minutes=minute)
            tank.add_sensor({"ts": ts.isoformat(), "temp_c": 27.0 + 0.2*hour, "ph": 7.9 - 0.1*hour})
        print(estimate(tank, t0 + timedelta(hours=hour + 1))); tank.close_hour()
    print("bad reading accepted?", tank.add_sensor({"ts": t0.isoformat(), "temp_c": -127, "ph": 7.8}))

if __name__ == "__main__":
    demo() if "--demo" in sys.argv else run_live()
