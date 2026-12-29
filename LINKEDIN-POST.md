# LinkedIn post — SolarCast AI (Window C, 2026-12-29)

☀️ I built SolarCast AI — it tells a rooftop-solar home in Pakistan how much electricity tomorrow's sun will actually give, hour by hour, with an honest uncertainty range instead of a single guess.

The problem I kept seeing: families with 5 kW on the roof still guess when to run the washing machine, water pump, iron or geyser. Guess wrong and you import expensive grid units. Guess right and that load is effectively free.

So I built the full forecasting system myself, in pure Python (zero pip installs):

🔭 Clear-sky solar physics from first principles — declination, hour angle, air mass, heat derate for our summers
🤖 Two ML models implemented from scratch — ridge regression and histogram gradient boosting — blended with a weight tuned on a calibration slice
📏 A calibrated 80% prediction band, so the answer is "1.9–2.5 kW at noon", not false precision
🏠 An advice engine: best heavy-load window, battery simulation, expected grid import

Measured on a held-out future time slice (2,625 hours the model never saw; seeded synthetic data, clearly labelled in the repo):
• MAE 0.026 kW · RMSE 0.058 kW · daytime MAPE 5.34% · R² 0.994
• 63.5% lower RMSE than persistence ("same hour yesterday"), 57.8% lower than a scaled clear-sky baseline
• 80% band coverage: 80.5% in daytime — the range means what it says
• Tomorrow's example forecast: 15.57 kWh, heavy loads best 11:00 AM – 2:00 PM

36 unit tests, a 4-language dashboard (English | اردو | العربية | 中文 with RTL), and complete code — everything is open:

👉 https://github.com/AhmadFarazKha/solarcast-ai

This is the kind of applied ML I love: physics + machine learning + a decision a real family makes every day. Next step is connecting a real weather feed and inverter data.

I'm Ahmad Faraz Khan, Senior Full-Stack AI Engineer based in Islamabad, open to AI/ML Engineer, Machine Learning Engineer, Data Scientist and Applied AI roles — remote worldwide, and on-site/hybrid in Islamabad, Rawalpindi and across Pakistan. If your team is building energy, forecasting or intelligent automation products, let's talk.

#MachineLearning #SolarEnergy #Forecasting #Python #ArtificialIntelligence #RenewableEnergy #DataScience #TimeSeries #EnergyTech #Pakistan #Islamabad #CleanEnergy #MLOps #AppliedAI #SmartGrid #BatteryStorage #OpenSource #AIEngineer #RemoteWork #TechForGood
