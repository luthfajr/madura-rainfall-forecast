# Download daily NASA POWER data for one point
import requests, pandas as pd

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
SITES = {  # coordinates from the paper's Table 1
    "bangkalan": (-7.0284, 112.7431), "sampang": (-7.1919, 113.2512),
    "pamekasan": (-7.1620, 113.4847), "sumenep": (-6.9139, 113.9173),
}

def download_power(lat, lon, start="20130101", end="20231231",
                   params="PRECTOTCORR,RH2M,T2M,WS2M"):
    r = requests.get(POWER_URL, timeout=120, params=dict(
        parameters=params, community="AG", latitude=lat, longitude=lon,
        start=start, end=end, format="JSON"))
    r.raise_for_status()                                  # fail loudly on HTTP errors
    df = pd.DataFrame(r.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")  # "20130101" -> date
    df.index.name = "date"
    return df.replace(-999.0, float("nan"))               # -999 = missing in POWER
