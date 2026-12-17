"""Reproduce the ozone illustration offline with Python 3.9+.

Data: R datasets::airquality, New York, May-September 1973.
https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html
Ozone (NY State Department of Conservation) is the 13:00-15:00 mean at
Roosevelt Island. The National Weather Service observations are wind at
LaGuardia Airport (mean of 07:00 and 10:00) and solar radiation at Central
Park (08:00-12:00). Availability at noon and report choice are hypothetical.
The CSV is the Rdatasets export (empty fields are missing, rownames index days):
https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/airquality.csv

All logs are natural. Validation loss is -log p(flag | observed ozone band).
The gain is the reduction from the pooled flag loss on that same day.
All models use May-July frequencies held fixed for both validation months.
"""
import csv
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from math import exp, isclose, log
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
REPORTS = ("wind", "solar")
LABELS = {1: ("all",), 2: ("<=50", ">50"), 3: ("<=25", "(25,50]", ">50")}


def read_days():
    source = ROOT / "airquality.csv"
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != "65d2c4afd976c169af9bb0bd97e9e78e1e8a185f1b52e2e3153e30f90c7fb5f8":
        raise ValueError("The airquality.csv snapshot differs from the reference export.")
    with source.open(encoding="ascii", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 153
    days = []
    for j, row in enumerate(data):
        day = date(1973, int(row["Month"]), int(row["Day"]))
        assert day == date(1973, 5, 1) + timedelta(days=j)
        if any(row[k] == "" for k in ("Ozone", "Wind", "Solar.R")):
            continue
        days.append((day, int(row["Ozone"]), int(float(row["Wind"]) < 10),
                     int(float(row["Solar.R"]) > 200)))
    assert Counter(d.month for d, *_ in days) == {5: 24, 6: 9, 7: 26, 8: 23, 9: 29}
    return days


def cell(row, k, report):
    _, ppb, wind, solar = row
    band = int(k >= 2 and ppb > 50) + int(k == 3 and ppb > 25)
    return band, (wind, solar)[report]


def fit(train, k, report):
    joint = Counter(cell(row, k, report) for row in train)
    assert len(joint) == 2 * k  # both outcomes in every band, no smoothing
    bands = [joint[b, 0] + joint[b, 1] for b in range(k)]
    flags = [sum(joint[b, y] for b in range(k)) for y in range(2)]
    losses, gains = {}, {}
    for (b, y), n in joint.items():
        losses[b, y] = -log(n / bands[b])
        gains[b, y] = -log(flags[y] / len(train)) - losses[b, y]
        # Bayes identity: the same ratio scores the state with vs without a flag.
        posterior_gain = log(n / flags[y]) - log(bands[b] / len(train))
        assert isclose(gains[b, y], posterior_gain, abs_tol=1e-14)
    info = mean(gains[cell(row, k, report)] for row in train)
    return joint, losses, gains, info


def save(name, header, records):
    with (OUT / ("ozone_" + name + ".csv")).open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(records)


def ozone():
    """Write cell counts, held-out daily scores, model summaries and changes."""
    days = read_days()
    train = [row for row in days if row[0].month <= 7]
    test = [row for row in days if row[0].month >= 8]
    assert (len(train), len(test)) == (59, 52)
    counts, daily, summary, comparison = [], [], [], []
    info, loss, gain, prob = {}, {}, {}, {}
    for k in LABELS:
        for i, report in enumerate(REPORTS):
            joint, L, G, info[k, i] = fit(train, k, i)
            observed = Counter(cell(row, k, i) for row in test)
            for b, label in enumerate(LABELS[k]):
                counts.append((k, label, report, joint[b, 0], joint[b, 1],
                               observed[b, 0], observed[b, 1]))
            if k == 3:
                # Coarsening the training joint distribution must exactly recover Z.
                binary = Counter(cell(row, 2, i) for row in train)
                for y in (0, 1):
                    assert joint[0, y] + joint[1, y] == binary[0, y]
                    assert joint[2, y] == binary[1, y]
            for row in test:
                d = row[0]
                b, y = cell(row, k, i)
                loss[k, i, d], gain[k, i, d] = L[b, y], G[b, y]
                daily.append((d, k, LABELS[k][b], report, y, L[b, y], G[b, y]))
        prob[k] = 1 / (1 + exp(-2 * (info[k, 0] - info[k, 1])))
        scores = [mean(gain[k, i, row[0]] for row in test) for i in range(2)]
        summary.append((k, info[k, 0], info[k, 1], prob[k], *scores, mean(scores)))
    assert prob[2] > 0.5 > prob[3]
    for period, months in [("August", (8,)), ("September", (9,)), ("Both", (8, 9))]:
        dates = [row[0] for row in test if row[0].month in months]
        for name, indices in [("wind", (0,)), ("solar", (1,)), ("equal", (0, 1))]:
            # Equal weight per day and per report. Pool days, not monthly means.
            l = [mean(loss[k, i, d] for d in dates for i in indices) for k in (1, 2, 3)]
            g = [mean(gain[k, i, d] for d in dates for i in indices) for k in (2, 3)]
            dl, dg = l[2] - l[1], g[1] - g[0]
            assert isclose(dl, -dg, abs_tol=1e-14)
            comparison.append((period, len(dates), name, *l, dl, *g, dg))
            if name == "equal":
                print("Ozone", period, len(dates), "days, change in mean gain (3-2)", dg)
    OUT.mkdir(exist_ok=True)
    save("counts", "bands ppb report train_0 train_1 validation_0 validation_1", counts)
    save("daily", "date bands ppb report flag loss gain_over_pooled", daily)
    save("summary", "bands I_wind I_solar P_wind_for_row_target gain_wind gain_solar gain_equal", summary)
    save("monthly", "period days report loss_1 loss_2 loss_3 loss_3_minus_2 "
         "gain_2 gain_3 gain_3_minus_2", comparison)
    print("Ozone conditional information within binary bands (wind, solar)",
          info[3, 0] - info[2, 0], info[3, 1] - info[2, 1])
    print("Ozone predicted wind shares (pooled, binary, three-band targets)", *prob.values())


if __name__ == "__main__":
    ozone()
