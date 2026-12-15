"""Generate the fictional Tallyroot demo data (deterministic, seed 2026).

Tallyroot is a made-up B2B invoicing tool. Nothing here describes a real company.

Planted facts (see PROJECT_BRIEF section 8):
- Revenue: one month at +40% MoM, average MoM growth 12.0% over Dec 2025 - Nov 2026.
- Users: about 9,800 sign-ups, about 2,100 active in the last 30 days.
- Monthly logo churn about 2% (true claim "below 3%").

Writes sales.csv and users.csv next to this file and prints the summary
numbers used to write deck.txt.

    python data/demo_startup/generate.py
"""

from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 2026
AS_OF = dt.date(2026, 11, 30)

MONTHS = [(2025, 12)] + [(2026, m) for m in range(1, 12)]
START_REVENUE = 18_000
# 11 month-over-month rates; mean = 12.0 %, one month at 40 %.
MOM_RATES = [0.08, 0.10, 0.40, 0.06, 0.09, 0.11, 0.07, 0.10, 0.12, 0.09, 0.10]
AVG_PRICE = 150.0
CHURN_RATE = 0.02

TOTAL_SIGNUPS = 9_812
ACTIVE_TARGET = 2_104


def days_in_month(y: int, m: int) -> int:
    nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
    return (nxt - dt.date(y, m, 1)).days


def gen_sales(rng: random.Random) -> list[dict]:
    targets = [START_REVENUE]
    for r in MOM_RATES:
        targets.append(round(targets[-1] * (1 + r)))

    rows: list[dict] = []
    customers: list[str] = []
    next_id = 1
    inv = 1
    for (y, m), target in zip(MONTHS, targets):
        n = round(target / AVG_PRICE)
        if customers:
            n_churn = max(1, round(CHURN_RATE * len(customers)))
            for c in rng.sample(customers, n_churn):
                customers.remove(c)
        while len(customers) < n:
            customers.append(f"C{next_id:04d}")
            next_id += 1
        # Split the target exactly: equal shares in cents, remainder on the first customers.
        cents = target * 100
        base, rem = divmod(cents, len(customers))
        dim = days_in_month(y, m)
        month_rows = []
        for i, c in enumerate(sorted(customers)):
            amount = (base + (1 if i < rem else 0)) / 100
            day = rng.randint(1, dim)
            month_rows.append((dt.date(y, m, day), c, amount, "paid"))
        # A few voided invoices: must be excluded by the revenue tools.
        for _ in range(rng.randint(2, 5)):
            c = rng.choice(customers)
            month_rows.append((dt.date(y, m, rng.randint(1, dim)), c, round(rng.uniform(80, 400), 2), "void"))
        month_rows.sort()
        for d, c, amount, status in month_rows:
            rows.append(
                {"invoice_id": f"INV-{inv:05d}", "customer_id": c, "issued_date": d.isoformat(), "amount_eur": f"{amount:.2f}", "status": status}
            )
            inv += 1
    return rows


def gen_users(rng: random.Random) -> list[dict]:
    # Sign-ups from Jun 2025 to Nov 2026, growing over time.
    start = dt.date(2025, 6, 1)
    span = (AS_OF - start).days
    signups = sorted(start + dt.timedelta(days=int(span * (rng.random() ** 0.6))) for _ in range(TOTAL_SIGNUPS))
    window_start = AS_OF - dt.timedelta(days=29)  # active = last activity within 30 days (Nov 1 - Nov 30)

    recent = [i for i, d in enumerate(signups) if d >= window_start]
    older = [i for i, d in enumerate(signups) if d < window_start]
    active = set(recent) | set(rng.sample(older, ACTIVE_TARGET - len(recent)))

    rows = []
    for i, d in enumerate(signups):
        if i in active:
            lo = max(d, window_start)
            last = lo + dt.timedelta(days=rng.randint(0, (AS_OF - lo).days))
        else:
            hi = window_start - dt.timedelta(days=1)
            last = d + dt.timedelta(days=rng.randint(0, max(0, (hi - d).days)))
        rows.append(
            {
                "user_id": f"U{i + 1:05d}",
                "signup_date": d.isoformat(),
                "last_active_date": last.isoformat(),
                "plan": rng.choices(["free", "starter", "pro"], weights=[70, 22, 8])[0],
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rng = random.Random(SEED)
    sales = gen_sales(rng)
    users = gen_users(rng)
    write_csv(HERE / "sales.csv", sales)
    write_csv(HERE / "users.csv", users)
    print(f"sales.csv: {len(sales)} invoices; users.csv: {len(users)} users")


if __name__ == "__main__":
    main()
