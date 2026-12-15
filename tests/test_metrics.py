from pathlib import Path

import pytest

from tools import metrics as M

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_startup"

SALES = b"""invoice_id,customer_id,issued_date,amount_eur,status
I1,A,2026-01-05,100.00,paid
I2,B,2026-01-09,100.00,paid
I3,A,2026-02-03,150.00,paid
I4,B,2026-02-04,50.00,paid
I5,C,2026-02-20,999.00,void
I6,A,2026-03-01,140.00,paid
I7,C,2026-03-02,100.00,paid
"""

USERS = b"""user_id,signup_date,last_active_date
U1,2026-01-01,2026-03-30
U2,2026-01-15,2026-02-01
U3,2026-03-20,2026-03-21
U4,2025-12-01,2026-03-02
"""


@pytest.fixture
def sales():
    return M.load_table("sales.csv", SALES)


@pytest.fixture
def users():
    return M.load_table("users.csv", USERS)


def test_monthly_revenue_excludes_void(sales):
    series, excluded = M.monthly_revenue(sales)
    assert dict(series) == {"2026-01": 200.0, "2026-02": 200.0, "2026-03": 240.0}
    assert excluded == 1


def test_growth_three_definitions(sales):
    assert M.growth(sales, "average_mom").value == pytest.approx((0.0 + 0.2) / 2)
    assert M.growth(sales, "latest_mom").value == pytest.approx(0.2)
    assert M.growth(sales, "cagr").value == pytest.approx((240 / 200) ** 0.5 - 1, abs=1e-6)
    r = M.growth(sales)
    assert r.details["max_mom"] == {"month": "2026-03", "rate": 0.2}
    assert r.lines == [2, 8] and r.source == "sales.csv" and len(r.source_sha256) == 64
    assert any("Mean of 2 rates" in s for s in r.steps)


def test_growth_rejects_unknown_definition(sales):
    with pytest.raises(M.MetricError):
        M.growth(sales, "vibes")


def test_missing_column_is_explained():
    t = M.load_table("x.csv", b"date,value\n2026-01-01,1\n")
    with pytest.raises(M.MetricError, match="no column"):
        M.growth(t)


def test_revenue_periods(sales):
    assert M.revenue(sales).value == 240.0
    assert M.revenue(sales, "total").value == 640.0


def test_customers_and_churn(sales):
    assert M.paying_customers(sales).value == 2  # A, C in March
    assert M.paying_customers(sales, "2026-02").value == 2  # void invoice of C ignored
    # Feb: lost 0 of {A,B}; Mar: lost B of {A,B} = 50%
    assert M.churn(sales, "latest_monthly_logo").value == pytest.approx(0.5)
    assert M.churn(sales).value == pytest.approx(0.25)


def test_customer_retention(sales):
    assert M.customer_retention(sales, "2026-01", 2).value == pytest.approx(0.5)
    with pytest.raises(M.MetricError):
        M.customer_retention(sales, "2026-03", 1)


def test_users(users):
    assert M.signups(users).value == 4
    assert M.signups(users, as_of="2026-01-31").value == 3
    r = M.active_users(users, as_of="2026-03-30", window_days=30)
    assert r.value == 3  # U1, U3, U4 (window 2026-03-01..2026-03-30)
    assert r.details["window"] == ["2026-03-01", "2026-03-30"]
    # cohort older than 60 days on 2026-03-30: U1, U2, U4; active: U1, U4
    assert M.user_retention(users, "2026-03-30", min_age_days=60).value == pytest.approx(2 / 3)


def test_demo_data_matches_planted_facts():
    s = M.load_table(DEMO / "sales.csv")
    u = M.load_table(DEMO / "users.csv")
    g = M.growth(s, "average_mom")
    assert g.value == pytest.approx(0.12, abs=0.001)
    assert g.details["max_mom"]["rate"] == pytest.approx(0.40, abs=0.001)
    assert M.revenue(s).value == 60686.0
    assert M.paying_customers(s).value > 400
    assert M.churn(s).value < 0.03
    assert 9700 <= M.signups(u).value < 10000
    assert 2000 <= M.active_users(u, as_of="2026-11-30").value <= 2200
