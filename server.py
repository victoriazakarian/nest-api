from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import jwt
from datetime import datetime, timedelta, timezone
from typing import List, Optional
import math
import copy

app = FastAPI()
security = HTTPBearer()

SECRET = "supersecretkey"


# =========================
# AUTH
# =========================

class LoginData(BaseModel):
    username: str
    password: str


USER = {
    "username": "admin",
    "password": "1234"
}


@app.post("/login")
def login(data: LoginData):
    if data.username != USER["username"] or data.password != USER["password"]:
        raise HTTPException(status_code=401, detail="Wrong credentials")

    token = jwt.encode(
        {
            "user": data.username,
            "exp": datetime.now(timezone.utc) + timedelta(hours=2)
        },
        SECRET,
        algorithm="HS256"
    )

    return {"token": token}


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    try:
        payload = jwt.decode(token, SECRET, algorithms=["HS256"])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


# =========================
# BUSINESS MODELS
# =========================

class CostComponentIn(BaseModel):
    name: str
    amount: float
    cost_type: str = "fixed"
    category: str = "general"
    notes: str = ""


class BusinessOptionIn(BaseModel):
    name: str
    revenue_per_unit: float = 0.0
    expected_volume: float = 0.0
    description: str = ""
    cost_components: List[CostComponentIn] = Field(default_factory=list)


class AnalyzeIn(BaseModel):
    option_a: BusinessOptionIn
    option_b: BusinessOptionIn


class CostComponent:
    def __init__(self, name: str, amount: float, cost_type: str = "fixed", category: str = "general", notes: str = ""):
        self.name = name
        self.amount = amount
        self.cost_type = cost_type
        self.category = category
        self.notes = notes

    def cost_at(self, x: float) -> float:
        if self.cost_type == "fixed":
            return self.amount
        if self.cost_type == "variable":
            return self.amount * x
        return self.amount


class BusinessOption:
    def __init__(self, name: str, revenue_per_unit: float = 0.0, expected_volume: float = 0.0,
                 description: str = "", cost_components: Optional[List[CostComponent]] = None):
        self.name = name
        self.revenue_per_unit = revenue_per_unit
        self.expected_volume = expected_volume
        self.description = description
        self.cost_components = cost_components or []

    def total_revenue(self, x: float) -> float:
        return self.revenue_per_unit * x

    def total_cost(self, x: float) -> float:
        return sum(c.cost_at(x) for c in self.cost_components)

    def profit(self, x: float) -> float:
        return self.total_revenue(x) - self.total_cost(x)

    def cost_per_unit(self, x: float) -> float:
        if x == 0:
            return float("inf")
        return self.total_cost(x) / x

    def margin(self, x: float) -> float:
        rev = self.total_revenue(x)
        if rev == 0:
            return 0.0
        return (self.profit(x) / rev) * 100.0

    def cost_breakdown(self, x: float):
        total = self.total_cost(x)
        rows = []
        for c in self.cost_components:
            amt = c.cost_at(x)
            pct = (amt / total * 100.0) if total > 0 else 0.0
            rows.append((c.name, c.category, amt, pct))
        return sorted(rows, key=lambda r: r[2], reverse=True)


# =========================
# NUMERICAL HELPERS
# =========================

DEFAULT_TOL = 1e-8
DEFAULT_MAX_ITER = 200
SCAN_STEPS = 4000


def _safe(val):
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def _normalize_zero(v, eps=1e-14):
    if v is None:
        return None
    return 0.0 if abs(v) < eps else v


def _same_root(a, b, tol=1e-6):
    return abs(a - b) <= tol


def _unique_sorted_roots(roots, tol=1e-6):
    clean = []
    for r in sorted(roots):
        if _safe(r) is None:
            continue
        if not clean or not _same_root(r, clean[-1], tol):
            clean.append(float(r))
    return clean


def _result_better(candidate, best, err_tie_tol=1e-12):
    if candidate is None:
        return False
    if best is None:
        return True
    _, c_itr, c_err, _ = candidate
    _, b_itr, b_err, _ = best
    if c_err < b_err - err_tie_tol:
        return True
    if abs(c_err - b_err) <= err_tie_tol and c_itr < b_itr:
        return True
    return False


def choose_best_method(results, err_tie_tol=1e-12):
    best_name = None
    best_data = None
    for name, data in results.items():
        root, itr, err, status = data
        if status != "Success" or root is None or err is None:
            continue
        if _result_better(data, best_data, err_tie_tol):
            best_name = name
            best_data = data
    return best_name, best_data


def bisection(f, a, b, tol=DEFAULT_TOL, max_iter=DEFAULT_MAX_ITER):
    fa, fb = _normalize_zero(f(a)), _normalize_zero(f(b))
    if fa is None or fb is None:
        return None, 0, None, "Failed"
    if abs(fa) < tol:
        return a, 0, abs(fa), "Success"
    if abs(fb) < tol:
        return b, 0, abs(fb), "Success"
    if fa * fb > 0:
        return None, 0, None, "No bracket"
    c = a
    for i in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = _normalize_zero(f(c))
        if fc is None:
            return None, i, None, "Failed"
        if abs(fc) < tol or abs(b - a) < tol:
            return c, i, abs(fc), "Success"
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    last = _normalize_zero(f(c))
    return c, max_iter, abs(last) if last is not None else None, "Max iter"


def _numerical_derivative(f, x, h=1e-5):
    fph = _normalize_zero(f(x + h))
    fmh = _normalize_zero(f(x - h))
    if fph is None or fmh is None:
        return None
    return (fph - fmh) / (2 * h)


def newton(f, x0, tol=DEFAULT_TOL, max_iter=DEFAULT_MAX_ITER):
    if x0 is None:
        return None, 0, None, "No start"
    curr = float(x0)
    for i in range(1, max_iter + 1):
        fv = _normalize_zero(f(curr))
        if fv is None:
            return None, i, None, "Failed"
        dfv = _numerical_derivative(f, curr)
        if dfv is None or abs(dfv) < 1e-14:
            return None, i, None, "Zero deriv"
        nxt = curr - fv / dfv
        if _safe(nxt) is None or abs(nxt) > 1e9:
            return None, i, None, "Diverged"
        fnxt = _normalize_zero(f(nxt))
        if fnxt is None:
            return None, i, None, "Failed"
        if abs(nxt - curr) < tol and abs(fnxt) < tol:
            return nxt, i, abs(fnxt), "Success"
        curr = nxt
    fv = _normalize_zero(f(curr))
    return curr, max_iter, abs(fv) if fv is not None else None, "Max iter"


def secant(f, x0, x1, tol=DEFAULT_TOL, max_iter=DEFAULT_MAX_ITER):
    if x0 is None or x1 is None:
        return None, 0, None, "No start"
    x0 = float(x0)
    x1 = float(x1)
    fx0 = _normalize_zero(f(x0))
    fx1 = _normalize_zero(f(x1))
    if fx0 is None or fx1 is None:
        return None, 0, None, "Failed"
    for i in range(1, max_iter + 1):
        denom = fx1 - fx0
        if abs(denom) < 1e-15:
            return None, i, None, "Zero denom"
        nxt = x1 - fx1 * (x1 - x0) / denom
        if _safe(nxt) is None or abs(nxt) > 1e9:
            return None, i, None, "Diverged"
        fnxt = _normalize_zero(f(nxt))
        if fnxt is None:
            return None, i, None, "Failed"
        if abs(nxt - x1) < tol and abs(fnxt) < tol:
            return nxt, i, abs(fnxt), "Success"
        x0, fx0 = x1, fx1
        x1, fx1 = nxt, fnxt
    return x1, max_iter, abs(fx1) if fx1 is not None else None, "Max iter"


def brent(f, a, b, tol=DEFAULT_TOL, max_iter=DEFAULT_MAX_ITER):
    fa, fb = _normalize_zero(f(a)), _normalize_zero(f(b))
    if fa is None or fb is None:
        return None, 0, None, "Failed"
    if abs(fa) < tol:
        return a, 0, abs(fa), "Success"
    if abs(fb) < tol:
        return b, 0, abs(fb), "Success"
    if fa * fb > 0:
        return None, 0, None, "No bracket"
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa
    c, fc = a, fa
    mflag = True
    d = None
    s = b
    for i in range(1, max_iter + 1):
        if abs(b - a) < tol or abs(fb) < tol:
            return b, i, abs(fb), "Success"
        if fa != fc and fb != fc:
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:
            if abs(fb - fa) < 1e-15:
                s = (a + b) / 2
            else:
                s = b - fb * (b - a) / (fb - fa)
        cond1 = not (min(a, b) < s < max(a, b))
        cond2 = mflag and abs(s - b) >= abs(b - c) / 2
        cond3 = (not mflag) and (d is not None) and abs(s - b) >= abs(c - d) / 2
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and (d is not None) and abs(c - d) < tol
        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = (a + b) / 2
            mflag = True
        else:
            mflag = False
        fs = _normalize_zero(f(s))
        if fs is None:
            return None, i, None, "Failed"
        d = c
        c, fc = b, fb
        if fa * fs < 0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa
    return b, max_iter, abs(fb), "Max iter"


def bisection_newton(f, a, b, tol=DEFAULT_TOL, max_iter=DEFAULT_MAX_ITER):
    fa, fb = _normalize_zero(f(a)), _normalize_zero(f(b))
    if fa is None or fb is None:
        return None, 0, None, "Failed"
    if abs(fa) < tol:
        return a, 0, abs(fa), "Success"
    if abs(fb) < tol:
        return b, 0, abs(fb), "Success"
    if fa * fb > 0:
        return None, 0, None, "No bracket"

    bisect_phases = max_iter // 3
    curr = (a + b) / 2.0
    for i in range(1, bisect_phases + 1):
        curr = (a + b) / 2.0
        fc = _normalize_zero(f(curr))
        if fc is None:
            return None, i, None, "Failed"
        if abs(fc) < tol or abs(b - a) < tol:
            return curr, i, abs(fc), "Success"
        if fa * fc < 0:
            b, fb = curr, fc
        else:
            a, fa = curr, fc

    total_itr = bisect_phases
    for j in range(1, max_iter - bisect_phases + 1):
        fv = _normalize_zero(f(curr))
        if fv is None:
            return None, total_itr + j, None, "Failed"
        dfv = _numerical_derivative(f, curr)
        if dfv is None or abs(dfv) < 1e-14:
            curr = (a + b) / 2.0
            continue
        nxt = curr - fv / dfv
        if nxt < a or nxt > b:
            nxt = (a + b) / 2.0
        fnxt = _normalize_zero(f(nxt))
        if fnxt is None:
            return None, total_itr + j, None, "Failed"
        if abs(nxt - curr) < tol and abs(fnxt) < tol:
            return nxt, total_itr + j, abs(fnxt), "Success"
        if fa * fnxt < 0:
            b, fb = nxt, fnxt
        else:
            a, fa = nxt, fnxt
        curr = nxt

    fv = _normalize_zero(f(curr))
    return curr, max_iter, abs(fv) if fv is not None else None, "Max iter"


def find_brackets(f, lo, hi, steps=SCAN_STEPS, zero_tol=1e-10):
    xs = [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]
    brackets = []
    exact = []

    prev_x = xs[0]
    prev_f = _normalize_zero(f(prev_x))
    if prev_f is not None and abs(prev_f) < zero_tol:
        exact.append(prev_x)

    for x in xs[1:]:
        fx = _normalize_zero(f(x))
        if fx is None:
            prev_x, prev_f = x, fx
            continue
        if abs(fx) < zero_tol:
            exact.append(x)
        if prev_f is not None and prev_f * fx < 0:
            brackets.append((prev_x, x))
        prev_x, prev_f = x, fx

    brackets_clean = []
    for a, b in brackets:
        add_it = True
        for aa, bb in brackets_clean:
            if abs(a - aa) < 1e-6 and abs(b - bb) < 1e-6:
                add_it = False
                break
        if add_it:
            brackets_clean.append((a, b))

    return brackets_clean, _unique_sorted_roots(exact)


def run_all_methods(f, lo, hi):
    brackets, exact = find_brackets(f, lo, hi)
    results = {}
    all_roots = []

    best_bis = None
    if brackets:
        for a, b in brackets:
            candidate = bisection(f, a, b)
            r, _, _, status = candidate
            if status == "Success" and r is not None:
                all_roots.append(r)
                if _result_better(candidate, best_bis):
                    best_bis = candidate
        results["Bisection"] = best_bis if best_bis else (None, 0, None, "No bracket")
    else:
        results["Bisection"] = (None, 0, None, "No bracket")

    best_brent = None
    if brackets:
        for a, b in brackets:
            candidate = brent(f, a, b)
            r, _, _, status = candidate
            if status == "Success" and r is not None:
                all_roots.append(r)
                if _result_better(candidate, best_brent):
                    best_brent = candidate
        results["Brent"] = best_brent if best_brent else (None, 0, None, "No bracket")
    else:
        results["Brent"] = (None, 0, None, "No bracket")

    best_newton = None
    newton_starts = [(a + b) / 2 for a, b in brackets] if brackets else [(lo + hi) / 2]
    for x0 in newton_starts:
        candidate = newton(f, x0)
        r, _, _, status = candidate
        if status == "Success" and r is not None and lo <= r <= hi:
            all_roots.append(r)
            if _result_better(candidate, best_newton):
                best_newton = candidate
    results["Newton"] = best_newton if best_newton else (None, 0, None, "Failed")

    best_secant = None
    secant_pairs = brackets if brackets else [((lo + hi) / 2 - 1.0, (lo + hi) / 2 + 1.0)]
    for x0, x1 in secant_pairs:
        candidate = secant(f, x0, x1)
        r, _, _, status = candidate
        if status == "Success" and r is not None and lo <= r <= hi:
            all_roots.append(r)
            if _result_better(candidate, best_secant):
                best_secant = candidate
    results["Secant"] = best_secant if best_secant else (None, 0, None, "Failed")

    best_hybrid = None
    if brackets:
        for a, b in brackets:
            candidate = bisection_newton(f, a, b)
            r, _, _, status = candidate
            if status == "Success" and r is not None:
                all_roots.append(r)
                if _result_better(candidate, best_hybrid):
                    best_hybrid = candidate
        results["Bisection-Newton"] = best_hybrid if best_hybrid else (None, 0, None, "No bracket")
    else:
        results["Bisection-Newton"] = (None, 0, None, "No bracket")

    all_roots.extend(exact)
    unique_roots = _unique_sorted_roots(all_roots, tol=1e-6)
    best_name, best = choose_best_method(results)
    return results, unique_roots, best_name, best


# =========================
# ENGINES
# =========================

class ComparisonEngine:
    def __init__(self, option_a: BusinessOption, option_b: BusinessOption):
        self.a = option_a
        self.b = option_b

    def profit_diff(self, x):
        return self.a.profit(x) - self.b.profit(x)

    def _scan_range(self):
        vol = max(self.a.expected_volume, self.b.expected_volume, 100)
        return 0.1, vol * 2.5

    def find_breakeven_a(self):
        lo, hi = self._scan_range()
        _, roots, _, _ = run_all_methods(self.a.profit, lo, hi)
        return roots[0] if roots else None

    def find_breakeven_b(self):
        lo, hi = self._scan_range()
        _, roots, _, _ = run_all_methods(self.b.profit, lo, hi)
        return roots[0] if roots else None

    def find_crossover(self):
        lo, hi = self._scan_range()
        return run_all_methods(self.profit_diff, lo, hi)

    def summary_at_volumes(self, vol_a, vol_b):
        pa = self.a.profit(vol_a)
        pb = self.b.profit(vol_b)
        better = self.a.name if pa >= pb else self.b.name
        return {
            "vol_a": vol_a,
            "vol_b": vol_b,
            "profit_a": pa,
            "profit_b": pb,
            "margin_a": self.a.margin(vol_a),
            "margin_b": self.b.margin(vol_b),
            "cost_per_unit_a": self.a.cost_per_unit(vol_a),
            "cost_per_unit_b": self.b.cost_per_unit(vol_b),
            "better": better,
        }


class RecommendationEngine:
    def __init__(self, engine: ComparisonEngine):
        self.eng = engine

    def generate(self, crossover_roots, be_a, be_b, vol_a, vol_b):
        a, b = self.eng.a, self.eng.b
        s = self.eng.summary_at_volumes(vol_a, vol_b)
        pa, pb = s["profit_a"], s["profit_b"]
        lines = []

        better_name = a.name if pa >= pb else b.name
        worse_name = b.name if pa >= pb else a.name

        lines.append(
            f"{a.name} at volume {vol_a:,.1f}: profit ${pa:,.2f}. "
            f"{b.name} at volume {vol_b:,.1f}: profit ${pb:,.2f}."
        )
        lines.append(f"→ {better_name} shows higher profit at its expected volume.")

        if be_a:
            lines.append(f"{a.name} breaks even at {be_a:,.1f} units.")
        else:
            lines.append(f"{a.name} does not break even in the modelled range.")

        if be_b:
            lines.append(f"{b.name} breaks even at {be_b:,.1f} units.")
        else:
            lines.append(f"{b.name} does not break even in the modelled range.")

        ref_vol = max(vol_a, vol_b)
        if crossover_roots:
            r = crossover_roots[0]
            if r < ref_vol:
                lines.append(
                    f"The options cross at {r:,.1f} units — below expected volume. "
                    f"{better_name} is superior at the current scale."
                )
            else:
                lines.append(
                    f"Options cross at {r:,.1f} units — above expected volume. "
                    f"At lower volumes {worse_name} may be safer."
                )
        else:
            lines.append(f"{better_name} is dominant across the entire modelled range.")

        bd_a = a.cost_breakdown(vol_a)
        if bd_a:
            top = bd_a[0]
            lines.append(
                f"Biggest cost driver for {a.name}: {top[0]} "
                f"(${top[2]:,.2f}, {top[3]:.1f}% of total cost)."
            )

        bd_b = b.cost_breakdown(vol_b)
        if bd_b:
            top = bd_b[0]
            lines.append(
                f"Biggest cost driver for {b.name}: {top[0]} "
                f"(${top[2]:,.2f}, {top[3]:.1f}% of total cost)."
            )

        lines.append(f"Profit margins — {a.name}: {s['margin_a']:.1f}%  |  {b.name}: {s['margin_b']:.1f}%.")
        lines.append(f"\nRecommendation: choose {better_name}.")
        return "\n".join(lines)


# =========================
# HELPERS
# =========================

def to_business_option(data: BusinessOptionIn) -> BusinessOption:
    return BusinessOption(
        name=data.name,
        revenue_per_unit=data.revenue_per_unit,
        expected_volume=data.expected_volume,
        description=data.description,
        cost_components=[
            CostComponent(
                name=c.name,
                amount=c.amount,
                cost_type=c.cost_type,
                category=c.category,
                notes=c.notes,
            )
            for c in data.cost_components
        ],
    )


# =========================
# PROTECTED ENDPOINT
# =========================

@app.post("/analyze")
def analyze(payload: AnalyzeIn, _user=Depends(verify_token)):
    opt_a = to_business_option(payload.option_a)
    opt_b = to_business_option(payload.option_b)

    engine = ComparisonEngine(opt_a, opt_b)

    vol_a = max(opt_a.expected_volume, 0.1)
    vol_b = max(opt_b.expected_volume, 0.1)

    cr_results, cr_roots, best_name, best_cross = engine.find_crossover()
    be_a = engine.find_breakeven_a()
    be_b = engine.find_breakeven_b()
    s = engine.summary_at_volumes(vol_a, vol_b)

    lines = [
        f"Option A at volume:  {vol_a:,.1f} units",
        f"Option B at volume:  {vol_b:,.1f} units\n",
        f"{'':28s}  {opt_a.name:>14s}   {opt_b.name:>14s}",
        "─" * 60,
        f"{'Total revenue':28s}  ${opt_a.total_revenue(vol_a):>13,.2f}   ${opt_b.total_revenue(vol_b):>13,.2f}",
        f"{'Total cost':28s}  ${opt_a.total_cost(vol_a):>13,.2f}   ${opt_b.total_cost(vol_b):>13,.2f}",
        f"{'Profit':28s}  ${s['profit_a']:>13,.2f}   ${s['profit_b']:>13,.2f}",
        f"{'Margin (%)':28s}  {s['margin_a']:>13.1f}%   {s['margin_b']:>13.1f}%",
        f"{'Cost per unit ($)':28s}  ${s['cost_per_unit_a']:>13,.2f}   ${s['cost_per_unit_b']:>13,.2f}",
        "─" * 60,
        f"{'Better option':28s}  {s['better']:>29s}",
    ]

    if cr_roots:
        lines.append(f"{'Crossover point':28s}  {cr_roots[0]:>28.1f} units")
    if be_a is not None:
        lines.append(f"{'Break-even ' + opt_a.name:28s}  {be_a:>28.1f} units")
    if be_b is not None:
        lines.append(f"{'Break-even ' + opt_b.name:28s}  {be_b:>28.1f} units")

    recommendation_text = RecommendationEngine(engine).generate(
        cr_roots, be_a, be_b, vol_a, vol_b
    )

    return {
        "profit_a": s["profit_a"],
        "profit_b": s["profit_b"],
        "better": s["better"],
        "crossover": f"{cr_roots[0]:,.1f} units" if cr_roots else "Not found",
        "be_a": f"{be_a:,.1f} units" if be_a is not None else "—",
        "be_b": f"{be_b:,.1f} units" if be_b is not None else "—",
        "comparison_text": "\n".join(lines),
        "recommendation_text": recommendation_text,
        "method_results": {
            name: {
                "root": root,
                "iterations": itr,
                "error": err,
                "status": status,
            }
            for name, (root, itr, err, status) in cr_results.items()
        },
        "crossover_roots": cr_roots,
        "best_method": best_name,
    }


@app.get("/")
def root():
    return {"message": "API is working"}