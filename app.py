import json
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from datetime import date, datetime
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="Roth Conversion Optimizer (Starter + JSON Mode)", layout="wide")

# ------------------------------
# Helpers
# ------------------------------
def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()

def year_of_age(dob: date, target_age: int) -> int:
    return dob.year + target_age

def age_on_12_31(dob: date, year: int) -> int:
    return year - dob.year

def rmd_start_age_from_dob(dob: date) -> int:
    # SECURE 2.0 simplified: age 73 if DOB in 1951–1959; 75 if 1960+
    return 75 if dob.year >= 1960 else 73

def bracket_tax(taxable: float, brackets: List[Dict[str, float]]) -> float:
    tax = 0.0
    last_top = 0.0
    remaining = max(0.0, taxable)
    for b in brackets:
        rate = float(b['rate'])
        top = b.get('top', None)
        if top is None:
            tax += remaining * rate
            remaining = 0.0
            break
        width = max(0.0, top - last_top)
        chunk = min(remaining, width)
        if chunk > 0:
            tax += chunk * rate
            remaining -= chunk
        last_top = top
        if remaining <= 0:
            break
    return max(0.0, tax)

def qdi_ltcg_tax(qdi: float, ltcg: float, ordinary_taxable_before_pref: float, qdi_brackets: List[Dict[str, float]]) -> float:
    pref = max(0.0, qdi + ltcg)
    tax = 0.0
    base = max(0.0, ordinary_taxable_before_pref)
    remaining = pref
    for b in qdi_brackets:
        rate = float(b['rate'])
        top = b.get('top', None)
        upper = float('inf') if top is None else float(top)
        band_room = upper - base if np.isfinite(upper) else float('inf')
        chunk = min(remaining, max(0.0, band_room))
        if chunk > 0:
            tax += chunk * rate
            remaining -= chunk
            base += chunk
        if remaining <= 0:
            break
    return max(0.0, tax)

def ss_taxable_amount(filing_status: str, ss_total: float, provisional_income: float, ss_params: Dict) -> float:
    base = ss_params['base_amounts'][filing_status]
    adj = ss_params['adjusted_base_amounts'][filing_status]
    if provisional_income <= base:
        return 0.0
    if provisional_income <= adj:
        return min(0.5 * (provisional_income - base), 0.5 * ss_total)
    part_above_adj = provisional_income - adj
    taxable = min(0.85 * ss_total, 0.85 * part_above_adj + 0.5 * (adj - base))
    return max(0.0, taxable)

def ensure_year(table_by_year: Dict[str, any], year: int) -> any:
    years = sorted([int(y) for y in table_by_year.keys()])
    chosen = None
    for y in years:
        if y <= year:
            chosen = y
        else:
            break
    if chosen is None:
        chosen = years[0]
    return table_by_year[str(chosen)]

def rmd_divisor(ul_table: List[Dict[str, float]], age: int) -> Optional[float]:
    for x in ul_table:
        if int(x['age']) == int(age):
            return float(x['divisor'])
    lower = [x for x in ul_table if int(x['age']) <= int(age)]
    if not lower:
        return None
    nearest = max(lower, key=lambda z: int(z['age']))
    return float(nearest['divisor'])

def irmaa_surcharge_for_year(magi_lookback: float, filing_status: str, irmaa_year_table: Dict[str, List[Dict[str, float]]]) -> Tuple[float, float]:
    tiers = irmaa_year_table[filing_status]
    chosen_b = 0.0
    chosen_d = 0.0
    for tier in tiers:
        top = tier.get('top_MAGI', None)
        if top is None or magi_lookback <= float(top):
            chosen_b = float(tier.get('part_b_surcharge', 0.0))
            chosen_d = float(tier.get('part_d_surcharge', 0.0))
            break
    return chosen_b, chosen_d

# ------------------------------
# Core projection
# ------------------------------
@dataclass
class Policy:
    brackets_by_year: Dict[str, List[Dict[str, float]]]
    std_deduction_by_year: Dict[str, Dict[str, float]]
    qdi_brackets_by_year: Dict[str, List[Dict[str, float]]]
    ss_params: Dict[str, Dict[str, float]]
    rmd_uniform_life: List[Dict[str, float]]
    irmaa_by_year: Dict[str, Dict[str, List[Dict[str, float]]]]

@dataclass
class Inputs:
    as_of_tax_year: int
    filing_status: str
    primary_dob: date
    spouse_dob: Optional[date]
    current_balances: Dict[str, float]
    growth: Dict[str, float]
    baseline_income: Dict[str, float]
    ss_rules: Dict[str, Dict[str, float]]
    state_tax_rate: float
    live_to_age: int
    include_part_d: bool
    bracket_cap_dollars: Optional[float]
    opt_min_years: int
    opt_max_years: int

def run_projection(inputs: Inputs, policy: Policy, schedule: Dict[int, float]) -> Dict:
    trad = float(inputs.current_balances.get('trad_ira', 0.0))
    roth = float(inputs.current_balances.get('roth_ira', 0.0))
    taxable_bal = float(inputs.current_balances.get('taxable', 0.0))

    start_year = inputs.as_of_tax_year
    end_year = year_of_age(inputs.primary_dob, inputs.live_to_age)
    years = list(range(start_year, end_year + 1))

    records = []
    agi_by_year = {}

    for year in years:
        age_p = age_on_12_31(inputs.primary_dob, year)
        age_s = age_on_12_31(inputs.spouse_dob, year) if inputs.spouse_dob else None
        on_medicare_p = age_p >= 65
        on_medicare_s = (age_s is not None and age_s >= 65)

        trad *= (1.0 + inputs.growth.get('trad_ira_nominal_growth_rate', 0.03))
        roth *= (1.0 + inputs.growth.get('roth_ira_nominal_growth_rate', 0.03))
        taxable_bal *= (1.0 + inputs.growth.get('taxable_nominal_growth_rate', 0.03))

        rmd = 0.0
        rmd_age = rmd_start_age_from_dob(inputs.primary_dob)
        if age_p >= rmd_age:
            divisor = rmd_divisor(policy.rmd_uniform_life, age_p)
            if divisor:
                rmd = min(trad, trad / divisor)
                trad -= rmd
                taxable_bal += rmd  # assume retained

        conv = float(schedule.get(year, 0.0))
        conv = max(0.0, min(conv, trad))
        trad -= conv
        roth += conv

        other_ord = float(inputs.baseline_income.get('ordinary_income', 0.0))
        qdi = float(inputs.baseline_income.get('qdi', 0.0))
        ltcg = float(inputs.baseline_income.get('ltcg', 0.0))
        tax_exempt_int = float(inputs.baseline_income.get('tax_exempt_interest', 0.0))

        ss_total = 0.0
        for who in ['primary', 'spouse']:
            rule = inputs.ss_rules.get(who, None)
            if not rule:
                continue
            start_age = int(rule.get('start_age', 999))
            monthly = float(rule.get('monthly_at_start', 0.0))
            if (who == 'primary' and age_p >= start_age) or (who == 'spouse' and age_s is not None and age_s >= start_age):
                ss_total += 12.0 * monthly

        agi_excl_ss = other_ord + rmd + conv
        provisional = agi_excl_ss + 0.5 * ss_total + tax_exempt_int
        ss_taxable = ss_taxable_amount(inputs.filing_status, ss_total, provisional, policy.ss_params)

        sd = ensure_year(policy.std_deduction_by_year, year)
        std_base = float(sd[inputs.filing_status])
        addl_65 = float(sd.get('addl_65_plus_per_person', 0.0))
        addl = 0.0
        if age_p >= 65:
            addl += addl_65
        if age_s is not None and age_s >= 65 and inputs.filing_status == 'MFJ':
            addl += addl_65
        standard_deduction = std_base + addl

        ordinary_taxable_before_pref = max(0.0, agi_excl_ss + ss_taxable - standard_deduction)

        brackets = ensure_year(policy.brackets_by_year, year)
        fed_ordinary_tax = bracket_tax(ordinary_taxable_before_pref, brackets)

        qdi_br = ensure_year(policy.qdi_brackets_by_year, year)
        fed_pref_tax = qdi_ltcg_tax(qdi, ltcg, ordinary_taxable_before_pref, qdi_br)

        state_taxable_base = ordinary_taxable_before_pref + qdi + ltcg
        state_tax = inputs.state_tax_rate * state_taxable_base

        agi = agi_excl_ss + ss_taxable + qdi + ltcg
        magi = agi + tax_exempt_int
        agi_by_year[year] = {'agi': agi, 'magi': magi}

        records.append({
            'year': year,
            'age_primary': age_p,
            'age_spouse': age_s,
            'on_medicare_primary': on_medicare_p,
            'on_medicare_spouse': on_medicare_s,
            'rmd': rmd,
            'conversion': conv,
            'ordinary_taxable_before_pref': ordinary_taxable_before_pref,
            'fed_ordinary_tax': fed_ordinary_tax,
            'fed_pref_tax': fed_pref_tax,
            'state_tax': state_tax,
            'ss_total': ss_total,
            'ss_taxable': ss_taxable,
            'qdi': qdi,
            'ltcg': ltcg,
            'agi': agi,
            'magi': magi,
            'ending_trad_ira': trad,
            'ending_roth_ira': roth,
            'ending_taxable': taxable_bal,
        })

    # IRMAA 2-year lookback
    for rec in records:
        y = rec['year']
        irmaa_year = ensure_year(policy.irmaa_by_year, y)
        lookback_y = y - 2
        magi_lb = agi_by_year.get(lookback_y, {'magi': 0.0})['magi']
        pb, pd = irmaa_surcharge_for_year(magi_lb, inputs.filing_status, irmaa_year)
        ppl = 0
        if rec['on_medicare_primary']:
            ppl += 1
        if inputs.filing_status == 'MFJ' and rec['on_medicare_spouse']:
            ppl += 1
        part_d = pd if inputs.include_part_d else 0.0
        total_irmaa = ppl * (pb + part_d)
        rec['irmaa_surcharges'] = total_irmaa
        rec['irmaa_per_person_part_b'] = pb
        rec['irmaa_per_person_part_d'] = part_d
        rec['irmaa_magi_lookback'] = magi_lb

    # Totals
    for rec in records:
        rec['federal_tax_total'] = rec['fed_ordinary_tax'] + rec['fed_pref_tax']
        rec['total_annual_cost'] = rec['federal_tax_total'] + rec['state_tax'] + rec['irmaa_surcharges']

    df = pd.DataFrame(records)
    lifetime = {
        'lifetime_tax_only': float(df['federal_tax_total'].sum() + df['state_tax'].sum()),
        'lifetime_irmaa_only': float(df['irmaa_surcharges'].sum()),
        'lifetime_total_cost_nominal': float(df['total_annual_cost'].sum()),
        'ending_trad_ira': float(df['ending_trad_ira'].iloc[-1]),
        'ending_roth_ira': float(df['ending_roth_ira'].iloc[-1]),
        'ending_taxable': float(df['ending_taxable'].iloc[-1]),
    }
    return {'yearly': df, 'lifetime': lifetime}

def build_equal_schedule(start_year: int, k_years: int, total_to_convert: float) -> Dict[int, float]:
    if k_years <= 0 or total_to_convert <= 0:
        return {}
    per_year = total_to_convert / k_years
    return {start_year + i: per_year for i in range(k_years)}

def build_bracket_fill_schedule(inputs: Inputs, policy: Policy, k_years: int, total_to_convert: float, bracket_rate: float):
    schedule = {}
    remaining = total_to_convert
    year = inputs.as_of_tax_year
    for i in range(k_years):
        if remaining <= 0:
            break
        tmp_sched = dict(schedule)
        tmp_sched[year] = 0.0
        sim = run_projection(inputs, policy, schedule=tmp_sched)
        df = sim['yearly']
        row = df[df['year'] == year].iloc[0]
        ordinary_before = float(row['ordinary_taxable_before_pref'])
        brackets = ensure_year(policy.brackets_by_year, year)
        target_top = None
        for b in brackets:
            if float(b['rate']) == float(bracket_rate):
                target_top = b.get('top', None)
                break
        headroom = (remaining / max(1, k_years - i)) if target_top is None else max(0.0, float(target_top) - ordinary_before)
        amt = min(remaining, max(0.0, headroom))
        schedule[year] = amt
        remaining -= amt
        year += 1
    while remaining > 0:
        schedule[year] = remaining
        remaining = 0
        year += 1
    return schedule

def optimize_k_with_candidates(inputs: Inputs, policy: Policy, min_k: int, max_k: int, total_to_convert: float, bracket_cap_rate: Optional[float], equalize: bool):
    baseline = run_projection(inputs, policy, schedule={})
    best_overall = None
    for k in range(min_k, max_k + 1):
        candidates = []
        if equalize:
            candidates.append(("equal", build_equal_schedule(inputs.as_of_tax_year, k, total_to_convert)))
        if bracket_cap_rate is not None:
            try:
                sched = build_bracket_fill_schedule(inputs, policy, k, total_to_convert, bracket_cap_rate)
                candidates.append(("bracket_cap", sched))
            except Exception:
                pass
        if not candidates:
            candidates.append(("equal", build_equal_schedule(inputs.as_of_tax_year, k, total_to_convert)))
        best_for_k = None
        for label, sched in candidates:
            res = run_projection(inputs, policy, schedule=sched)
            total = res['lifetime']['lifetime_total_cost_nominal']
            if (best_for_k is None) or (total < best_for_k[0]):
                best_for_k = (total, label, res, sched)
        if best_for_k is not None:
            total, label, res, sched = best_for_k
            if (best_overall is None) or (total < best_overall[0]):
                best_overall = (total, k, label, res, sched)
    if best_overall is None:
        return {'baseline': baseline, 'best': None}
    total, k, label, res, sched = best_overall
    return {'baseline': baseline, 'best': {'k': k, 'label': label, 'result': res, 'schedule': sched}}

# ------------------------------
# Default policy (DEMO ONLY!)
# ------------------------------
DEFAULT_POLICY = {
    "ordinary_brackets_by_year": {
        "2025": [
            {"rate": 0.10, "top": 22000},
            {"rate": 0.12, "top": 94000},
            {"rate": 0.22, "top": 201000},
            {"rate": 0.24, "top": 383000},
            {"rate": 0.32, "top": 400000},
            {"rate": 0.35, "top": 600000},
            {"rate": 0.37}
        ]
    },
    "std_deduction_by_year": {
        "2025": { "MFJ": 29500, "Single": 14750, "addl_65_plus_per_person": 1650 }
    },
    "qdi_ltcg_brackets_by_year": {
        "2025": [
            {"rate": 0.00, "top": 94000},
            {"rate": 0.15, "top": 583750},
            {"rate": 0.20}
        ]
    },
    "ss_taxation_params": {
        "base_amounts": {"MFJ": 32000, "Single": 25000},
        "adjusted_base_amounts": {"MFJ": 44000, "Single": 34000}
    },
    "rmd_uniform_lifetime_table": [
        {"age": 73, "divisor": 26.5},
        {"age": 74, "divisor": 25.5},
        {"age": 75, "divisor": 24.6},
        {"age": 76, "divisor": 23.7},
        {"age": 77, "divisor": 22.9},
        {"age": 78, "divisor": 22.0},
        {"age": 79, "divisor": 21.1},
        {"age": 80, "divisor": 20.2},
        {"age": 81, "divisor": 19.4},
        {"age": 82, "divisor": 18.5},
        {"age": 83, "divisor": 17.7},
        {"age": 84, "divisor": 16.8},
        {"age": 85, "divisor": 16.0},
        {"age": 86, "divisor": 15.2},
        {"age": 87, "divisor": 14.4},
        {"age": 88, "divisor": 13.7},
        {"age": 89, "divisor": 12.9},
        {"age": 90, "divisor": 12.2}
    ],
    "irmaa_by_year": {
        "2027": {
            "MFJ": [
                {"top_MAGI": 206000, "part_b_surcharge": 0, "part_d_surcharge": 0},
                {"top_MAGI": 258000, "part_b_surcharge": 800, "part_d_surcharge": 200},
                {"top_MAGI": 322000, "part_b_surcharge": 2000, "part_d_surcharge": 500},
                {"top_MAGI": 386000, "part_b_surcharge": 3200, "part_d_surcharge": 800},
                {"top_MAGI": 750000, "part_b_surcharge": 4000, "part_d_surcharge": 900},
                {"part_b_surcharge": 4500, "part_d_surcharge": 1000}
            ],
            "Single": [
                {"top_MAGI": 103000, "part_b_surcharge": 0, "part_d_surcharge": 0},
                {"top_MAGI": 129000, "part_b_surcharge": 800, "part_d_surcharge": 200},
                {"top_MAGI": 161000, "part_b_surcharge": 2000, "part_d_surcharge": 500},
                {"top_MAGI": 193000, "part_b_surcharge": 3200, "part_d_surcharge": 800},
                {"top_MAGI": 500000, "part_b_surcharge": 4000, "part_d_surcharge": 900},
                {"part_b_surcharge": 4500, "part_d_surcharge": 1000}
            ]
        }
    }
}

# ------------------------------
# UI Mode
# ------------------------------
st.title("Roth Conversion Optimizer")
st.markdown("""**Free demo for planning & education.** Not tax advice. Policy tables are **placeholders**—paste or upload official IRS/SSA tables for client use. IRMAA modeled as **surcharges only** with a 2-year lookback.""")

with st.sidebar:
    st.header("Mode & Client Profile")
    mode = st.radio("Mode", ["UI Mode", "JSON Prompt Mode"])

    filing_status = st.selectbox("Filing status", ["MFJ", "Single"], index=0)
    as_of_year = st.number_input("As-of tax year", min_value=2024, max_value=2100, value=2025, step=1)

    col1, col2 = st.columns(2)
    dob_primary = col1.text_input("Primary DOB (YYYY-MM-DD)", "1962-06-01")
    dob_spouse = None
    if filing_status == "MFJ":
        dob_spouse = col2.text_input("Spouse DOB (YYYY-MM-DD)", "1963-04-15")

    st.header("Balances (today)")
    trad_ira = st.number_input("Traditional IRA ($)", min_value=0.0, value=950000.0, step=1000.0, format="%.2f")
    roth_ira = st.number_input("Roth IRA ($)", min_value=0.0, value=0.0, step=1000.0, format="%.2f")
    taxable_bal = st.number_input("Taxable ($)", min_value=0.0, value=200000.0, step=1000.0, format="%.2f")

    st.header("Return Assumptions")
    gr_trad = st.number_input("Trad IRA nominal growth", min_value=0.0, max_value=0.20, value=0.03, step=0.005, format="%.3f")
    gr_roth = st.number_input("Roth IRA nominal growth", min_value=0.0, max_value=0.20, value=0.03, step=0.005, format="%.3f")
    gr_taxable = st.number_input("Taxable nominal growth", min_value=0.0, max_value=0.20, value=0.03, step=0.005, format="%.3f")

    st.header("Baseline Income (annual)")
    other_ord = st.number_input("Other ordinary income ($)", min_value=0.0, value=20000.0, step=1000.0, format="%.2f")
    qdi = st.number_input("Qualified dividends ($)", min_value=0.0, value=2000.0, step=500.0, format="%.2f")
    ltcg = st.number_input("Long-term capital gains ($)", min_value=0.0, value=0.0, step=500.0, format="%.2f")
    tax_exempt_int = st.number_input("Tax-exempt interest ($)", min_value=0.0, value=0.0, step=500.0, format="%.2f")

    st.header("Social Security")
    colA, colB = st.columns(2)
    ss_primary_age = int(colA.number_input("Primary SS start age", min_value=0, max_value=100, value=67, step=1))
    ss_primary_mo = float(colB.number_input("Primary monthly at start ($)", min_value=0.0, value=3300.0, step=50.0))
    ss_spouse_age = None
    ss_spouse_mo = None
    if filing_status == "MFJ":
        colC, colD = st.columns(2)
        ss_spouse_age = int(colC.number_input("Spouse SS start age", min_value=0, max_value=100, value=67, step=1))
        ss_spouse_mo = float(colD.number_input("Spouse monthly at start ($)", min_value=0.0, value=1700.0, step=50.0))

    st.header("Other Settings")
    state_tax_rate = st.number_input("State tax rate (as decimal)", min_value=0.0, max_value=0.20, value=0.00, step=0.005, format="%.3f")
    include_part_d = st.checkbox("Include IRMAA Part D surcharges", value=False)
    live_to_age = int(st.number_input("Live-to age", min_value=75, max_value=100, value=90, step=1))
    opt_min = int(st.number_input("Optimize: minimum conversion years", min_value=1, max_value=30, value=1, step=1))
    opt_max = int(st.number_input("Optimize: maximum conversion years", min_value=1, max_value=30, value=12, step=1))
    total_to_convert = st.number_input("Total amount to convert (target)", min_value=0.0, value=trad_ira, step=1000.0, format="%.2f")
    bracket_cap_rate = st.selectbox("Optional bracket cap (rate)", [None, 0.12, 0.22, 0.24, 0.32, 0.35, 0.37], index=3)

st.subheader("Policy Tables (JSON)")
st.caption("Demo values below are placeholders. Paste official tables or upload a JSON file. Future missing years will 'copy-forward' the latest available.")
DEFAULT_POLICY = DEFAULT_POLICY  # keep in scope
policy_json = st.text_area("Edit policy JSON", value=json.dumps(DEFAULT_POLICY, indent=2), height=260)
uploaded = st.file_uploader("...or upload policy.json", type=['json'])
if uploaded is not None:
    try:
        policy_json = uploaded.read().decode('utf-8')
    except Exception:
        st.error("Could not read uploaded file; falling back to text area.")

def parse_policy(policy_obj: Dict) -> Policy:
    return Policy(
        brackets_by_year=policy_obj["ordinary_brackets_by_year"],
        std_deduction_by_year=policy_obj["std_deduction_by_year"],
        qdi_brackets_by_year=policy_obj["qdi_ltcg_brackets_by_year"],
        ss_params=policy_obj["ss_taxation_params"],
        rmd_uniform_life=policy_obj["rmd_uniform_lifetime_table"] if isinstance(policy_obj["rmd_uniform_lifetime_table"], list) else policy_obj["rmd_uniform_lifetime_table"].get("age_factor_pairs", []),
        irmaa_by_year=policy_obj["irmaa_by_year"],
    )

if mode == "UI Mode":
    run_btn = st.button("Run optimization")
    if run_btn:
        try:
            pol_obj = json.loads(policy_json)
            policy = parse_policy(pol_obj)
        except Exception as e:
            st.error(f"Policy JSON error: {e}")
            st.stop()
        try:
            dob_p = parse_date(dob_primary)
            dob_s = parse_date(dob_spouse) if (filing_status == "MFJ" and dob_spouse) else None
        except Exception:
            st.error("Please enter DOBs as YYYY-MM-DD.")
            st.stop()

        inputs = Inputs(
            as_of_tax_year=int(as_of_year),
            filing_status=filing_status,
            primary_dob=dob_p,
            spouse_dob=dob_s,
            current_balances={'trad_ira': trad_ira, 'roth_ira': roth_ira, 'taxable': taxable_bal},
            growth={
                'trad_ira_nominal_growth_rate': gr_trad,
                'roth_ira_nominal_growth_rate': gr_roth,
                'taxable_nominal_growth_rate': gr_taxable
            },
            baseline_income={
                'ordinary_income': other_ord,
                'qdi': qdi,
                'ltcg': ltcg,
                'tax_exempt_interest': tax_exempt_int
            },
            ss_rules={
                'primary': {'start_age': ss_primary_age, 'monthly_at_start': ss_primary_mo},
                'spouse': {'start_age': ss_spouse_age, 'monthly_at_start': ss_spouse_mo} if (filing_status == "MFJ") else {}
            },
            state_tax_rate=state_tax_rate,
            live_to_age=live_to_age,
            include_part_d=include_part_d,
            bracket_cap_dollars=None,
            opt_min_years=opt_min,
            opt_max_years=opt_max
        )
        results = optimize_k_with_candidates(inputs, policy, inputs.opt_min_years, inputs.opt_max_years, total_to_convert, bracket_cap_rate if bracket_cap_rate else None, equalize=True)

        baseline = results['baseline']
        best = results['best']

        colL, colR = st.columns(2)
        with colL:
            st.markdown("### Baseline: RMD-only")
            bl = baseline['lifetime']
            st.metric("Lifetime total cost (tax + IRMAA + state)", f"${bl['lifetime_total_cost_nominal']:,.0f}")
            st.caption(f"Tax only: ${bl['lifetime_tax_only']:,.0f} · IRMAA only: ${bl['lifetime_irmaa_only']:,.0f}")
            st.caption(f"Ending Trad: ${bl['ending_trad_ira']:,.0f} · Roth: ${bl['ending_roth_ira']:,.0f} · Taxable: ${bl['ending_taxable']:,.0f}")
        with colR:
            if best is None:
                st.warning("No candidate schedules were evaluated.")
            else:
                st.markdown("### Best Conversion Plan")
                br = best['result']['lifetime']
                st.metric("Lifetime total cost (tax + IRMAA + state)", f"${br['lifetime_total_cost_nominal']:,.0f}")
                st.caption(f"Tax only: ${br['lifetime_tax_only']:,.0f} · IRMAA only: ${br['lifetime_irmaa_only']:,.0f}")
                st.caption(f"Ending Trad: ${br['ending_trad_ira']:,.0f} · Roth: ${br['ending_roth_ira']:,.0f} · Taxable: ${br['ending_taxable']:,.0f}")
                st.success(f"**Best number of conversion years: {best['k']} ({best['label']})**")

        if best is not None:
            bl_total = baseline['lifetime']['lifetime_total_cost_nominal']
            be_total = best['result']['lifetime']['lifetime_total_cost_nominal']
            delta = be_total - bl_total
            st.markdown(f"### Savings vs Baseline")
            if delta < 0:
                st.success(f"Estimated savings vs RMD-only: **${-delta:,.0f}**")
            else:
                st.warning(f"Estimated additional cost vs RMD-only: **${delta:,.0f}**")

            st.markdown("### Conversion Schedule (Best Plan)")
            sched_df = pd.DataFrame([{'year': y, 'convert': amt} for y, amt in best['schedule'].items()]).sort_values('year')
            st.dataframe(sched_df, use_container_width=True, hide_index=True)

        st.markdown("### Yearly Details (Best Plan)")
        if best is not None:
            df_best = best['result']['yearly']
            st.dataframe(df_best, use_container_width=True)
            csv_best = df_best.to_csv(index=False).encode('utf-8')
            st.download_button("Download Best Plan (CSV)", data=csv_best, file_name="best_plan_yearly.csv", mime="text/csv")

        st.markdown("### Yearly Details (Baseline RMD-only)")
        df_bl = baseline['yearly']
        st.dataframe(df_bl, use_container_width=True)
        csv_bl = df_bl.to_csv(index=False).encode('utf-8')
        st.download_button("Download Baseline (CSV)", data=csv_bl, file_name="baseline_rmd_only.csv", mime="text/csv")

        st.info("**Compliance**: Demo policy tables are placeholders. Update brackets, standard deduction, QDI/LTCG, RMD divisors, and IRMAA tiers annually. IRMAA shown is surcharges only.")

# ------------------------------
# JSON Prompt Mode
# ------------------------------
if mode == "JSON Prompt Mode":
    st.header("Paste JSON that matches your prompt spec")
    spec_default = {
      "as_of_tax_year": 2025,
      "filing_status": "MFJ",
      "primary": { "dob": "1962-06-01", "age": 63, "on_medicare": False, "medicare_part_d": False },
      "spouse":  { "dob": "1963-04-15", "age": 62, "on_medicare": False, "medicare_part_d": False },
      "current_balances": { "trad_ira": 950000, "roth_ira": 0, "taxable": 200000 },
      "return_assumptions": {
        "trad_ira_nominal_growth_rate": 0.03,
        "roth_ira_nominal_growth_rate": 0.03,
        "taxable_nominal_growth_rate": 0.03,
        "annual_inflation_for_brackets": 0.02,
        "discount_rate_for_NPV": 0.00
      },
      "income_by_year": [
        { "ordinary_income": 20000, "qdi": 2000, "ltcg": 0, "tax_exempt_interest": 0,
          "social_security": { "primary": {"start_age": 67, "monthly_at_start": 3300},
                               "spouse":  {"start_age": 67, "monthly_at_start": 1700} } }
      ],
      "deductions_and_taxes": {
        "use_standard_deduction": True,
        "state_tax_rate": 0.00,
        "qualified_dividend_and_ltcg_preference": True
      },
      "policy_tables": {
        "ordinary_brackets_by_year": DEFAULT_POLICY["ordinary_brackets_by_year"],
        "std_deduction_by_year":     DEFAULT_POLICY["std_deduction_by_year"],
        "qdi_ltcg_brackets_by_year": DEFAULT_POLICY["qdi_ltcg_brackets_by_year"],
        "ss_taxation_params":        DEFAULT_POLICY["ss_taxation_params"],
        "rmd_uniform_lifetime_table": { "age_factor_pairs": DEFAULT_POLICY["rmd_uniform_lifetime_table"] },
        "irmaa_by_year":             DEFAULT_POLICY["irmaa_by_year"],
        "medicare_base_premiums_by_year": { "2027": {"part_b_base": 0, "part_d_base": 0} }
      },
      "constraints_and_goals": {
        "live_to_age": 90,
        "optimize_over_conversion_years": { "min_years": 1, "max_years": 12 },
        "target_bracket_cap": 0.24,
        "target_irmaa_tier_cap": None,
        "equalize_conversions": True,
        "allow_conversions_past_RMD_age": True
      }
    }

    spec_text = st.text_area("Spec JSON", value=json.dumps(spec_default, indent=2), height=360)
    run_spec = st.button("Run JSON spec")

    def _convert_rmd_table(pt):
        if isinstance(pt, list):
            return pt
        if isinstance(pt, dict) and "age_factor_pairs" in pt:
            return pt["age_factor_pairs"]
        return []

    if run_spec:
        try:
            spec = json.loads(spec_text)
        except Exception as e:
            st.error({"error":"json_parse_error","detail":str(e)})
            st.stop()

        missing = []
        for k in ["as_of_tax_year","filing_status","primary","current_balances","return_assumptions","policy_tables","constraints_and_goals"]:
            if k not in spec:
                missing.append(k)
        if missing:
            st.error({"error":"missing_required_fields","fields":missing})
            st.stop()

        pt = spec["policy_tables"]
        try:
            policy = Policy(
                brackets_by_year=pt["ordinary_brackets_by_year"],
                std_deduction_by_year=pt["std_deduction_by_year"],
                qdi_brackets_by_year=pt["qdi_ltcg_brackets_by_year"],
                ss_params=pt["ss_taxation_params"],
                rmd_uniform_life=_convert_rmd_table(pt["rmd_uniform_lifetime_table"]),
                irmaa_by_year=pt["irmaa_by_year"],
            )
        except KeyError as e:
            st.error({"error":"missing_policy_tables_key","key":str(e)})
            st.stop()

        inc0 = (spec.get("income_by_year") or [{}])
        inc0 = inc0[0] if inc0 else {}
        ss_rules = {}
        ss_blob = inc0.get("social_security") or {}
        if "primary" in ss_blob:
            ss_rules["primary"] = {"start_age": ss_blob["primary"].get("start_age", 120),
                                   "monthly_at_start": ss_blob["primary"].get("monthly_at_start", 0.0)}
        if spec.get("filing_status") == "MFJ" and "spouse" in ss_blob:
            ss_rules["spouse"] = {"start_age": ss_blob["spouse"].get("start_age", 120),
                                  "monthly_at_start": ss_blob["spouse"].get("monthly_at_start", 0.0)}

        try:
            inp = Inputs(
                as_of_tax_year=int(spec["as_of_tax_year"]),
                filing_status=str(spec["filing_status"]),
                primary_dob=parse_date(spec["primary"]["dob"]),
                spouse_dob=parse_date(spec["spouse"]["dob"]) if (spec["filing_status"] == "MFJ" and "spouse" in spec) else None,
                current_balances={
                    'trad_ira': float(spec["current_balances"].get("trad_ira", 0.0)),
                    'roth_ira': float(spec["current_balances"].get("roth_ira", 0.0)),
                    'taxable': float(spec["current_balances"].get("taxable", 0.0)),
                },
                growth={
                    'trad_ira_nominal_growth_rate': float(spec["return_assumptions"].get("trad_ira_nominal_growth_rate", 0.03)),
                    'roth_ira_nominal_growth_rate': float(spec["return_assumptions"].get("roth_ira_nominal_growth_rate", 0.03)),
                    'taxable_nominal_growth_rate': float(spec["return_assumptions"].get("taxable_nominal_growth_rate", 0.03)),
                },
                baseline_income={
                    'ordinary_income': float(inc0.get("ordinary_income", 0.0)),
                    'qdi': float(inc0.get("qdi", 0.0)),
                    'ltcg': float(inc0.get("ltcg", 0.0)),
                    'tax_exempt_interest': float(inc0.get("tax_exempt_interest", 0.0)),
                },
                ss_rules=ss_rules,
                state_tax_rate=float(spec.get("deductions_and_taxes",{}).get("state_tax_rate", 0.0)),
                live_to_age=int(spec.get("constraints_and_goals",{}).get("live_to_age", 90)),
                include_part_d=bool(spec.get("primary",{}).get("medicare_part_d", False) or (spec.get("spouse",{}).get("medicare_part_d", False) if spec["filing_status"]=="MFJ" else False)),
                bracket_cap_dollars=None,
                opt_min_years=int(spec.get("constraints_and_goals",{}).get("optimize_over_conversion_years",{}).get("min_years", 1)),
                opt_max_years=int(spec.get("constraints_and_goals",{}).get("optimize_over_conversion_years",{}).get("max_years", 12)),
            )
        except Exception as e:
            st.error({"error":"bad_inputs","detail":str(e)})
            st.stop()

        total_to_convert = float(spec["current_balances"].get("trad_ira", 0.0))
        bracket_rate = spec.get("constraints_and_goals",{}).get("target_bracket_cap", None)
        bracket_rate = float(bracket_rate) if isinstance(bracket_rate, (int,float)) else None
        equalize = bool(spec.get("constraints_and_goals",{}).get("equalize_conversions", False))

        results = optimize_k_with_candidates(inp, policy, inp.opt_min_years, inp.opt_max_years, total_to_convert, bracket_rate, equalize)

        baseline = results["baseline"]
        best = results["best"]
        if best is None:
            st.error({"error":"no_candidate_schedules"})
            st.stop()

        df_best = best["result"]["yearly"].copy()
        df_bl = baseline["yearly"].copy()

        def df_to_yearly_list(df):
            cols = ["year","age_primary","age_spouse","rmd","conversion","agi","magi",
                    "ordinary_taxable_before_pref","fed_ordinary_tax","fed_pref_tax","state_tax",
                    "irmaa_magi_lookback","irmaa_per_person_part_b","irmaa_per_person_part_d","irmaa_surcharges",
                    "ending_trad_ira","ending_roth_ira","ending_taxable"]
            out = []
            for _, r in df.iterrows():
                d = {}
                for k in cols:
                    if k in r:
                        val = r[k]
                        if isinstance(val, (np.floating, float, int)):
                            d[k] = float(val)
                        elif pd.isna(val):
                            d[k] = None
                        else:
                            d[k] = val
                out.append(d)
            return out

        best_life = best["result"]["lifetime"]
        bl_life = baseline["lifetime"]

        best_sched = [{"year": int(y), "convert": float(amt)} for y, amt in sorted(best["schedule"].items())]

        output = {
          "best_plan": {
            "conversion_years": int(best["k"]),
            "strategy_label": best["label"],
            "lifetime_total_cost_nominal": best_life["lifetime_total_cost_nominal"],
            "lifetime_total_cost_NPV": best_life["lifetime_total_cost_nominal"],
            "lifetime_tax_only": best_life["lifetime_tax_only"],
            "lifetime_irmaa_only": best_life["lifetime_irmaa_only"],
            "conversion_schedule": best_sched,
            "summary_deltas_vs_baseline": {
              "tax_delta": best_life["lifetime_tax_only"] - bl_life["lifetime_tax_only"],
              "irmaa_delta": best_life["lifetime_irmaa_only"] - bl_life["lifetime_irmaa_only"],
              "total_delta": best_life["lifetime_total_cost_nominal"] - bl_life["lifetime_total_cost_nominal"],
              "trad_ira_end_balance_delta": best_life["ending_trad_ira"] - bl_life["ending_trad_ira"],
              "roth_end_balance_delta": best_life["ending_roth_ira"] - bl_life["ending_roth_ira"],
            }
          },
          "baseline_RMD_only": {
            "lifetime_total_cost_nominal": bl_life["lifetime_total_cost_nominal"],
            "lifetime_total_cost_NPV": bl_life["lifetime_total_cost_nominal"],
            "lifetime_tax_only": bl_life["lifetime_tax_only"],
            "lifetime_irmaa_only": bl_life["lifetime_irmaa_only"],
            "yearly": df_to_yearly_list(df_bl)
          },
          "yearly_detail_best_plan": df_to_yearly_list(df_best),
          "assumptions_echo": {
            "as_of_tax_year": inp.as_of_tax_year,
            "filing_status": inp.filing_status,
            "live_to_age": inp.live_to_age,
            "growth": inp.growth,
            "state_tax_rate": inp.state_tax_rate
          }
        }

        st.markdown("#### JSON Output")
        st.code(json.dumps(output, indent=2))
        st.download_button("Download JSON", data=json.dumps(output, indent=2).encode("utf-8"), file_name="roth_optimizer_output.json", mime="application/json")
