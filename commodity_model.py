from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class Params:
    # =========================================================
    # Simulation horizon
    # =========================================================
    final_time: float = 300.0  # months
    max_step: float = 0.25

    # =========================================================
    # Demand subsystem
    # =========================================================
    consumer_population: float = 200.0
    consumption_adjust_delay: float = 4.0
    expected_consumption_adjust_delay: float = 120.0
    desired_inventory_coverage: float = 10.0  # months of expected consumption

    # Temporary exogenous demand impulse
    demand_step_size: float = 0.35
    demand_step_end: float = 12.0  # months

    # =========================================================
    # Capacity and production delays
    # =========================================================
    average_life_of_capacity: float = 110.0
    transit_delay: float = 10.0
    transit_initiation_delay: float = 5.0
    production_delay: float = 10.0

    # =========================================================
    # Resource side
    # Mostly non-binding by default. This keeps the model focused
    # on commodity-market dynamics while preserving extensibility.
    # =========================================================
    reserve_ref: float = 1e9
    reserve_half_sat: float = 1e8

    # =========================================================
    # Optional discoveries
    # =========================================================
    discovery_delay: float = 24.0
    gamma_discovery: float = 0.0

    # =========================================================
    # Finance layer
    # =========================================================
    equity_book: float = 3000.0
    debt_repayment_time: float = 96.0

    risk_free_rate_annual: float = 0.04
    normal_spread_annual: float = 0.03
    debt_share_in_wacc: float = 0.50
    tax_rate: float = 0.20
    equity_risk_premium_annual: float = 0.05

    target_leverage: float = 0.45
    target_coverage: float = 3.0
    alpha_leverage: float = 0.08
    alpha_coverage: float = 0.04
    alpha_inventory_tightness: float = 0.02
    alpha_volatility: float = 0.08

    roi_sensitivity: float = 8.0
    target_borrowing_share_of_capex: float = 0.55
    capital_cost_per_capacity: float = 120.0

    operating_cost_floor: float = 25.0
    fixed_cost_per_month: float = 25.0

    volatility_smoothing: float = 6.0
    coverage_smoothing: float = 6.0

    # =========================================================
    # Explicit nonlinear functions replacing lookup tables
    # =========================================================
    price_floor: float = 5.0
    price_ceiling: float = 180.0
    price_steepness: float = 10.0
    price_midpoint: float = 1.0

    pcc_max: float = 7.0
    pcc_p50: float = 52.0
    pcc_eta: float = 4.0

    cap_max: float = 2600.0
    cap_mid_price: float = 55.0
    cap_steepness: float = 0.25

    utilization_swing: float = 0.35
    utilization_width: float = 0.28
    puf_swing: float = 0.12
    puf_width: float = 0.35

    # =========================================================
    # Expectations mode
    # If False: simple adaptive expected price
    # If True: chartist vs fundamentalist heterogeneous expectations
    # =========================================================
    use_heterogeneous_expectations: bool = False

    expected_price_adjust_delay: float = 8.0

    # Heterogeneous expectations
    trend_smoothing_delay: float = 4.0
    chartist_trend_gain: float = 1.8
    fundamentalist_reversion_gain: float = 0.9
    aggregate_expectation_adjust_delay: float = 6.0
    beta_switch: float = 3.5
    eta_social: float = 0.15
    rho_forget: float = 0.10
    performance_adjust_delay: float = 4.0
    fundamental_price_blend: float = 0.7

    # Keep chartists/fundamentalists from going fully extinct
    min_chartist_share: float = 0.05
    max_chartist_share: float = 0.95


def logistic(x: float, steepness: float = 1.0) -> float:
    z = max(-60.0, min(60.0, -steepness * x))
    return 1.0 / (1.0 + math.exp(z))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if abs(denominator) > 1e-12 else default


def positive(x: float) -> float:
    return max(0.0, x)


def demand_shock(t: float, p: Params) -> float:
    """
    Temporary level shift:
    1 + step until step_end, then back to 1
    """
    return 1.0 + p.demand_step_size - (p.demand_step_size if t >= p.demand_step_end else 0.0)


def reserve_availability(reserves: float, p: Params) -> float:
    """
    Smooth depletion factor.
    By default reserves are large enough that this is near 1.
    """
    r = positive(reserves)
    return r / (r + p.reserve_half_sat)


def commodity_price_from_relative_coverage(relative_coverage: float, p: Params) -> float:
    """
    Decreasing bounded price function.
    Low inventory coverage => high price.
    """
    rel = max(relative_coverage, 1e-6)
    exponent = p.price_steepness * (rel - p.price_midpoint)
    return p.price_floor + (p.price_ceiling - p.price_floor) / (1.0 + math.exp(exponent))


def equilibrium_per_capita_consumption(price: float, p: Params) -> float:
    """
    Decreasing function of price.
    """
    pr = max(price, 1e-6)
    return p.pcc_max / (1.0 + (pr / p.pcc_p50) ** p.pcc_eta)


def desired_capacity_from_expected_price(expected_price: float, p: Params) -> float:
    """
    Increasing bounded function of expected price.
    """
    return p.cap_max / (1.0 + math.exp(-p.cap_steepness * (expected_price - p.cap_mid_price)))


def capacity_utilization_factor(desired_to_actual_ratio: float, p: Params) -> float:
    ratio = max(desired_to_actual_ratio, 1e-6)
    return 1.0 + p.utilization_swing * math.tanh((ratio - 1.0) / p.utilization_width)


def production_utilization_factor(desired_to_actual_ratio: float, p: Params) -> float:
    ratio = max(desired_to_actual_ratio, 1e-6)
    return 1.0 + p.puf_swing * math.tanh((ratio - 1.0) / p.puf_width)


def delay3_out(stage3: float, delay_time: float) -> float:
    return 3.0 * max(stage3, 0.0) / max(delay_time, 1e-9)


def delay3_derivatives(inp: float, z1: float, z2: float, z3: float, delay_time: float) -> Tuple[float, float, float]:
    tau = max(delay_time, 1e-9)
    f1 = 3.0 * z1 / tau
    f2 = 3.0 * z2 / tau
    f3 = 3.0 * z3 / tau
    return inp - f1, f1 - f2, f2 - f3


def share_from_logit(z: float) -> float:
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def compute_auxiliaries(t: float, y: np.ndarray, p: Params) -> Dict[str, float]:
    """
    State vector order:
    0  reserves
    1  production_capacity
    2  inventory
    3  debt
    4  cash
    5  expected_consumption_rate
    6  per_capita_consumption
    7  volatility_proxy
    8  coverage_hat
    9  transit_z1
    10 transit_z2
    11 transit_z3
    12 prod_z1
    13 prod_z2
    14 prod_z3
    15 disc_z1
    16 disc_z2
    17 disc_z3
    18 expected_price_or_trendless_expected_price
    19 trend_state_or_unused
    20 chartist_logit_or_unused
    21 chartist_utility_or_unused
    22 fundamentalist_utility_or_unused
    """
    (
        reserves,
        production_capacity,
        inventory,
        debt,
        cash,
        expected_consumption_rate,
        per_capita_consumption,
        volatility_proxy,
        coverage_hat,
        transit_z1,
        transit_z2,
        transit_z3,
        prod_z1,
        prod_z2,
        prod_z3,
        disc_z1,
        disc_z2,
        disc_z3,
        expected_price,
        trend_state,
        chartist_logit,
        chartist_utility,
        fundamentalist_utility,
    ) = y

    inventory_coverage = safe_div(max(inventory, 0.0), max(expected_consumption_rate, 1e-6), 0.0)
    relative_inventory_coverage = safe_div(inventory_coverage, p.desired_inventory_coverage, 0.0)

    spot_price = commodity_price_from_relative_coverage(relative_inventory_coverage, p)
    equilibrium_pcc = equilibrium_per_capita_consumption(spot_price, p)
    consumption_rate = p.consumer_population * max(per_capita_consumption, 0.0) * demand_shock(t, p)

    # Fundamental price anchor
    fundamental_price = (
        p.fundamental_price_blend * spot_price
        + (1.0 - p.fundamental_price_blend) * max(p.operating_cost_floor, 0.6 * spot_price)
    )

    # Expected price logic
    if p.use_heterogeneous_expectations:
        wc = share_from_logit(chartist_logit)
        wf = 1.0 - wc

        expected_price_chartist = max(0.0, spot_price + p.chartist_trend_gain * trend_state)
        expected_price_fundamentalist = max(
            0.0, spot_price + p.fundamentalist_reversion_gain * (fundamental_price - spot_price)
        )
        expected_price_target = wc * expected_price_chartist + wf * expected_price_fundamentalist
    else:
        wc = 0.5
        wf = 0.5
        expected_price_chartist = expected_price
        expected_price_fundamentalist = expected_price
        expected_price_target = spot_price

    desired_capacity_raw = desired_capacity_from_expected_price(expected_price, p)
    capacity_in_transit = max(transit_z1, 0.0) + max(transit_z2, 0.0) + max(transit_z3, 0.0)

    desired_to_actual_ratio = safe_div(max(desired_capacity_raw, 1e-6), max(production_capacity, 1e-6), 1.0)
    utilization = capacity_utilization_factor(desired_to_actual_ratio, p)
    puf = production_utilization_factor(desired_to_actual_ratio, p)

    # Mild finance gate
    rf_m = p.risk_free_rate_annual / 12.0
    spread_m = p.normal_spread_annual / 12.0
    erp_m = p.equity_risk_premium_annual / 12.0

    leverage = safe_div(max(debt, 0.0), max(debt, 0.0) + p.equity_book, 0.0)
    inventory_tightness = max(0.0, 1.0 - min(relative_inventory_coverage, 1.0))

    cost_of_debt = (
        rf_m
        + spread_m
        + p.alpha_leverage * max(0.0, leverage - p.target_leverage) / 12.0
        + p.alpha_coverage * max(0.0, p.target_coverage - coverage_hat) / 12.0
        + p.alpha_inventory_tightness * inventory_tightness / 12.0
    )
    cost_of_equity = rf_m + erp_m + p.alpha_volatility * max(volatility_proxy, 0.0) / 12.0
    wacc = p.debt_share_in_wacc * cost_of_debt * (1.0 - p.tax_rate) + (1.0 - p.debt_share_in_wacc) * cost_of_equity

    roi_monthly = max(0.0, expected_price - p.operating_cost_floor) / max(p.capital_cost_per_capacity, 1e-6)
    finance_gate = logistic(roi_monthly - wacc, p.roi_sensitivity)

    desired_capacity = desired_capacity_raw * (0.2 + 0.8 * finance_gate)

    transit_initiation_rate = max(
        0.0,
        (desired_capacity - max(production_capacity, 0.0) - capacity_in_transit) / max(p.transit_initiation_delay, 1e-9),
    )
    transit_completion_rate = delay3_out(transit_z3, p.transit_delay)

    production_initiation_rate = max(production_capacity, 0.0) * utilization
    production_rate = delay3_out(prod_z3, p.production_delay) * puf * reserve_availability(reserves, p)

    discovery_start_rate = p.gamma_discovery * transit_initiation_rate
    discoveries = delay3_out(disc_z3, p.discovery_delay)

    depreciation_rate = max(production_capacity, 0.0) / max(p.average_life_of_capacity, 1e-9)

    revenue = spot_price * production_rate
    variable_cost = p.operating_cost_floor * production_rate
    ebitda_like = revenue - variable_cost - p.fixed_cost_per_month
    interest = cost_of_debt * max(debt, 0.0)
    capex_spend = transit_initiation_rate * p.capital_cost_per_capacity
    debt_repayment = max(debt, 0.0) / max(p.debt_repayment_time, 1e-9)
    borrowing = p.target_borrowing_share_of_capex * capex_spend
    realized_coverage = max(0.0, ebitda_like) / max(interest, 1e-9)

    if p.use_heterogeneous_expectations:
        forecast_error_chartist = abs(expected_price_chartist - spot_price)
        forecast_error_fundamentalist = abs(expected_price_fundamentalist - spot_price)
    else:
        forecast_error_chartist = 0.0
        forecast_error_fundamentalist = 0.0

    return {
        "spot_price": spot_price,
        "equilibrium_pcc": equilibrium_pcc,
        "consumption_rate": consumption_rate,
        "inventory_coverage": inventory_coverage,
        "relative_inventory_coverage": relative_inventory_coverage,
        "fundamental_price": fundamental_price,
        "expected_price_target": expected_price_target,
        "expected_price_chartist": expected_price_chartist,
        "expected_price_fundamentalist": expected_price_fundamentalist,
        "chartist_share_clipped": wc,
        "desired_capacity_raw": desired_capacity_raw,
        "desired_capacity": desired_capacity,
        "capacity_in_transit": capacity_in_transit,
        "transit_initiation_rate": transit_initiation_rate,
        "transit_completion_rate": transit_completion_rate,
        "production_initiation_rate": production_initiation_rate,
        "production_rate": production_rate,
        "discovery_start_rate": discovery_start_rate,
        "discoveries": discoveries,
        "depreciation_rate": depreciation_rate,
        "wacc": wacc,
        "roi_monthly": roi_monthly,
        "finance_gate": finance_gate,
        "ebitda_like": ebitda_like,
        "interest": interest,
        "capex_spend": capex_spend,
        "borrowing": borrowing,
        "debt_repayment": debt_repayment,
        "realized_coverage": realized_coverage,
        "forecast_error_chartist": forecast_error_chartist,
        "forecast_error_fundamentalist": forecast_error_fundamentalist,
    }


def rhs(t: float, y: np.ndarray, p: Params) -> np.ndarray:
    a = compute_auxiliaries(t, y, p)

    (
        reserves,
        production_capacity,
        inventory,
        debt,
        cash,
        expected_consumption_rate,
        per_capita_consumption,
        volatility_proxy,
        coverage_hat,
        transit_z1,
        transit_z2,
        transit_z3,
        prod_z1,
        prod_z2,
        prod_z3,
        disc_z1,
        disc_z2,
        disc_z3,
        expected_price,
        trend_state,
        chartist_logit,
        chartist_utility,
        fundamentalist_utility,
    ) = y

    # Core stocks
    d_reserves = a["discoveries"] - a["production_rate"]
    d_capacity = a["transit_completion_rate"] - a["depreciation_rate"]
    d_inventory = a["production_rate"] - a["consumption_rate"]
    d_debt = a["borrowing"] - a["debt_repayment"]
    d_cash = a["ebitda_like"] - a["interest"] - (1.0 - p.target_borrowing_share_of_capex) * a["capex_spend"] - a["debt_repayment"]

    # Demand subsystem
    d_expected_consumption_rate = (a["consumption_rate"] - expected_consumption_rate) / max(
        p.expected_consumption_adjust_delay, 1e-9
    )
    d_per_capita_consumption = (a["equilibrium_pcc"] - per_capita_consumption) / max(
        p.consumption_adjust_delay, 1e-9
    )

    # Auxiliary smoothed risk indicators
    d_volatility = (abs(a["spot_price"] - expected_price) / max(expected_price, 1e-9) - volatility_proxy) / max(
        p.volatility_smoothing, 1e-9
    )
    d_coverage_hat = (a["realized_coverage"] - coverage_hat) / max(p.coverage_smoothing, 1e-9)

    # Delay pipelines
    d_t1, d_t2, d_t3 = delay3_derivatives(
        a["transit_initiation_rate"], transit_z1, transit_z2, transit_z3, p.transit_delay
    )
    d_p1, d_p2, d_p3 = delay3_derivatives(
        a["production_initiation_rate"], prod_z1, prod_z2, prod_z3, p.production_delay
    )
    d_g1, d_g2, d_g3 = delay3_derivatives(
        a["discovery_start_rate"], disc_z1, disc_z2, disc_z3, p.discovery_delay
    )

    # Expected price subsystem
    if p.use_heterogeneous_expectations:
        d_trend = ((a["spot_price"] - expected_price) - trend_state) / max(p.trend_smoothing_delay, 1e-9)

        d_u_c = (-a["forecast_error_chartist"] - chartist_utility) / max(p.performance_adjust_delay, 1e-9) - p.rho_forget * chartist_utility
        d_u_f = (-a["forecast_error_fundamentalist"] - fundamentalist_utility) / max(
            p.performance_adjust_delay, 1e-9
        ) - p.rho_forget * fundamentalist_utility

        wc = share_from_logit(chartist_logit)
        d_w_c = (
            p.beta_switch * (chartist_utility - fundamentalist_utility)
            + p.eta_social * (2.0 * wc - 1.0)
        )

        d_expected_price = (a["expected_price_target"] - expected_price) / max(
            p.aggregate_expectation_adjust_delay, 1e-9
        )
    else:
        d_trend = 0.0
        d_u_c = 0.0
        d_u_f = 0.0
        d_w_c = 0.0
        d_expected_price = (a["spot_price"] - expected_price) / max(p.expected_price_adjust_delay, 1e-9)

    return np.array(
        [
            d_reserves,
            d_capacity,
            d_inventory,
            d_debt,
            d_cash,
            d_expected_consumption_rate,
            d_per_capita_consumption,
            d_volatility,
            d_coverage_hat,
            d_t1,
            d_t2,
            d_t3,
            d_p1,
            d_p2,
            d_p3,
            d_g1,
            d_g2,
            d_g3,
            d_expected_price,
            d_trend,
            d_w_c,
            d_u_c,
            d_u_f,
        ],
        dtype=float,
    )


def initial_state(p: Params) -> np.ndarray:
    reserves = 1e9
    production_capacity = 591.0
    inventory = 5910.0
    debt = 1500.0
    cash = 300.0
    expected_consumption_rate = 591.0
    per_capita_consumption = 2.96
    volatility_proxy = 0.0
    coverage_hat = 3.0

    expected_price0 = 50.22
    desired_ratio0 = desired_capacity_from_expected_price(expected_price0, p) / production_capacity
    production_initiation0 = production_capacity * capacity_utilization_factor(desired_ratio0, p)
    z_prod = production_initiation0 * p.production_delay / 3.0

    trend_state = 0.0
    chartist_logit = 0.0  # sigmoid(0) = 0.5
    chartist_utility = 0.0
    fundamentalist_utility = 0.0

    return np.array(
        [
            reserves,
            production_capacity,
            inventory,
            debt,
            cash,
            expected_consumption_rate,
            per_capita_consumption,
            volatility_proxy,
            coverage_hat,
            0.0,
            0.0,
            0.0,
            z_prod,
            z_prod,
            z_prod,
            0.0,
            0.0,
            0.0,
            expected_price0,
            trend_state,
            chartist_logit,
            chartist_utility,
            fundamentalist_utility,
        ],
        dtype=float,
    )


def simulate(p: Params) -> Tuple[solve_ivp, Dict[str, np.ndarray]]:
    y0 = initial_state(p)
    t_eval = np.linspace(0.0, p.final_time, 2400)

    solution = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(0.0, p.final_time),
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
        max_step=p.max_step,
    )

    aux_keys = list(compute_auxiliaries(solution.t[0], solution.y[:, 0], p).keys())
    aux_series = {k: np.empty_like(solution.t) for k in aux_keys}

    for i in range(solution.y.shape[1]):
        ai = compute_auxiliaries(solution.t[i], solution.y[:, i], p)
        for k in aux_keys:
            aux_series[k][i] = ai[k]

    return solution, aux_series


def detect_price_peaks(t: np.ndarray, price_series: np.ndarray, min_time: float = 12.0, min_prominence: float = 4.0) -> List[Tuple[float, float]]:
    peaks: List[Tuple[float, float]] = []
    window = 80

    for i in range(2, len(t) - 2):
        if t[i] < min_time:
            continue
        if price_series[i] > price_series[i - 1] and price_series[i] > price_series[i + 1]:
            left_min = float(np.min(price_series[max(0, i - window):i]))
            right_min = float(np.min(price_series[i + 1:min(len(t), i + window + 1)]))
            prominence = float(price_series[i] - max(left_min, right_min))
            if prominence > min_prominence:
                peaks.append((float(t[i]), float(price_series[i])))

    return peaks


def plot_results(solution, aux_series: Dict[str, np.ndarray], p: Params) -> None:
    t = solution.t
    peaks = detect_price_peaks(t, aux_series["spot_price"])

    plt.figure(figsize=(8, 5))
    plt.plot(t, aux_series["spot_price"], label="Spot price")
    plt.plot(t, solution.y[18], label="Expected price")
    if p.use_heterogeneous_expectations:
        plt.plot(t, aux_series["fundamental_price"], label="Fundamental price")
    for tp, _ in peaks:
        plt.axvline(tp, linewidth=1)
    plt.xlabel("Time (months)")
    plt.ylabel("Price")
    plt.title("Commodity price dynamics")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(t, aux_series["inventory_coverage"], label="Inventory coverage (months)")
    plt.plot(t, solution.y[2] / 100.0, label="Inventory / 100 (scaled)")
    plt.xlabel("Time (months)")
    plt.ylabel("Coverage / scaled inventory")
    plt.title("Inventory and coverage")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(t, solution.y[1], label="Production capacity")
    plt.plot(t, aux_series["transit_initiation_rate"], label="Transit initiation")
    plt.plot(t, aux_series["transit_completion_rate"], label="Transit completion")
    plt.xlabel("Time (months)")
    plt.ylabel("Capacity / rate")
    plt.title("Capacity and expansion pipeline")
    plt.legend()
    plt.tight_layout()
    plt.show()

    if p.use_heterogeneous_expectations:
        plt.figure(figsize=(8, 5))
        chartist_share_series = 1.0 / (1.0 + np.exp(-np.clip(solution.y[20], -60, 60)))
        plt.plot(t, chartist_share_series, label="Share of chartists")
        plt.xlabel("Time (months)")
        plt.ylabel("Share")
        plt.title("Heterogeneous expectations")
        plt.legend()
        plt.tight_layout()
        plt.show()


def print_summary(solution, aux_series: Dict[str, np.ndarray]) -> None:
    peaks = detect_price_peaks(solution.t, aux_series["spot_price"])
    print(
        {
            "success": bool(solution.success),
            "message": solution.message,
            "price_peaks_detected": len(peaks),
            "peak_months": [round(tp, 1) for tp, _ in peaks[:8]],
            "peak_prices": [round(pv, 2) for _, pv in peaks[:8]],
            "final_price": round(float(aux_series["spot_price"][-1]), 2),
            "final_inventory": round(float(solution.y[2, -1]), 2),
            "final_capacity": round(float(solution.y[1, -1]), 2),
        }
    )


def main() -> None:
    # Set to True if you want to experiment with chartist vs fundamentalist expectations.
    params = Params(use_heterogeneous_expectations=False)

    solution, aux_series = simulate(params)
    print_summary(solution, aux_series)
    plot_results(solution, aux_series, params)


if __name__ == "__main__":
    main()