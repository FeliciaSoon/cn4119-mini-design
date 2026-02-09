from math import exp, log, pi
from scipy.optimize import minimize
import random
import numpy as np

# Global constants
density = 984.006   # kg/m^3
viscosity = 0.49    # cP
k = 0.606           # W/m.K
Q_needed = 554800/3.6  # J/s  (required condenser duty)
g = 9.81            # m/s^2

# Cooling tower inlet air (measured site average)
TA_IN = 26.1          # C
RH_IN = 59.9          # %RH
P_ATM_BAR = 1.013     # bar (slight adjustment from 1.000)

# --- Correlations ---
# Replace this with your team's selected Nu correlation (e.g., Dittus-Boelter, Gnielinski, etc.)
# Keep signature flexible in case Pr is needed.
def Nu_our(Re, Pr=None):
    """ Return Nu number using our selected correlation.""" 
    return 0.143 * Re**0.7424

# LMTD calculation
def lmtd_cal(thot_in, thot_out, tcold_in, tcold_out):
    dt1 = thot_in - tcold_out
    dt2 = thot_out - tcold_in
    lmtd = (dt1 - dt2) / log(dt1/dt2)
    return lmtd


# Heat Exchanger block (returns annualised cost)
def heat_exchanger(num, l, flow, tcold_in, tcold_out):
    """
    num         : number of tubes
    l           : tube length (m)
    flow        : cooling-water flow (L/s)
    tcold_in    : cooling-water inlet temperature (°C)
    tcold_out   : cooling-water outlet temperature (°C)
    """
    # tube diameters (m) 
    D_o = 7.9e-3
    D_i = 9.5e-3

    # areas
    ao = pi * D_o * l        # per tube
    ai = pi * D_i * l
    ao_total = ao * num
    ai_total = ai * num

    # cooling water side
    vflow = flow / 1000.0          # L/s -> m^3/s
    q = vflow / num                # per tube m^3/s
    v = q / ((pi/4.0) * D_o**2)    # m/s
    Re = (density * v * D_o) / (viscosity/1000.0)
    Nu = Nu_our(Re)
    hi = Nu * k / D_o              # W/m^2.K

    # film
    thot_in = 84.26
    thot_out = 80.81
    # Condensation film coefficient (McAdams-style form)
    # Note: replace constants/diameter term if your McAdams correlation differs.
    h0 = 0.943 * (18177450056.0 / (l * (thot_in - thot_out) * 0.000073))**0.25
    ho = h0 / (1.3 * (0.0095/l)**0.25)

    # Overall UA (very simplified)
    Rtotal = 1.0/(hi*ai_total) + 1.0/(ho*ao_total)
    UA = 1.0 / Rtotal

    # Heat duty actually achievable
    Q_duty = UA * lmtd_cal(thot_in, thot_out, tcold_in, tcold_out)  # J/s

    # Capital cost correlation (annuaper yr)
    capital_hx = 1900.0 + 2500.0 * ao_total

    # Feasibility penalty
    if Q_duty < Q_needed:
        return 1.0e18  # huge penalty
    else:
        return capital_hx


# Psychrometric: H (J/kg dry air) and humidity ratio Y

def Hcal(temp, rh):
    # Returns [H (J/kg dry air), Y (kg water/kg dry air)]
    # Saturation vapour pressure correlation (psat in Pa)
    psat = exp(23.196 - 3816.44 / ((temp + 273.15) - 46.13))
    # Partial pressure ratio y = Pv / P; use P_ATM_BAR=1.013 instead of 1.000
    Pv = psat * (rh/100.0)
    y = Pv / (P_ATM_BAR * 1.0e5)
    yprime = y / (1.0 - y) * (18.015/28.97)
    H = ((1005.0 + 1884.0*yprime) * temp + 2502300.0*yprime)
    return [H, yprime]


# Cooling tower air
def ct_balance(ta_out):
    duty = 554800.0/3.6       # J/s
    Hg = 2257.0e3             # J/kg (latent heat)
    loss = duty / Hg          # kg/s evaporated water

    Y_out = Hcal(ta_out, 98.0)[1]
    Y_in = Hcal(TA_IN, RH_IN)[1]
    vap = Y_out - Y_in        # ΔY
    air_req = loss / vap      # kg/s dry air
    return [air_req, loss]

# Cooling tower (yearly cost)
def cooling_tower(tw_in, tw_out, flow, diameter, ta_out):
    """
    tw_in   : water temperature into tower (°C)
    tw_out  : water temperature out of tower (°C)
    flow    : water flow (L/s)
    diameter: tower diameter (m)
    ta_out  : outlet air temperature (°C)
    """
    cross_sec = (pi * diameter**2) / 4.0
    flowair, loss = ct_balance(ta_out)  # kg/s dry air, kg/s water loss

    gg = flowair / cross_sec * (1.0 + Hcal(TA_IN, RH_IN)[1])  # kg/m².s (approx)
    gl = flow / cross_sec                                   # L/s / m² (proportional)

    # Enthalpy-based NTU
    H_in = Hcal(TA_IN, RH_IN)[0]
    Hsat_in = Hcal(tw_out, 100.0)[0]
    H_out = Hcal(30.0, 98.0)[0]
    Hsat_out = Hcal(tw_in, 100.0)[0]

    NTU = (H_out - H_in) / (
        ((Hsat_out - H_out) - (Hsat_in - H_in)) /
        log((Hsat_out - H_out) / (Hsat_in - H_in))
    )

    # HTU correlation (m)
    HTU = 0.61371 * (gg**0.5253) * (gl**-0.1259)
    height = HTU * NTU                           # m
    packing_volume = cross_sec * height         # m³

    # Capital costs (per yr)
    capital_ct = 0.20 * (170000.0 + 1500.0*(flowair*1.29/1000.0)**0.9) \
                 * (800.8/539.9) * 1.36
    capital_packing = 0.20 * 2000.0 * packing_volume * (800.8/539.9) * 1.36

    # Blower duty and capital
    blower = 0.00436 * (1.4/(1.4-1.0)) * (((flowair*1.29/1000.0*2.1188)*14.696)/0.75) * \
             ((((14.696+1.8)/14.696)**((1.4-1.0)/1.4)) - 1.0)
    blower_actual = blower / 0.92
    capital_blower = 4450.0 + (57.0 * (flowair*1.29/1000.0*3.6)**0.8)

    # Operating costs
    electri_cost = blower_actual * (1.0/1.34102) / 60.0 * 8256.0
    water_cost = loss * 3600.0 * 1.66/1000.0 * 8256.0

    total_costing = capital_blower + capital_ct + capital_packing \
                    + electri_cost + water_cost
    return total_costing


# Objective function (HX + CT annual cost)
def objective_function(num, l, flow, tw_in, tw_out, diameter, ta_out):
    cost_hx = heat_exchanger(num, l, flow, tw_in, tw_out)
    cost_ct = cooling_tower(tw_out, tw_in, flow, diameter, ta_out)
    return cost_hx + cost_ct

# Pump sizing
def pump_duty(flow_Lps, total_head_m, eta=0.7):
    """
    Returns pump power in kW for given flow and head.
    flow_Lps     : L/s water flow
    total_head_m : m of liquid (static + friction + CT height)
    """
    Q = flow_Lps / 1000.0          # m³/s
    P_W = density * g * Q * total_head_m / eta
    return P_W / 1000.0            # kW

# Genetic Algorithm 
def Genetic_Algo():
    population = []
    # [num_tubes, length, waterflow, Tw_in, Tw_out, CT diameter, Ta_out]
    for _ in range(20000):
        combi = [
            random.randint(20, 100),                         # num tubes
            random.uniform(2.0, 10.0),                       # length (m)
            random.uniform(1.0, 100.0),                      # waterflow (L/s)
            random.uniform(30.0, 40.0),                      # Tw_in (°C)
            random.uniform(45.0, 50.0),                      # Tw_out (°C)
            random.choice([0.6,0.65,0.7,0.75,0.8,0.85,0.9]), # CT diameter
            random.uniform(30.0, 40.0)                       # Ta_out (°C)
        ]
        population.append(combi)

    hall_of_fame = (1.0e18, population[0])  # (cost, design)
    king = 0                                # generations without improvement

    for r in range(100):
        rankedpopulation = []
        for p in population:
            cost = objective_function(p[0], p[1], p[2], p[3], p[4], p[5], p[6])
            rankedpopulation.append((cost, p))

        # sort by cost (this was the missing line)
        rankedpopulation.sort(key=lambda x: x[0])

        elitepopulation = rankedpopulation[0:200]  # 200 best designs
        print(f"Gen {r:3d} Best Solution cost = {elitepopulation[0][0]:.2f}, x = {elitepopulation[0][1]}")

        # update hall of fame / stagnation counter
        if elitepopulation[0][0] < hall_of_fame[0]:
            hall_of_fame = elitepopulation[0]
            king = 0
        else:
            king += 1
            if king == 20:
                print(f"\nGA Hall of Fame (stopped after 20 stagnant generations):\n  {hall_of_fame}\n")
                return hall_of_fame

        #  gene pools for each variable
        element_0 = [e[1][0] for e in elitepopulation]
        element_1 = [e[1][1] for e in elitepopulation]
        element_2 = [e[1][2] for e in elitepopulation]
        element_3 = [e[1][3] for e in elitepopulation]
        element_4 = [e[1][4] for e in elitepopulation]
        element_5 = [e[1][5] for e in elitepopulation]
        element_6 = [e[1][6] for e in elitepopulation]

        newPopulation = []

        while len(newPopulation) < 20000:
            e0 = int(random.choice(element_0) + random.choice([-1, 0, 1]))
            e1 = float(random.choice(element_1) * random.uniform(0.91, 1.03))
            e2 = float(random.choice(element_2) * random.uniform(0.97, 1.03))
            e3 = float(random.choice(element_3) * random.uniform(0.97, 1.03))
            e4 = float(random.choice(element_4) * random.uniform(0.97, 1.03))
            e5 = random.choice(element_5)
            e6 = float(random.choice(element_6) * random.uniform(0.97, 1.03))

            # enforce bounds
            if not (20 <= e0 <= 100):   e0 = random.choice(element_0)
            if not (1  <= e1 <= 10):    e1 = random.choice(element_1)
            if not (1  <= e2 <= 100):   e2 = random.choice(element_2)
            if not (30 <= e3 <= 40):    e3 = random.choice(element_3)
            if not (45 <= e4 <= 50):    e4 = random.choice(element_4)
            if not (30 <= e6 <= 40):    e6 = random.choice(element_6)

            newPopulation.append([e0,e1,e2,e3,e4,e5,e6])

        population = newPopulation

    print(f"\nGA Hall of Fame (max generations reached):\n  {hall_of_fame}\n")
    return hall_of_fame


# SLQSP
def objective(x):
    return objective_function(x[0], x[1], x[2], x[3], x[4], x[5], x[6])

# Summary
def summarise_design(x_opt, condenser_height_m=10.0, extra_friction_head_m=5.0,
                     num_pumps=1, pump_eff=0.7):
    num, l, flow, tw_in, tw_out, diameter, ta_out = x_opt

    # Heat exchanger area (outer)
    D_o = 7.9e-3
    A_HX = num * pi * D_o * l

    # Cooling tower sizes
    cross_sec = (pi * diameter**2)/4.0
    flowair, loss = ct_balance(ta_out)
    H_in = Hcal(TA_IN, RH_IN)[0]
    Hsat_in = Hcal(tw_out, 100.0)[0]
    H_out = Hcal(30.0, 98.0)[0]
    Hsat_out = Hcal(tw_in, 100.0)[0]
    NTU = (H_out - H_in) / (
        ((Hsat_out - H_out) - (Hsat_in - H_in)) /
        log((Hsat_out - H_out) / (Hsat_in - H_in))
    )
    gg = flowair / cross_sec * (1.0 + Hcal(TA_IN, RH_IN)[1])
    gl = flow / cross_sec
    HTU = 0.61371 * (gg**0.5253) * (gl**-0.1259)
    height = HTU * NTU
    packing_volume = cross_sec * height

    # Pump duty (simple estimate)
    total_head = condenser_height_m + height + extra_friction_head_m
    pump_power_kW = pump_duty(flow, total_head, eta=pump_eff)

    print("\n========== OPTIMAL DESIGN SUMMARY ==========")
    print("Design variables (continuous solution from SLSQP):")
    print(f"  Number of tubes         : {num:.2f}")
    print(f"  Tube length             : {l:.3f} m")
    print(f"  Cooling water flow      : {flow:.3f} L/s")
    print(f"  Tw,in (to condenser)    : {tw_in:.3f} °C")
    print(f"  Tw,out (from condenser) : {tw_out:.3f} °C")
    print(f"  CT diameter             : {diameter:.3f} m")
    print(f"  Outlet air temperature  : {ta_out:.3f} °C")

    print("\nHeat Exchanger:")
    print(f"  Heat-transfer area (Ao) : {A_HX:.3f} m²")

    print("\nCooling Tower:")
    print(f"  Dry air flowrate        : {flowair:.3f} kg/s")
    print(f"  NTU                     : {NTU:.3f}")
    print(f"  HTU                     : {HTU:.3f} m")
    print(f"  Packing height          : {height:.3f} m")
    print(f"  Packing volume          : {packing_volume:.3f} m³")

    print("\nCentrifugal Pump (simple estimate):")
    print(f"  Assumed total head      : {total_head:.3f} m")
    print(f"  Number of pumps         : {num_pumps}")
    print(f"  Pump duty (per pump)    : {pump_power_kW/num_pumps:.3f} kW")

    print("\nOverall objective value (annual cost):")
    print(f"  Total cost              : {objective(x_opt):.2f} (units of your correlations)")
    print("============================================\n")

# Main run
if __name__ == "__main__":
    # 1) Run GA to get a good starting point (optional but useful)
    ga_best_cost, ga_best_x = Genetic_Algo()

    # 2) Use GA solution as initial guess for SLSQP
    bnds = (
        (20, 100),   # num tubes
        (1, 10),     # length
        (1, 100),    # water flow
        (30, 40),    # Tw_in
        (45, 50),    # Tw_out
        (0.6, 0.9),  # CT diameter
        (30, 40)     # Ta_out
    )

    x0 = np.array(ga_best_x, dtype=float)

    solutions = minimize(objective, x0, method='SLSQP', bounds=bnds, constraints=[])
    x_opt = solutions.x

    print(f"\nSLSQP Best Solution x = {x_opt}")
    print(f"SLSQP Objective value = {objective(x_opt):.2f}")

    # 3) Print the engineering summary (HX, CT, pump)
    summarise_design(x_opt, condenser_height_m=10.0)   
