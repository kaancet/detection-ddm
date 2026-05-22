import numpy as np
from scipy import stats
from pyddm.model import Model



def confidence95(ups: float, downs: float):
    """Wald's 95% confidence interval

    Args:
        ups (float): Number of positive results, e.g. hit, correct, etc
        downs (float): Number of negative results, e.g. miss, nogo, etc

    Returns:
        _type_: _description_
    """
    n = ups + downs
    if n == 0:
        return 0.0, 0.0, 0.0

    hr = float(ups) / n

    z = 1.96
    bound_lower = (
        hr + (z**2) / (2 * n) - z * np.sqrt((hr * (1 - hr) + (z**2) / (4 * n)) / n)
    ) / (1 + (z**2) / n)
    bound_upper = (
        hr + (z**2) / (2 * n) + z * np.sqrt((hr * (1 - hr) + (z**2) / (4 * n)) / n)
    ) / (1 + (z**2) / n)
    bound_upper = min(1, bound_upper)
    bound_lower = max(0, bound_lower)
    return (bound_upper - hr), hr, hr - bound_lower


def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.nanmean(a), stats.sem(a,nan_policy="omit")
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return m, h, h


def simulate_hit_rate(model:Model,conditions:dict, n_samples:int) -> np.ndarray:
    """_summary_

    Args:
        model (Model): A fitted model instance
        conditions (dict[tuple]): dictionary of conditions to sample for. 
        Keys correspond to condition names and values are tuples with condition value and n_samples, e.g. "contrast":(0.5, 22)

    Returns:
        np.ndarray: _description_
    """
    
    # check if conditions match
    for c,v in conditions.items():
        
        if c not in model.required_conditions:
            raise ValueError(f"Condition is not in model")
        
    
    # Solve model for condition
    sol = model.solve(conditions=conditions)

    # Simulate
    sim = sol.resample(n_samples)
    sim_conf_upper, sim_hr, sim_conf_lower = confidence95(len(sim.choice_upper), sim.undecided)
        
    return np.array([sim_hr, sim_conf_lower, sim_conf_upper])


def simulate_reaction_time(model:Model, conditions:dict, n_samples:int) -> np.ndarray:
    """_summary_

    Args:
        model (Model): _description_
        conditions (dict): _description_
        n_samples (int): _description_

    Returns:
        np.ndarray: _description_
    """
    
    # check if conditions match
    for c,v in conditions.items():
        
        if c not in model.required_conditions:
            raise ValueError(f"Condition is not in model")
        
    
    # Solve model for condition
    sol = model.solve(conditions=conditions)
    # Simulate
    
    n_total = int(n_samples / sol.prob("hit") * 1.2) # 1.2 is arbitrary to have a safe margin of enough total samples
    sim = sol.resample(n_total)
    return sim.choice_upper[:n_samples]
    