from pyddm import Model,Fittable


def make_configs() -> list[tuple[str,dict]]:
    """
    Returns a list of (name, config_dict) tuples.
    config_dict maps parameter names to fixed values or Fittable ranges.
 
    Naming convention: describe what is FIXED, e.g. "fixed_noise_lapse"
    """

        # Shared fittable ranges (reuse across configs)
    vmax_fit     = Fittable(minval=0.5, maxval=1) 
    c50_fast_fit = Fittable(minval=0.01, maxval=1)
    c50_slow_fit = Fittable(minval=0.01, maxval=1)
    n_fast_fit   = Fittable(minval=1, maxval=5)
    n_slow_fit   = Fittable(minval=1, maxval=5)
    noise_fit    = Fittable(minval=0.1, maxval=2)
    bound_fit    = Fittable(minval=0.1, maxval=2)
    x0_fit       = Fittable(minval=0.2, maxval=0.8)
    ndt_fit      = Fittable(minval=0.06, maxval=0.12)
    lapse_fit    = Fittable(minval=0.01, maxval=0.7)
    
    configurations = [
        ("all_free", {
            "vmax":      vmax_fit,
            "c50_slow":  c50_slow_fit,
            "c50_fast":  c50_fast_fit,
            "n_fast":    n_fast_fit,
            "n_slow":    n_slow_fit,
            "noise":     noise_fit,
            "bound":     bound_fit,
            "x0":        x0_fit,
            "ndt":       ndt_fit,
            "lapse":     lapse_fit
        }),
        
        
        ("fixed_noise_1.0", {
            "vmax":      vmax_fit,
            "c50_slow":  c50_slow_fit,
            "c50_fast":  c50_fast_fit,
            "n_fast":    n_fast_fit,
            "n_slow":    n_slow_fit,
            "noise":     1.0,
            "bound":     bound_fit,
            "x0":        x0_fit,
            "ndt":       ndt_fit,
            "lapse":     lapse_fit
        }),
 
        # --- fix noise + unbiased starting point ---
        ("fixed_noise_unbiased", {
            "vmax":      vmax_fit,
            "c50_slow":  c50_slow_fit,
            "c50_fast":  c50_fast_fit,
            "n_fast":    n_fast_fit,
            "n_slow":    n_slow_fit,
            "noise":     1.0,
            "bound":     bound_fit,
            "x0":        0.5,
            "ndt":       ndt_fit,
            "lapse":     lapse_fit
        }),
        
        ("fixed_bound", {
            "vmax":      vmax_fit,
            "c50_slow":  c50_slow_fit,
            "c50_fast":  c50_fast_fit,
            "n_fast":    n_fast_fit,
            "n_slow":    n_slow_fit,
            "noise":     noise_fit,
            "bound":     2,
            "x0":        x0_fit,
            "ndt":       ndt_fit,
            "lapse":     lapse_fit
        }),
        
        ("fixed_vmax", {
            "vmax":      1,
            "c50_slow":  c50_slow_fit,
            "c50_fast":  c50_fast_fit,
            "n_fast":    n_fast_fit,
            "n_slow":    n_slow_fit,
            "noise":     noise_fit,
            "bound":     bound_fit,
            "x0":        x0_fit,
            "ndt":       ndt_fit,
            "lapse":     lapse_fit
        }),
        
        ("fixed_all_c50_n", {
            "vmax":      1,
            "c50_slow":  c50_slow_fit,
            "c50_fast":  c50_fast_fit,
            "n_fast":    n_fast_fit,
            "n_slow":    n_slow_fit,
            "noise":     1,
            "bound":     2.5,
            "x0":        0.5,
            "ndt":       0.08,
            "lapse":     0.15
        })
        
        ]

    
    return configurations