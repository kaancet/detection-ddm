import numpy as np
from pyddm.models import Drift


class LinearContrastDrift(Drift):
    name = "Simple Linear contrast drift model"
    required_parameters = ["k_contrast"]
    required_conditions = ["contrast"]
    
    def get_drift(self, t, conditions, **kwargs):
        v = self.k_contrast * conditions["contrast"]
        return v
    
    
class LinearContrastStimTypeDrift(Drift):
    name = "Simple Linear contrast drift model"
    required_parameters = ["k_contrast_fast","k_contrast_slow"]
    required_conditions = ["contrast","stim_type"]
    
    def get_drift(self, t, conditions, **kwargs):
        
        if conditions["stim_type"] == "0.04cpd_8.0Hz":
            k_contrast = self.k_contrast_fast
        else:
            k_contrast = self.k_contrast_slow
        
        v = k_contrast * conditions["contrast"]
        return v
    

class SigmoidContrastDrift(Drift):
    """ 
    vmax = asymptotic maximum drift
    k = slope
    c0 = midpoint / threshold
    b = offset bias
    """
    name = "Sigmoid contrast drift model"
    required_parameters = ["vmax", "k", "c0", "bias"]
    required_conditions = ["contrast"]
    
    def get_drift(self, t, conditions, **kwargs):
        v = self.vmax / (1 + np.exp(-self.k * (conditions["contrast"] - self.c0))) + self.bias
        return v
    
    
class NakaRushtonDrift(Drift):
    """ 
    vmax = asymptotic maximum drift
    c50 = semi-saturation contrast
    n = steepness
    """
    name = "Naka-Rushton contrast drift model"
    required_parameters = ["vmax", "c50", "n"]
    required_conditions = ["contrast"]
    
    def get_drift(self, t, conditions, **kwargs):
        numerator = conditions["contrast"] ** self.n
        denominator = numerator + self.c50 ** self.n
        
        v = self.vmax*(numerator / denominator)
        return v
    

class NakaRushtonStimTypeDrift(Drift):
    """ 
    vmax = asymptotic maximum drift
    c50 = semi-saturation contrast
    n = steepness
    """
    name = "Naka-Rushton contrast drift with stim type model"
    required_parameters = ["vmax",
                           "c50_fast", "c50_slow",
                           "n_fast","n_slow"]
    required_conditions = ["contrast", "stim_type"]
    
    def get_drift(self, t, conditions, **kwargs):
        if conditions["stim_type"] == "0.04cpd_8.0Hz":
            c50,n = self.c50_fast, self.n_fast
        else:
            c50,n = self.c50_slow, self.n_slow
        numerator = conditions["contrast"] ** n
        denominator = numerator + c50 ** n
        
        v = self.vmax*(numerator / denominator)
        return v
    
    
class StimTypeDrift(Drift):
    name = ""
    required_parameters = ["k_contrast", "alpha_fast", "alpha_slow"]
    required_conditions = ["stim_type", "contrast"]
    
    def get_drift(self,t,conditions, **kwargs):
        sftf = conditions["stim_type"]
        if sftf == "0.04cpd_8.0Hz":
            alpha = self.alpha_fast
        else:
            alpha = self.alpha_slow
        
        v = self.k_contrast * conditions["contrast"] * (1 + alpha)

        return v


class DriftOpto(Drift):
    name = "Opto drift model"
    required_parameters = ["k_contrast", "k_opto", "alpha_tf", "alpha_sf"]
    required_conditions = ["opto", "contrast", "sf","tf"]
    
    def get_drift(self,t, conditions, **kwargs):
        gain = (
            1
            + self.alpha_tf * conditions["tf"]
            + self.alpha_sf * conditions["sf"]
        )
        
        v = self.k_contrast * conditions["contrast"] * gain
        
        if conditions["opto"]:
            v *= (1 - self.k_opto)

        return v
    
class DriftOptoCategorical(Drift):
    name = "Opto drift model with categorical SFTF"
    required_parameters = ["k_contrast", "alpha_fast", "alpha_slow", "k_opto"]
    required_conditions = ["stim_type", "contrast", "opto"]
    
    def get_drift(self, t, conditions, **kwargs):
        contrast = conditions["contrast"]
        sftf = conditions["stim_type"]
        opto = 1 if conditions["opto"] else 0

        if sftf == "0.04cpd_8.0Hz":
            alpha = self.alpha_fast
        else:
            alpha = self.alpha_slow
            
        v = self.k_contrast * contrast * (1 + alpha)

        # multiplicative opto effect (recommended)
        if opto:
            v *= (1 - self.k_opto)

        return v