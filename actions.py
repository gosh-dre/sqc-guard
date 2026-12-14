"""Report-level IAS tiers from the accepted paper's experimental setup."""
import pandas as pd
import numpy as np
from .config import MonitoringConfig

class ActionStrategist:
    """Applies the Integrated Action Strategy (IAS)"""
    def __init__(self, config: MonitoringConfig):
        """Initialize with UCL_R and NLI confidence thresholds from config."""
        self.config = config
        self.UCL_R = config.get_model_object('UCL_R')
        self.Th_Conf_High = config.get_model_object('NLI_Th_Conf_High')
        if (self.UCL_R is None or not np.isfinite(self.UCL_R) or self.UCL_R < 0 or
                self.Th_Conf_High is None or not np.isfinite(self.Th_Conf_High) or
                not 0 <= self.Th_Conf_High <= 1):
            raise ValueError('IAS requires a valid locked baseline and confidence threshold')

    def assign_tier(self, report_data, R_t_batch, myt_contributors=None):
        """Assigns IAS tier (1-4) to a single report based on risk signals."""
        #Extract NLI prediction and confidence
        nli_pred = report_data.get('nli_pred'); nli_conf = report_data.get('nli_conf', 0)
        if nli_pred not in ('Contradiction', 'Neutral', 'Entailment'):
            raise ValueError('IAS requires a recognized NLI prediction')
        if not np.isfinite(R_t_batch) or R_t_batch < 0:
            raise ValueError('IAS requires a finite nonnegative batch ABRS')
        if not np.isfinite(nli_conf) or not 0 <= nli_conf <= 1:
            raise ValueError('IAS confidence must be finite and between zero and one')

        #Determine risk flags
        is_high_risk = R_t_batch > self.UCL_R; is_C = nli_pred == 'Contradiction'; is_N = nli_pred == 'Neutral'
        is_E = nli_pred == 'Entailment'; is_high_conf_E = is_E and nli_conf >= self.Th_Conf_High
        crit_flag = False # Placeholder

        #Apply IAS tiering logic
        if is_high_risk and (is_C or is_N or crit_flag): return 1 #Urgent review
        elif (is_high_risk and is_E) or (not is_high_risk and is_C): return 2 #Priority review
        elif (not is_high_risk and is_high_conf_E): return 4 #Pass - high confidence
        else: return 3 #Log only

    def stratify_batch(self, batch_df, R_t_batch, myt_results=None):
        """Applies IAS tiering to all reports in a batch"""#
        #Get top 3 MYT contributors if available
        top_contrib = list(myt_results.keys())[:3] if myt_results and isinstance(myt_results, dict) else None
        tiers = batch_df.apply(self.assign_tier, axis=1, args=(R_t_batch, top_contrib))
        batch_df_copy = batch_df.copy(); batch_df_copy['ias_tier'] = tiers; return batch_df_copy
