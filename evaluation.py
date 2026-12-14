"""SQC evaluation utilities, derived from the original and scoped by PAPER_PARITY.md."""
import pandas as pd
import numpy as np
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
from sklearn.metrics import f1_score, precision_score, recall_score
from .config import MonitoringConfig

def profile_similarity(query, reference, top_k=3):
    """Paper's 0.4/0.4/0.2 profile score with explicit missing conventions.

    Jaccard uses the largest top_k nonzero absolute contributions; cosine
    compares magnitudes over the union of metric names; direction compares
    signed contributions over that same union, ignoring jointly zero entries.
    Empty/zero profiles score zero. These details are engineering conventions
    because the manuscript specifies the weights but not these choices.
    """
    if isinstance(top_k, bool) or int(top_k) != top_k or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    names = sorted(set(query) | set(reference))
    left = np.array([query.get(key, 0.) for key in names], dtype=float)
    right = np.array([reference.get(key, 0.) for key in names], dtype=float)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Attribution profiles must be finite')
    def dominant(values):
        candidates = sorted((i for i, value in enumerate(values) if value != 0),
                            key=lambda i: (-abs(values[i]), names[i]))
        return set(candidates[:int(top_k)])
    a, b = dominant(left), dominant(right)
    union = a | b
    jaccard = len(a & b) / len(union) if union else 0.
    norm_product = np.linalg.norm(left) * np.linalg.norm(right)
    cosine = float(np.abs(left) @ np.abs(right) / norm_product) if norm_product else 0.
    active = (left != 0) | (right != 0)
    direction = float(np.mean(np.sign(left[active]) == np.sign(right[active]))) if active.any() else 0.
    return {'score': .4*jaccard + .4*cosine + .2*direction,
            'jaccard': jaccard, 'cosine': cosine, 'direction': direction}


def match_attribution_profiles(query, reference_profiles, top_k=3):
    """Rank removed-Phase-I diagnostic profiles by the paper's weighted score."""
    results = [dict(batch_id=batch_id, **profile_similarity(query, profile, top_k))
               for batch_id, profile in reference_profiles.items()]
    return sorted(results, key=lambda item: (-item['score'], str(item['batch_id'])))

class Evaluator:
    """Calculates all evaluation metrics for experiments."""
    def __init__(self, config: MonitoringConfig, phase1_results_df, phase2_results_df, phase2_processed_data_with_gt):
        """Initialize with Phase I/II results and ground truth data."""
        self.config = config
        self.phase1_results = phase1_results_df
        self.phase2_results = phase2_results_df # Contains signals per batch
        self.phase2_data_gt = phase2_processed_data_with_gt # Phase II reports with GT & tiers
        #Ensure batch_id is available as a column for merging/filtering
        if 'batch_id' not in self.phase2_results.columns and self.phase2_results.index.name == 'batch_id':
             self.phase2_results = self.phase2_results.reset_index()
        if 'batch_id' not in self.phase2_data_gt.columns:
             # Try resetting index if batch_id is index, otherwise raise error
             if self.phase2_data_gt.index.name == 'batch_id':
                 self.phase2_data_gt = self.phase2_data_gt.reset_index()
             # else: raise ValueError("phase2_data_gt missing batch_id column") # Raise error if GT cannot be aligned

        self.drift_start_batch = config.get('phase1_stable_batches_count', 0) + config.get('phase2_pre_drift_batches', 0)
        self.drift_end_batch = self.drift_start_batch + config.get('phase2_drift_batches', 10)
        self.sustained_drift_start_batch = self.drift_end_batch

    def calculate_arl0(self, n_sim_batches=10000):
        """Calculate Average Run Length under null hypothesis (no drift)."""
        print("Calculating ARL0...")
        #Get Phase I ABRS values and UCL
        r_phase1 = self.config.get_model_object('phase1_ABRS_values'); ucl_r = self.config.get_model_object('UCL_R')
        if r_phase1 is None or ucl_r is None: return {'SQCGuard (ABRS)': np.nan}
        #Count runs between signals
        signals = np.array(r_phase1) > ucl_r; runs = []; current = 0
        for sig in signals:
            current += 1
            if sig:
                runs.append(current)
                current = 0
        if current > 0: runs.append(current)
        #Calculate mean run length
        arl0 = np.mean(runs) if runs else np.inf; print(f"  Estimated ARL0 (SQCGuard): {arl0:.2f}")
        #Placeholder for baselines
        results_arl0 = {'SQCGuard (ABRS)': arl0, 'B1': np.nan, 'B2': np.nan, 'B3': np.nan, 'B5': np.nan, 'B6': np.nan}
        #TODO: Calculate ARL0 for baselines
        return results_arl0

    def calculate_arl1_dr(self, scenario_results):
        """Calculate ARL1 (run length under drift) and DR@10 (detection rate within 10 batches)."""
        arl1 = {}; dr10 = {}
        #Define detection window
        onset_idx = self.drift_start_batch
        max_batch = scenario_results['batch_id'].max()
        win_end = onset_idx + self.config.get('phase2_drift_batches', 10) - 1
        max_rl = max_batch - onset_idx + 1 if max_batch >= onset_idx else 0

        #Calculate for each signal type
        for col in scenario_results.columns:
            if col.startswith('Signal_'):
                disp_name = 'SQCGuard (ABRS)' if col == 'Signal_SQCGuard' else col.split('_')[1]
                if disp_name == 'B4': continue
                #Find first signal after drift onset
                signals = scenario_results.loc[scenario_results['batch_id'] >= onset_idx, col]
                first_sig_batch = signals.loc[signals].index.min() # Find index (batch_id) of first True
                if pd.notna(first_sig_batch):
                    rl = first_sig_batch - onset_idx + 1
                    arl1[disp_name] = rl; dr10[disp_name] = 100.0 if first_sig_batch <= win_end else 0.0
                else: arl1[disp_name] = max_rl + 1; dr10[disp_name] = 0.0
        return arl1, dr10

    def calculate_risk_correlation(self, scenario_results):
        """Calculate Spearman correlation between ABRS and F1 degradation."""
        f1_base = self.config.get_model_object('baseline_F1')
        #Ensure batch_id columns exist
        if f1_base is None: print("Error: Baseline F1 needed."); return np.nan, 1.0
        if 'batch_id' not in scenario_results.columns: scenario_results = scenario_results.reset_index()
        if 'batch_id' not in self.phase2_data_gt.columns: self.phase2_data_gt = self.phase2_data_gt.reset_index()
        #Define drift period range
        try: start = int(self.drift_start_batch); end = int(scenario_results['batch_id'].max()); drift_b = range(start, end + 1)
        except: print("Error creating drift range."); return np.nan, 1.0

        #Filter to drift period
        res_drift = scenario_results[scenario_results['batch_id'].isin(drift_b)].copy()
        data_drift = self.phase2_data_gt[self.phase2_data_gt['batch_id'].isin(drift_b)].copy()
        if res_drift.empty or data_drift.empty: print("Warning: No drift data for correlation."); return np.nan, 1.0

        #Calculate F1 per batch
        def safe_f1(df):
             if df.empty or 'ground_truth_diagnosis' not in df.columns or 'final_diagnosis_pred' not in df.columns: return np.nan
             y_t=df['ground_truth_diagnosis']; y_p=df['final_diagnosis_pred']; return f1_score(y_t, y_p, pos_label='Positive', zero_division=0) if not (y_t.isna().all() or y_p.isna().all()) else np.nan

        f1_batch = data_drift.groupby('batch_id').apply(safe_f1, include_groups=False)
        res_drift = res_drift.set_index('batch_id', drop=False)
        f1_batch = f1_batch.reindex(res_drift.index)
        #Calculate delta F1 (degradation from baseline)
        delta_f1 = f1_base - f1_batch; abrs = res_drift['ABRS']
        #Compute Spearman correlation
        combined = pd.DataFrame({'ABRS': abrs, 'DeltaF1': delta_f1}).dropna()
        if len(combined) < 2: print("Warning: Not enough points for correlation."); return np.nan, 1.0
        rho, p = spearmanr(combined['ABRS'], combined['DeltaF1']); return rho, p

    def calculate_ias_performance(self, scenario_results_with_tiers):
        """Calculate IAS performance metrics (precision, recall, F1, review volume)."""
        #Filter to sustained drift period
        sustained = scenario_results_with_tiers[scenario_results_with_tiers['batch_id'] >= self.sustained_drift_start_batch].copy()
        if sustained.empty: print("Warning: No sustained drift data for IAS eval."); nan_m = {'P1':np.nan, 'R1':np.nan, 'F1_1':np.nan, 'V_rev':np.nan}; return nan_m, {'B4':nan_m.copy(), 'B2':nan_m.copy()}
        #Create error flag column
        if 'is_error' not in sustained.columns: sustained['is_error'] = sustained['final_diagnosis_pred'] != sustained['ground_truth_diagnosis']
        if 'ias_tier' not in sustained.columns: sustained['ias_tier'] = 3
        total_err = sustained['is_error'].sum()

        def calc_prf(df, tot_err, tot_rep):
            if df.empty: tp,fp=0,0; fn=tot_err; p=np.nan if tot_err>0 else 1.0; r=0.0 if tot_err>0 else 1.0
            else: tp=df['is_error'].sum(); fp=len(df)-tp; fn=tot_err-tp; p=tp/(tp+fp) if (tp+fp)>0 else 0; r=tp/(tp+fn) if (tp+fn)>0 else (1.0 if tp==0 and fn==0 else 0.0)
            f1=2*p*r/(p+r) if (p+r)>0 else 0; v_rev=len(df)/tot_rep*100 if tot_rep>0 else 0
            return {'P1':p, 'R1':r, 'F1_1':f1, 'V_rev':v_rev}
        #Calculate IAS metrics for Tier 1
        ias_metrics = calc_prf(sustained[sustained['ias_tier']==1], total_err, len(sustained))
        ias_metrics['V_rev'] = (sustained['ias_tier'] <= 2).mean() * 100 # V_rev is Tier 1 + 2
        #Calculate baseline metrics
        baseline_metrics = {}
        b4_ids = self.phase2_results.loc[(self.phase2_results['batch_id'] >= self.sustained_drift_start_batch) & self.phase2_results['Signal_B4'], 'batch_id'].unique()
        baseline_metrics['B4'] = calc_prf(sustained[sustained['batch_id'].isin(b4_ids)], total_err, len(sustained))
        b2_ids = self.phase2_results.loc[(self.phase2_results['batch_id'] >= self.sustained_drift_start_batch) & self.phase2_results['Signal_B2'], 'batch_id'].unique()
        baseline_metrics['B2'] = calc_prf(sustained[sustained['batch_id'].isin(b2_ids)], total_err, len(sustained))
        return ias_metrics, baseline_metrics
