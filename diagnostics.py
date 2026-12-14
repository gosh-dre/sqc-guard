"""Correlation diagnostics and deterministic paper-method feature selection."""
import numpy as np
from numpy.linalg import LinAlgError

def check_multicollinearity(batch_df, corr_threshold = 0.85):
    """Analyze multicollinearity via correlation matrix and VIF scores."""
    #Extracting only numeric columns
    numeric_df = batch_df.select_dtypes(include=[np.number]).copy()
    #Return empty results if insufficient columns
    if numeric_df.empty or numeric_df.shape[1] <2:
        return{
            "correlation_matrix" : None,
            "high_corr_pairs" : [],
            "vif_scores" : {}
        }
    #Compute correlation matrix
    corr_matrix = numeric_df.corr()

    #Identifying high correlation pairs
    high_corr_pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            if abs(corr_matrix.iloc[i,j]) >= corr_threshold:
                high_corr_pairs.append((
                    cols[i],
                    cols[j],
                    corr_matrix.iloc[i, j]
                ))

    # VIF Calculation requires more rows than columns
    vif_scores = {}
    x = numeric_df.dropna().values

    if x.shape[0] < x.shape[1] + 1:
        return {
            "correlation_matrix" : corr_matrix,
            "high_corr_pairs" : high_corr_pairs,
            "vif_scores" : {c: np.nan for c in numeric_df.columns}
    }

    try:
        #VIF is the diagonal of the inverse correlation matrix, not inverse X'X.
        if not np.isfinite(x).all() or (np.std(x, axis=0) <= 0).any():
            raise LinAlgError('VIF needs finite, varying columns.')
        inverse_correlation = np.linalg.inv(np.corrcoef(x, rowvar=False))
        vif_scores = dict(zip(numeric_df.columns, np.diag(inverse_correlation)))

    except LinAlgError:
        #Singular matrix, return infinity
        vif_scores  = {c: np.inf for c in numeric_df.columns}

    return {
        "correlation_matrix" : corr_matrix,
        "high_corr_pairs" : high_corr_pairs,
        "vif_scores": vif_scores
    }

def select_uncorrelated_metrics(batch_stats_df, mpsv_candidates, correlation_threshold=0.85):
    """Select finite, varying coordinates with pairwise absolute r < threshold.

    Candidate order resolves ties. Undefined correlations never count as proof
    of independence. The caller records exclusions for review.
    """
    if not np.isfinite(correlation_threshold) or not 0 < correlation_threshold <= 1:
        raise ValueError('Correlation threshold must be in (0, 1].')
    candidates = list(dict.fromkeys(mpsv_candidates))
    if not candidates:
        return []
    values = batch_stats_df[candidates].to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Correlation screening requires at least two finite observations.')
    if (np.std(values, axis=0) <= 0).any():
        raise ValueError('Constant coordinates cannot enter correlation screening.')
    corr_matrix = batch_stats_df[candidates].corr().abs()

    #Greedy selection: pick metrics with lowest correlation to already selected
    selected = []
    remaining = candidates.copy()

    while remaining:
        #Start with metric that has lowest average correlation with already selected
        if not selected:
            #Pick first metric
            selected.append(remaining[0])
            remaining.remove(remaining[0])
        else:
            best_metric = None
            lowest_max_corr = 1.0

            #Find metric with lowest max correlation to selected set
            for metric in remaining:
                # Find max correlation with already selected metrics
                max_corr = max(corr_matrix.loc[metric, sel] for sel in selected)

                if np.isfinite(max_corr) and max_corr < lowest_max_corr:
                    lowest_max_corr = max_corr
                    best_metric = metric

            #Add if below threshold, else stop
            if best_metric and lowest_max_corr < correlation_threshold:
                selected.append(best_metric)
                remaining.remove(best_metric)
            else:
                break  # No more uncorrelated metrics found

    return selected
