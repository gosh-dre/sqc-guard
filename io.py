"""SQC io utilities, derived from the original and scoped by PAPER_PARITY.md."""
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
import json
import sys

def get_processed_ids(jsonl_filepath):
    """Read processed IDs without logging record contents, IDs or paths."""
    processed_ids = set()
    try:
        # Decode each line separately so corrupt text cannot hide later records.
        with open(jsonl_filepath, 'rb') as f:
            for line_number, line in enumerate(f, start=1):
                try:
                    data = json.loads(line.decode('utf-8'))
                    if not isinstance(data, dict) or 'report_id' not in data:
                        raise ValueError('Missing report_id')
                    processed_ids.add(str(data['report_id']))
                except (ValueError, RecursionError):
                    print(f"Warning: Skipping malformed JSONL line {line_number}.", file=sys.stderr)
    except FileNotFoundError:
        return processed_ids
    except OSError:
        print("Error reading processed report IDs. Results may be incomplete.", file=sys.stderr)
    print(f"Found {len(processed_ids)} previously processed report IDs.")
    return processed_ids

def get_adaptive_batch_config(n_total_reports: int) -> dict:
    THRESHOLDS = [
        (10_000,        30,  20),
        (25_000,        50,  25),
        (50_000,        75,  30),
        (75_000,        100, 35),
        (float('inf'),  150, 40),
    ]
    for upper, batch_size, min_stable in THRESHOLDS:
        if n_total_reports <= upper:
            break
    print(f"Adaptive config: {n_total_reports:,} reports → batch_size={batch_size}, min_stable={min_stable}")
    return {
        'reports_per_batch': batch_size,
        'min_stable_batches': min_stable,
        'subgroup_freq': str(batch_size)
    }
