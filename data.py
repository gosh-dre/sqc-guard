"""Input preparation and the accepted paper's chronological phase separation.

The manuscript does not specify a remainder rule or random seed. This version
buffers short final batches without analysing them and uses seed 42 by default.
Both choices are explicit configuration, not reported experimental parameters.
"""
import pandas as pd
import numpy as np
import re
from .config import MonitoringConfig

class DataLoader:
    """Handles loading operational data and text processing."""
    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.baseline_vocab = self.config.get_model_object('baseline_vocab') # Load if exists

        if not self.baseline_vocab or not isinstance(self.baseline_vocab, set):
            print("DataLoader init: Baseline vocabulary not yet loaded/valid.")
            self.baseline_vocab = set()

    def _extract_conclusion_text(self, full_text):
        """
        Extracts text starting right after the first occurrence of the word
        'conclusion' (case-insensitive). If 'conclusion' is not found,
        returns the entire original text.
        """
        if not isinstance(full_text, str):
            return

        # Find the first occurrence of 'conclusion' case-insensitively
        # Use word boundaries (\b) to avoid matching words like 'conclusions' partially if needed,
        # but a simple search is often sufficient for section headers.
        # Adding optional colon and spaces/newlines *after* the word for flexibility.
        search_term = 'conclusion'
        try:
            # Find index of the end of the first match of "conclusion"
            # re.IGNORECASE makes it case-insensitive
            # We search for the word possibly followed by 's', then whitespace/colon/newline
            pattern = re.compile(r'\b' + search_term + r's?[\s:]*', re.IGNORECASE)
            match = pattern.search(full_text)

            if match:
                # Start index is the position *after* the matched pattern
                start_index = match.end()
                # Return everything from that point onwards, stripped
                return full_text[start_index:].strip()
            else:
                # If the word 'conclusion' is not found, return the whole text stripped
                return full_text.strip()
        except Exception as e:
             print(f"Warning: Regex error during conclusion extraction: {e}")
             # Fallback to return full text on regex error
             return full_text.strip()

    def _preprocess_text(self, text):
        """Applies basic text cleaning:lowercase, remove special chars, normalize whitespace."""
        if not isinstance(text, str): return ""
        text = text.lower()
        text = re.sub(r'[^\w\s.\-]', '', text) # Keep periods/hyphens potentially relevant
        text = re.sub(r'\s+', ' ', text).strip() # Normalize whitespace
        return text

    def load_and_preprocess_data(self, filepath_or_df, id_col='Spec_ID', text_col='FullText', timestamp_col='timestamp'):
        """Loads operational data, extracts relevant text, preprocesses, calculates length and assigns batches."""

        if isinstance(filepath_or_df, pd.DataFrame):
            df = filepath_or_df.copy(deep=True)
        else:
            filepath = str(filepath_or_df)

            if filepath.endswith('.csv'):
                df = pd.read_csv(filepath, dtype={id_col: str})
            elif filepath.endswith('.tsv'):
                df = pd.read_csv(filepath, sep='\t', dtype={id_col: str})
            elif filepath.endswith('.xlsx'):
                df = pd.read_excel(filepath, dtype={id_col: str})
            else:
                raise ValueError('Unsupported input format. Use CSV, TSV or XLSX.')

        required_cols = [id_col, text_col, timestamp_col]

        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns: {required_cols}")
        df.rename(columns={id_col:'report_id', text_col:'raw_text', timestamp_col:'timestamp'}, inplace=True)
        ids = df['report_id'].astype(str)
        if df['report_id'].isna().any() or ids.str.strip().eq('').any() or ids.duplicated().any():
            raise ValueError("Report IDs must be present and unique.")
        df['report_id'] = ids
        print("Processing text...")
        df['text_for_pipeline'] = df['raw_text'].apply(self._extract_conclusion_text)
        df['text'] = df['text_for_pipeline'].apply(self._preprocess_text)
        df['text_length'] = df['text'].apply(lambda x: len(x.split()) if isinstance(x,str) else 0)
        excluded_ids = df.loc[df['text_length'] <= 1, 'report_id'].tolist()
        original_len = len(df); df = df[df['text_length'] > 1].copy()
        if len(df) < original_len: print(f"  Removed {original_len - len(df)} records with short/empty processed text.")
        if df.empty:
            raise ValueError('No valid report text remains after preprocessing.')
        # Do not buffer or discard records before the global 60/40 split.
        df = self.chronological(df, 'timestamp')
        df['batch_id'] = np.arange(len(df)) // int(self.config.get('reports_per_batch_aim', 30))
        print(f"Prepared {len(df)} reports; phase-specific batching follows the temporal split.")
        result = df[['report_id', 'raw_text', 'text', 'timestamp', 'batch_id', 'text_length']].copy()
        result.attrs['preprocessing_excluded_report_ids'] = excluded_ids
        return result


    def build_vocab_from_data(self, data_df, text_col='text'):
        """Builds and returns vocabulary from processed text column."""
        print("Building vocabulary from provided data...")
        if text_col not in data_df.columns: print(f"Error: Text column '{text_col}' not found."); return set()
        vocab = set()
        # Ensure iteration handles potential NaNs gracefully
        for text in data_df[text_col].dropna():
            if isinstance(text, str): vocab.update(text.split())
        print(f"Build vocabulary with {len(vocab)} words.")
        self.baseline_vocab = vocab
        return vocab


    @staticmethod
    def chronological(df, date_col="timestamp"):
        """Validate timestamps and sort deterministically without dropping rows."""
        result = df.copy()
        if date_col not in result or 'report_id' not in result:
            raise ValueError("Chronological preparation requires timestamps and report IDs.")
        values = result[date_col]
        if not pd.api.types.is_datetime64_any_dtype(values):
            # Numeric years must not be interpreted as nanoseconds since 1970.
            strings = values.astype(str).str.replace(r'\.0$', '', regex=True)
            years = strings.str.fullmatch(r'\d{4}')
            strings = strings.where(~years, strings + '-01-01')
            result[date_col] = pd.to_datetime(strings, errors='coerce', format='mixed', utc=True)
        if result[date_col].isna().any():
            raise ValueError("Invalid or missing timestamps; chronology cannot be established.")
        if result['report_id'].isna().any() or result['report_id'].astype(str).str.strip().eq('').any():
            raise ValueError("Missing report ID.")
        result['report_id'] = result['report_id'].astype(str)
        if result['report_id'].duplicated().any():
            raise ValueError("Duplicate report IDs are not allowed.")
        return result.sort_values([date_col, 'report_id'], kind='mergesort').reset_index(drop=True)

    def split_periods(self, df, date_col="timestamp"):
        """Earliest 60% of the entire corpus, followed by the remaining 40%."""
        ordered = self.chronological(df, date_col)
        cut = int(np.floor(len(ordered) * 0.6))
        if cut < 30 or len(ordered) - cut < 30:
            raise ValueError("The 60/40 split needs at least 30 reports in each period.")
        return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()

    def _count_batches(self, df, batch_col="batch_id"):
        target = int(self.config.get('reports_per_batch_aim', 30))
        if target < 30:
            raise ValueError("Paper batching requires at least 30 reports per batch.")
        if len(df) < 30:
            raise ValueError("Too few reports for a paper batch (minimum 30).")
        result = df.copy().reset_index(drop=True)
        policy = self.config.get('batch_remainder_policy', 'buffer')
        if policy not in ('buffer', 'raise'):
            raise ValueError("batch_remainder_policy must be 'buffer' or 'raise'.")
        if policy == 'raise' and len(result) % target:
            raise ValueError("Incomplete final batch under the configured remainder policy.")
        usable = len(result) // target * target
        if usable == 0:
            raise ValueError("Too few reports for one complete configured batch.")
        buffered = result.iloc[usable:]['report_id'].tolist()
        result = result.iloc[:usable].copy()
        result[batch_col] = np.arange(usable) // target
        result.attrs['buffered_report_ids'] = buffered
        return result

    def _create_batches(self, df, date_col):
        return self._count_batches(self.chronological(df, date_col))

    def _create_randomised_batches(self, df, id_col="report_id", batch_col="batch_id"):
        """
        Phase I batching:
        Randomises report order
        Creates count-based integer batches
        """
        if id_col not in df.columns:
            raise ValueError(f"Missing required column: {id_col}")
        seed = self.config.get('random_seed', 42)
        if seed is None:
            raise ValueError("Set random_seed explicitly for reproducible Phase-I batching.")
        ordered = self.chronological(df)
        return self._count_batches(ordered.sample(frac=1.0, random_state=seed), batch_col)


    def assign_batches(self, df, date_col, phase="phase1"):
        """
        One entry point:
        phase1 -> random (if config randomise_batches True)
        phase2 -> sequential
        """
        if phase not in ('phase0', 'phase1', 'phase2'):
            raise ValueError("Unknown phase.")
        if phase == "phase1":
            return self._create_randomised_batches(df)
        return self._create_batches(df, date_col)
