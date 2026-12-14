"""SQC plotting utilities, derived from the original and scoped by PAPER_PARITY.md."""
import pandas as pd
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
import os
import plotly.graph_objects as go
from .config import MonitoringConfig
from .data import DataLoader

class Plotter:
    """Write interactive charts sharing one local plotly.min.js per directory."""
    def __init__(self, config: MonitoringConfig):
        """Initialize Plotter and create output directory."""
        self.config = config
        #Create plots directory
        self.plots_dir = config.get('plots_dir', os.path.join(config.get('output_dir', 'paper_output'), 'plots'))
        os.makedirs(self.plots_dir, exist_ok=True)

    def plot_abrs_chart(self, results_df, title="ABRS Control Chart", phase="phase2"):
        """Plot interactive ABRS control chart with signals and flagged batches."""
        import plotly.graph_objects as go
        ucl_r = self.config.get_model_object('UCL_R')
        flagged_batches = (self.config.get_model_object('flagged_unstable_batches') or []) if phase == 'phase1' else []
        #Ensure batch_id is a column
        if 'batch_id' not in results_df.columns:
            results_df = results_df.reset_index()

        #Load unstable batch violation details
        unstable_map = {}
        try:
            import json as _json
            uf = os.path.join(self.config.get('output_dir', 'paper_output'), 'phase1_unstable_batches.json')
            if os.path.exists(uf):
                with open(uf) as f:
                    info = _json.load(f)
                for b in info.get('unstable_batches', []):
                    unstable_map[b['batch_id']] = b.get('violations', [])
        except Exception:
            pass
        #Build hover text for each point
        hover_texts = []
        for _, row in results_df.iterrows():
            bid = row['batch_id']
            v = row.get('ABRS')
            is_sig = v is not None and ucl_r is not None and not pd.isna(v) and v > ucl_r
            is_flag = bid in flagged_batches
            viols = unstable_map.get(bid, unstable_map.get(int(bid) if isinstance(bid, float) else bid, []))
            tip = f"<b>Batch {bid}</b>"
            if is_sig:
                tip += " ⚠ SIGNAL"
            if is_flag:
                tip += " | Phase I removed"
            tip += f"<br>R_t = {v:.4f}" if v is not None and not pd.isna(v) else "<br>R_t = N/A"
            if ucl_r is not None and not pd.isna(ucl_r):
                tip += f"<br>UCL = {ucl_r:.4f}"
            #Add violation details
            if viols:
                tip += "<br><b>Phase I violations:</b>"
                for vl in viols:
                    direction = "↑ above UCL" if vl.get('type') == 'above_UCL' else "↓ below LCL"
                    tip += f"<br>&nbsp;&nbsp;{vl.get('metric')}: {vl.get('value',0):.4f} ({direction} {vl.get('limit',0):.4f})"
            hover_texts.append(tip)

        fig = go.Figure()
        #Main ABRS line trace
        fig.add_trace(go.Scatter(
            x=results_df['batch_id'],
            y=results_df['ABRS'],
            mode='lines+markers',
            name='ABRS (R_t)',
            line=dict(color='#378ADD', width=1.8),
            marker=dict(
                size=6,
                color=['#E24B4A' if (v is not None and ucl_r is not None
                                    and not pd.isna(v) and v > ucl_r)
                        else '#378ADD' for v in results_df['ABRS']],
            ),
            hovertemplate='%{customdata}<extra></extra>',
            customdata=hover_texts,
        ))
        #Highlight signal points
        sig_mask = results_df['ABRS'].notna()
        if ucl_r is not None and not pd.isna(ucl_r):
            sig_mask = sig_mask & (results_df['ABRS'] > ucl_r)
        else:
            sig_mask = pd.Series([False] * len(results_df))
        if sig_mask.any():
            fig.add_trace(go.Scatter(
                x=results_df.loc[sig_mask, 'batch_id'],
                y=results_df.loc[sig_mask, 'ABRS'],
                mode='markers',
                name='Signal',
                marker=dict(size=13, color='rgba(226,75,74,0.18)',
                        line=dict(color='#E24B4A', width=2)),
                hoverinfo='skip',
            ))
        #Highlight flagged (removed) batches
        flag_mask = results_df['batch_id'].isin(flagged_batches)
        if flag_mask.any():
            fig.add_trace(go.Scatter(
                x=results_df.loc[flag_mask, 'batch_id'],
                y=results_df.loc[flag_mask, 'ABRS'],
                mode='markers',
                name='Phase I flagged',
                marker=dict(size=10, symbol='diamond',
                            color='rgba(239,159,39,0.3)',
                            line=dict(color='#EF9F27', width=2)),
                hoverinfo='skip',
            ))
        #Add UCL horizontal line
        if ucl_r is not None and not pd.isna(ucl_r):
            fig.add_hline(
                y=ucl_r, line_dash='dash', line_color='#EF9F27', line_width=1.5,
                annotation_text=f"UCL = {ucl_r:.3f}",
                annotation_position="right",
                annotation_font_color='#EF9F27'
            )
        #Configure layout
        fig.update_layout(
            title=dict(text=title, font=dict(size=14)),
            xaxis_title='Batch ID',
            yaxis_title='ABRS (R_t)',
            hovermode='closest',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='sans-serif', size=11, color='#1a1a18'),
            margin=dict(l=60, r=120, t=60, b=50),
            xaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)'),
        )
        #Save chart
        fname = os.path.join(self.plots_dir, 'abrs.html')
        fig.write_html(fname, include_plotlyjs='directory')
        print(f"  Saved interactive ABRS chart: {fname}")

    def plot_individual_chart(self, data_df, metric_col, limits_key, title):
        """Plot interactive control chart for a single metric."""
        import plotly.graph_objects as go
        #Get control limits
        limits = self.config.get_chart_param(limits_key)
        if not isinstance(limits, dict):
            print(f"Warning: Limits missing '{limits_key}'. Skip '{title}'.")
            return
        if metric_col not in data_df.columns:
            print(f"Warning: Metric col '{metric_col}' missing. Skip '{title}'.")
            return
        if 'batch_id' not in data_df.columns:
            data_df = data_df.reset_index()
        flagged_batches = self.config.get_model_object('flagged_unstable_batches') or []
        cl = limits.get('CL')
        ucl = limits.get('UCL')
        lcl = limits.get('LCL')
        #Load violation details
        unstable_map = {}
        try:
            import json as _json
            uf = os.path.join(self.config.get('output_dir', 'paper_output'), 'phase1_unstable_batches.json')
            if os.path.exists(uf):
                with open(uf) as f:
                    info = _json.load(f)
                for b in info.get('unstable_batches', []):
                    unstable_map[b['batch_id']] = b.get('violations', [])
        except Exception:
            pass
        #Filter valid data
        plot_data = data_df[['batch_id', metric_col]].dropna()
        if plot_data.empty:
            print(f"Warning: No valid data for '{title}'.")
            return
        #Build hover text for each point
        hover_texts = []
        for _, row in plot_data.iterrows():
            bid = row['batch_id']
            v = row[metric_col]
            is_above = ucl is not None and not pd.isna(ucl) and v > ucl
            is_below = lcl is not None and not pd.isna(lcl) and v < lcl
            is_flag = bid in flagged_batches
            viols = unstable_map.get(bid, unstable_map.get(
                int(bid) if isinstance(bid, float) else bid, []))
            tip = f"<b>Batch {int(bid) if isinstance(bid, float) else bid}</b>"
            if is_above:
                tip += " ⚠ above UCL"
            elif is_below:
                tip += " ⚠ below LCL"
            else:
                tip += " ✓ in control"
            if is_flag:
                tip += " | Phase I removed"
            tip += f"<br>{metric_col} = {v:.5f}"
            if ucl is not None and not pd.isna(ucl):
                tip += f"<br>UCL = {ucl:.5f}"
            if cl is not None and not pd.isna(cl):
                tip += f"<br>CL = {cl:.5f}"
            if lcl is not None and not pd.isna(lcl):
                tip += f"<br>LCL = {lcl:.5f}"
            #Add deviation percentage
            if (is_above or is_below) and cl is not None and not pd.isna(cl) and cl != 0:
                lim_val = ucl if is_above else lcl
                dev = abs(v - lim_val) / abs(cl) * 100
                tip += f"<br>deviation from limit: {dev:.1f}%"
            #Add violation details
            if viols:
                tip += "<br><b>Phase I violations:</b>"
                for vl in viols:
                    direction = "↑ UCL" if vl.get('type') == 'above_UCL' else "↓ LCL"
                    tip += (f"<br>&nbsp;&nbsp;{vl.get('metric')}: "
                        f"{vl.get('value',0):.4f} ({direction})")
            hover_texts.append(tip)
        #Determine point colors based on control status
        point_colors = []
        for v in plot_data[metric_col]:
            is_above = ucl is not None and not pd.isna(ucl) and v > ucl
            is_below = lcl is not None and not pd.isna(lcl) and v < lcl
            point_colors.append('#E24B4A' if is_above or is_below else '#378ADD')

        fig = go.Figure()
        #Main metric line trace
        fig.add_trace(go.Scatter(
            x=plot_data['batch_id'],
            y=plot_data[metric_col],
            mode='lines+markers',
            name=metric_col,
            line=dict(color='#378ADD', width=1.5),
            marker=dict(size=5, color=point_colors),
            hovertemplate='%{customdata}<extra></extra>',
            customdata=hover_texts,
        ))
        #Highlight points outside control limits
        outside_mask = pd.Series([False] * len(plot_data), index=plot_data.index)
        if ucl is not None and not pd.isna(ucl):
            outside_mask = outside_mask | (plot_data[metric_col] > ucl)
        if lcl is not None and not pd.isna(lcl):
            outside_mask = outside_mask | (plot_data[metric_col] < lcl)
        outside = plot_data[outside_mask]
        if not outside.empty:
            fig.add_trace(go.Scatter(
                x=outside['batch_id'],
                y=outside[metric_col],
                mode='markers',
                name='Outside limits',
                marker=dict(size=10, color='rgba(226,75,74,0.2)',
                            line=dict(color='#E24B4A', width=2)),
                hoverinfo='skip',
            ))
        #Highlight flagged batches
        flagged_data = plot_data[plot_data['batch_id'].isin(flagged_batches)]
        if not flagged_data.empty:
            fig.add_trace(go.Scatter(
                x=flagged_data['batch_id'],
                y=flagged_data[metric_col],
                mode='markers',
                name='Phase I flagged',
                marker=dict(size=9, symbol='x',
                            color='rgba(239,159,39,0.4)',
                            line=dict(color='#EF9F27', width=2)),
                hoverinfo='skip',
            ))
        #Add control limit lines
        if cl is not None and not pd.isna(cl):
            fig.add_hline(y=cl, line_color='#1D9E75', line_width=1.3,
                        annotation_text=f"CL={cl:.4f}",
                        annotation_position="right",
                        annotation_font_color='#1D9E75')
        if ucl is not None and not pd.isna(ucl):
            fig.add_hline(y=ucl, line_dash='dash', line_color='#E24B4A', line_width=1.3,
                        annotation_text=f"UCL={ucl:.4f}",
                        annotation_position="right",
                        annotation_font_color='#E24B4A')
        if lcl is not None and not pd.isna(lcl) and lcl >= 0:
            fig.add_hline(y=lcl, line_dash='dash', line_color='#E24B4A', line_width=1.3,
                        annotation_text=f"LCL={lcl:.4f}",
                        annotation_position="right",
                        annotation_font_color='#E24B4A')
        #Configure layout
        fig.update_layout(
            title=dict(text=title, font=dict(size=13)),
            xaxis_title='Batch ID',
            yaxis_title=metric_col,
            hovermode='closest',
            legend=dict(orientation='h', yanchor='bottom', y=1.02,
                        xanchor='right', x=1),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='sans-serif', size=11, color='#1a1a18'),
            margin=dict(l=60, r=120, t=60, b=50),
            xaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)'),
        )
        #Save chart with sanitized filename
        safe = f"chart_{metric_col}_{limits_key}".replace(
            '/', '_').replace(' ', '_').replace(':', '_')[:100]
        fname = os.path.join(self.plots_dir, f"{safe}.html")
        fig.write_html(fname, include_plotlyjs='directory')
        print(f"  Saved interactive chart: {fname}")

    def plot_myt_contributions(self, contributions, title="MYT Decomposition"):
        import plotly.graph_objects as go
        #Validate input
        if not contributions or not isinstance(contributions, dict):
            print("Skipping MYT plot: No valid contributions.")
            return
        valid = {k: v for k, v in contributions.items() if pd.notna(v)}
        if not valid:
            print("Skipping MYT plot: No non-NaN contributions.")
            return

        labels = list(valid.keys())
        values = list(valid.values())
        # Signed terms may be negative or exceed 100%. Leave room for labels
        # on both sides of zero, even for a zero-distance decomposition.
        lower, upper = min(0, min(values)), max(0, max(values))
        padding = max(1.0, (upper - lower) * 0.15)
        colors = ['#E24B4A' if abs(v) >= 20 else '#EF9F27' if abs(v) >= 10 else '#378ADD'
                  for v in values]
        fig = go.Figure(go.Bar(
            x=values,
            y=labels,
            orientation='h',
            marker_color=colors,
            hovertemplate='<b>%{y}</b><br>Signed contribution: %{x:.1f}%<extra></extra>',
            text=[f"{v:.1f}%" for v in values],
            textposition='outside',
        ))
        fig.update_layout(
            title=dict(text=title, font=dict(size=13)),
            xaxis_title="Signed contribution to R_t² (%)",
            yaxis_title="MPSV component",
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='sans-serif', size=11, color='#1a1a18'),
            margin=dict(l=200, r=80, t=60, b=50),
            xaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)',
                       range=[lower - padding, upper + padding], zeroline=True),
            yaxis=dict(autorange='reversed'),
            hovermode='closest',
            showlegend=False,
        )
        fname = os.path.join(self.plots_dir, 'myt_decomp.html')
        fig.write_html(fname, include_plotlyjs='directory')
        print(f"  Saved interactive MYT chart: {fname}")

    def plot_ias_summary(self, ias_results_df, title="IAS Tier Distribution"):
        """Plot bar chart of IAS tier distribution."""
        import plotly.graph_objects as go
        #Validate input
        if 'ias_tier' not in ias_results_df.columns:
            print("Skipping IAS plot: ias_tier missing.")
            return
        ias_results_df = ias_results_df.copy()
        ias_results_df['ias_tier'] = ias_results_df['ias_tier'].fillna('Unknown')
        tier_counts = ias_results_df['ias_tier'].value_counts().sort_index()
        if tier_counts.empty:
            print("Skipping IAS plot: No tier data.")
            return
        #Define tier labels and colors
        tier_map = {
            1: 'Tier 1: urgent',
            2: 'Tier 2: priority',
            3: 'Tier 3: log only',
            4: 'Tier 4: pass',
            'Unknown': 'Unknown'
        }
        tier_colors = {
            1: '#E24B4A', 2: '#EF9F27', 3: '#378ADD', 4: '#1D9E75', 'Unknown': '#888780'
        }
        tier_desc = {
            1: 'ABRS signal with contradiction or neutral. Immediate review required.',
            2: 'ABRS signal with entailment, or contradiction without an ABRS signal. Priority review.',
            3: 'No ABRS signal: neutral or entailment below the high-confidence threshold. Log for review.',
            4: 'High-confidence entailment without an ABRS signal. Pass.',
            'Unknown': 'Tier could not be determined.'
        }

        total = tier_counts.sum()
        labels = [tier_map.get(int(k) if str(k).isdigit() else k, str(k))
                for k in tier_counts.index]
        colors = [tier_colors.get(int(k) if str(k).isdigit() else k, '#888780')
                for k in tier_counts.index]
        #Build hover text
        hover_texts = []
        for k, cnt in tier_counts.items():
            tk = int(k) if str(k).isdigit() else k
            pct = cnt / total * 100
            desc = tier_desc.get(tk, '')
            hover_texts.append(
                f"<b>{tier_map.get(tk, str(tk))}</b><br>"
                f"Reports: {cnt:,} ({pct:.1f}%)<br>{desc}"
            )
        fig = go.Figure(go.Bar(
            x=labels,
            y=tier_counts.values,
            marker_color=colors,
            hovertemplate='%{customdata}<extra></extra>',
            customdata=hover_texts,
            text=[f"{c:,}<br>({c/total*100:.1f}%)" for c in tier_counts.values],
            textposition='outside',
        ))
        fig.update_layout(
            title=dict(text=title, font=dict(size=13)),
            xaxis_title='IAS Tier',
            yaxis_title='Number of reports',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='sans-serif', size=11, color='#1a1a18'),
            margin=dict(l=60, r=40, t=60, b=80),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)',
                    range=[0, tier_counts.max() * 1.25]),
            hovermode='closest',
            showlegend=False,
        )
        fname = os.path.join(self.plots_dir, 'ias_summary.html')
        fig.write_html(fname, include_plotlyjs='directory')
        print(f"  Saved interactive IAS chart: {fname}")

    #Main Orchestration Script (FINAL VERSION with Corrected TEST/FULL Data Handlsg & Resume)
