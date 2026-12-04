import pandas as pd
import streamlit as st
from reliability_analysis import build_report


@st.cache_data(show_spinner='Evaluating NFL prediction reliability...')
def load_reliability_report():
    return build_report()


def show_reliability_dashboard():
    st.header('Model Reliability')
    st.caption('Historical backtesting, probability reliability, and feature-data checks.')
    try:
        r = load_reliability_report()
    except Exception as exc:
        st.error(f'Reliability report could not be generated: {exc}')
        return

    st.info(f"Validation-selected algorithm: {r['selected']}. The 2025 season has already been inspected during development; treat it as a historical benchmark, not a fresh blind test.")
    st.subheader('Walk-forward results')
    folds = r['folds'].copy()
    st.dataframe(folds.style.format({'Accuracy': '{:.1%}', 'Always home accuracy': '{:.1%}',
                                     'Brier': '{:.4f}', 'Log Loss': '{:.4f}'}),
                 use_container_width=True, hide_index=True)
    chart = folds.set_index('Season')[['Accuracy', 'Always home accuracy']] * 100
    st.line_chart(chart)
    st.caption('For each season, the model trains only on earlier seasons. The algorithm and hyperparameters were selected using 2023–2024, so those years are not an unbiased model-selection assessment.')

    st.subheader('EPA, Elo & feature data checks')
    st.dataframe(r['quality'], use_container_width=True, hide_index=True)
    if r['quality'].iloc[0]['Result'] == 'No':
        st.warning('EPA game data is missing. Run build_epa.py --download before judging the impact of EPA features.')

    st.subheader('2025 probability reliability')
    a, b, c = st.columns(3)
    a.metric('Brier score', f"{r['raw_metrics']['Brier']:.4f}")
    b.metric('Log loss', f"{r['raw_metrics']['Log Loss']:.4f}")
    c.metric('2025 games', f"{r['raw_metrics']['Games']:,}")
    bins = r['calibration'].copy()
    if not bins.empty:
        bins['Ideal calibration'] = bins['predicted']
        bins = bins.rename(columns={'predicted': 'Mean predicted home win %',
                                    'observed': 'Observed home win %'})
        st.scatter_chart(bins, x='Mean predicted home win %', y='Observed home win %', size='games')
        st.dataframe(bins.style.format({'Mean predicted home win %': '{:.1%}',
                                        'Observed home win %': '{:.1%}',
                                        'Ideal calibration': '{:.1%}'}),
                     use_container_width=True, hide_index=True)
    st.caption('For well-calibrated predictions, the observed home-win rate should approximately match the predicted home-win probability. Small bins are noisy.')

    st.subheader('Accuracy by prediction confidence')
    st.caption('Confidence is the larger of home-win and away-win probability. Higher confidence reduces the number of eligible games.')
    conf = r['confidence'].copy()
    st.dataframe(conf.style.format({'Minimum confidence': '{:.0%}', 'Coverage': '{:.1%}',
                                    'Accuracy': '{:.1%}'}), use_container_width=True, hide_index=True)
    st.caption('A high accuracy at a strict cutoff applies only to that subset, not the entire NFL season.')

    st.subheader('Experimental probability calibration')
    before = r['raw_metrics']
    after = r['calibrated_metrics']
    st.write(f"Isotonic calibration trained on 2023–2024 out-of-fold predictions: 2025 Brier **{before['Brier']:.4f} → {after['Brier']:.4f}**; 2025 log loss **{before['Log Loss']:.4f} → {after['Log Loss']:.4f}**.")
    st.caption('This is an experiment only. The live predictor continues using its original probabilities. Use fresh future seasons before deciding to deploy calibration.')

    st.subheader('Historical 2025 prediction log')
    st.caption('Reconstructed historical backtest predictions, NOT predictions saved before kickoff. These rows do not prove a live track record.')
    history = r['history'].copy()
    st.dataframe(history.style.format({'Home win probability': '{:.1%}', 'Confidence': '{:.1%}'}),
                 use_container_width=True, hide_index=True)
    st.download_button('Download 2025 backtest predictions (CSV)',
                       history.to_csv(index=False).encode('utf-8'),
                       file_name='nfl_2025_backtest_predictions.csv', mime='text/csv')
