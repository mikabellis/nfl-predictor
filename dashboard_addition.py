import pandas as pd
import streamlit as st

def show_advanced_stats(team_stats,home,away,home_name=None,away_name=None):
    if home not in team_stats or away not in team_stats:
        st.info('No advanced statistics available for this matchup.')
        return
    h,a=team_stats[home],team_stats[away]
    home_name=home_name or home
    away_name=away_name or away
    fields=[('Last 5 win %',3,'pct'),('Last 5 point margin',4,'number'),
            ('Strength of schedule',5,'pct'),('Season point margin',6,'number'),
            ('Elo rating',7,'elo'),('Weighted recent margin',8,'number'),
            ('Weighted recent win %',9,'pct'),('Offensive EPA/play',10,'epa'),
            ('Defensive EPA allowed/play',11,'epa')]
    def fmt(x,kind):
        return f'{x:.0%}' if kind=='pct' else f'{x:.0f}' if kind=='elo' else f'{x:+.3f}' if kind=='epa' else f'{x:+.1f}'
    st.subheader('Recent Form & Advanced Statistics')
    table=pd.DataFrame([{'Statistic':label,home_name:fmt(h[idx],kind),away_name:fmt(a[idx],kind)} for label,idx,kind in fields])
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.bar_chart(pd.DataFrame({home_name:[h[4],h[6],h[8]],away_name:[a[4],a[6],a[8]]},index=['Last 5 margin','Season margin','Weighted margin']))
    st.caption('EPA/play is based on the optional data/epa_games.csv. Without it, EPA values are neutral zero and cannot improve predictions. Defensive EPA allowed: lower is better.')
