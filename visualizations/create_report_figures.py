"""Generate every analysis figure in the AAAI report from bundled competition data.

Run: python visualizations/create_report_figures.py

Tournament outcome labels are used for EDA and historical evaluation only;
none of these plotting functions supply features to the prediction models.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

PROJECT_ROOT=Path(__file__).resolve().parents[1]
R=PROJECT_ROOT/'data/reference/final';F=PROJECT_ROOT/'visualizations/figures';F.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(R/'historical_oof.csv')
abl=pd.read_csv(R/'ablation.csv')
seasons=pd.read_csv(R/'season_gains.csv').sort_values('Season')
conf=pd.read_csv(R/'confidence_bins.csv')
NAVY='#285a78';SLATE='#9aaab7';INK='#1c2d3b';RED='#b0635f';GRID='#dce4e8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8.7,'xtick.labelsize':7.2,'ytick.labelsize':7.2,'savefig.dpi':270,'axes.spines.top':False,'axes.spines.right':False})
def save(name,fig):
 fig.savefig(F/name,dpi=270,bbox_inches='tight',facecolor='white',pad_inches=.09);plt.close(fig)

def chart_style(ax):
 ax.grid(axis='x',color=GRID,lw=.65);ax.set_axisbelow(True)
 ax.tick_params(axis='both',length=2.4,width=.7)

# Figure 1: simplified four family feature mapping, large labels only.
fig,ax=plt.subplots(figsize=(3.34,2.03));ax.set_axis_off();ax.set_xlim(0,1);ax.set_ylim(0,1)
labels=[('Performance',.12),('Ratings',.35),('Schedule',.59),('Tournament\ncontext',.85)]
for text,x in labels:
 ax.text(x,.84,text,fontsize=7.7 if x<.8 else 7.3,ha='center',va='center',weight='bold',linespacing=1.10,color=INK)
 ax.add_patch(FancyArrowPatch((x,.72),(.5,.555),arrowstyle='-|>',mutation_scale=8.3,lw=.92,color=NAVY))
ax.text(.5,.48,'Team-level representations',fontsize=8.7,ha='center',va='center',weight='bold',color=INK)
ax.add_patch(FancyArrowPatch((.5,.417),(.5,.258),arrowstyle='-|>',mutation_scale=8.8,lw=1,color=NAVY))
ax.text(.5,.19,'Signed matchup features',fontsize=8.7,ha='center',va='center',weight='bold',color=INK)
fig.tight_layout(pad=.15);save('figure1_features.png',fig)

# Figure 2: simplified pipeline; no subtitle, number, boxes, background.
fig,ax=plt.subplots(figsize=(3.32,2.63));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
flow=['Pre-tournament information','Complementary models','Probability ensemble','Division-specific calibration','Matchup win probabilities']
y=np.array([.88,.695,.51,.325,.14])
for name,yy in zip(flow,y):ax.text(.5,yy,name,ha='center',va='center',fontsize=8.8,fontweight='bold',color=INK)
for high,low in zip(y[:-1],y[1:]):ax.add_patch(FancyArrowPatch((.5,high-.057),(.5,low+.055),arrowstyle='-|>',mutation_scale=9,lw=.95,color=NAVY))
fig.tight_layout(pad=.15);save('figure2_pipeline.png',fig)

# Figure 3: selected chronological folds for clarity.
fig,ax=plt.subplots(figsize=(3.33,1.84));yr=[15,16,17,18,19,21,22,23,24,25]
folds=[('2017',[15,16],17),('2018',[15,16,17],18),('2021',[15,16,17,18,19],21),('2025',[15,16,17,18,19,21,22,23,24],25)]
for r,(label,train,val) in enumerate(folds):
 row=len(folds)-1-r
 for j,year in enumerate(yr):
  c = NAVY if year==val else SLATE if year in train else '#f7f9fa'
  ax.add_patch(plt.Rectangle((j,row-.35),.9,.71,facecolor=c,edgecolor='#e3e9ec',lw=.55))
  if year==val:ax.text(j+.45,row,str(year),color='white',fontsize=6.2,va='center',ha='center',fontweight='bold')
ax.set_yticks(range(4),[r[0] for r in folds[::-1]]);ax.set_xticks(np.arange(len(yr))+.45,[f'{v:02}' for v in yr]);ax.tick_params(length=0,pad=3)
ax.set_xlim(-.1,10.0);ax.set_ylim(-.55,3.55)
for sp in ax.spines.values():sp.set_visible(False)
fig.subplots_adjust(bottom=.26,left=.16,right=.99,top=.99);save('figure3_temporal.png',fig)

# Figure 4: combined calibration gain over equal blend.
def brier(t,c):return np.mean((t[c].to_numpy()-t.Target.to_numpy())**2)
fig,ax=plt.subplots(figsize=(3.35,1.99));categories=['Men’s correction','+ Women’s correction']; ypos=np.array([1,0]);height=.26
for period,start,offset,col in [('2015–2025',2015,.14,SLATE),('2021–2025',2021,-.14,NAVY)]:
 t=df[df.Season>=start]; base=brier(t,'V7Probability');v=[(base-brier(t,k))*1e4 for k in ['V9Probability','V10Probability']]
 ax.barh(ypos+offset,v,height=height,color=col,label=period)
ax.set_yticks(ypos,categories);ax.set_xlim(0,5.1);ax.set_xlabel('Brier gain over blend (×10⁻⁴)');chart_style(ax)
fig.subplots_adjust(left=.32,right=.99,bottom=.24,top=.99);save('figure4_gains.png',fig)

# Figure 5: point-range relative improvement over first underlying model.
fig,ax=plt.subplots(figsize=(3.43,2.31));labels=['Team-strength','Seed/history expert','Equal blend','+ Men’s calibration','+ Women’s calibration']
columns=['V4Probability','V5Probability','V7Probability','V9Probability','V10Probability'];y=np.arange(len(labels))[::-1]
for period,start,col in [('2015–2025',2015,SLATE),('2021–2025',2021,NAVY)]:
 t=df[df.Season>=start];baseline=brier(t,'V4Probability')
 vals=[(baseline-brier(t,c))*1e4 for c in columns]
 ax.plot(vals,y,'o',color=col,ms=4.9,label=period,zorder=3)
 # visual guide between two periods for same method added below after second series.
 if start==2015:broad=np.array(vals)
 else:recent=np.array(vals)
for yi,a,b in zip(y,broad,recent):ax.hlines(yi,min(a,b),max(a,b),color='#c8d0d5',lw=1.05,zorder=1)
ax.axvline(0,color='#61727e',lw=.8);ax.set_yticks(y,labels);ax.set_xlim(-.8,12)
ax.set_xlabel('Brier reduction vs team-strength (×10⁻⁴)');chart_style(ax)
fig.subplots_adjust(left=.39,right=.99,bottom=.19,top=.985);save('figure5_models.png',fig)

# Figure 6: calibration ablations, point-range / Brier gain instead of nearly identical bars.
fig,ax=plt.subplots(figsize=(3.43,2.17));labels=['Unchanged base','Linear odd-logit','Bounded-center only','Two-term nonlinear']
names=['V9 incumbent','Linear odd-logit control','Bounded-center term only','Two-term odd rational calibrator'];y=np.arange(4)[::-1]
results=[]
for period,period_raw,col in [('2015–2025','2015-2025',SLATE),('2021–2025','2021-2025',NAVY)]:
 vals=[]
 for name in names:
  g=abl[(abl.Period==period_raw)&(abl.Division=='W')&(abl.Candidate==name)]
  assert len(g)==1,name
  vals.append(float(g.GainVsV9.iloc[0])*1e4)
 results.append(vals);ax.plot(vals,y,'o',color=col,ms=5,label=period,zorder=3)
for yi,a,b in zip(y,*results):ax.hlines(yi,min(a,b),max(a,b),color='#c8d0d5',lw=1.05,zorder=1)
ax.axvline(0,lw=.8,color='#61727e');ax.set_yticks(y,labels);ax.set_xlim(-1.7,5.7)
ax.set_xlabel('Brier gain vs unchanged (×10⁻⁴)');chart_style(ax)
fig.subplots_adjust(left=.40,right=.99,bottom=.22,top=.985);save('figure6_ablation.png',fig)

# Figure 7: gains by season.
fig,ax=plt.subplots(figsize=(3.33,1.93));s=seasons;val=s.Gain.to_numpy()*1e3;x=np.arange(len(s))
ax.bar(x,val,color=[NAVY if v>=0 else RED for v in val],width=.72)
ax.axhline(0,color=INK,lw=.75);ax.set_xticks(x,[str(y)[-2:] for y in s.Season]);ax.set_xlabel('Tournament season (20XX)')
ax.set_ylabel('Brier gain (×10⁻³)');ax.set_ylim(-1.25,1.25);ax.grid(axis='y',color=GRID,lw=.6);ax.set_axisbelow(True)
fig.tight_layout(pad=.5);save('figure7_seasons.png',fig)

# Figure 8: confidence bands.
fig,ax=plt.subplots(figsize=(3.30,1.95));lab=['Extreme','Strong','Moderate','Near 0.5'];gain=conf.GainVsV9.to_numpy()*1e4;yy=np.arange(4)[::-1]
ax.barh(yy,gain,color=[NAVY if v>=0 else RED for v in gain],height=.65)
ax.axvline(0,color=INK,lw=.8);ax.set_yticks(yy,lab);ax.set_xlabel('Brier gain (×10⁻⁴)');ax.grid(axis='x',color=GRID,lw=.65);ax.set_axisbelow(True)
fig.tight_layout(pad=.5);save('figure8_confidence.png',fig)


# Additional EDA figures for Section 2. All calculations are made from the
# original regular-season or historical NCAA game tables bundled in data/raw/.
RAW = PROJECT_ROOT / 'data/raw'
PERIODS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]


def seed_upset_table():
    """Calculate worse-seeded winner frequencies in completed NCAA tournaments."""
    bins = [0, 2, 4, 7, 11, 15]
    bands = ['1–2', '3–4', '5–7', '8–11', '12–15']
    records = []
    for div, name in [('M', 'Men'), ('W', 'Women')]:
        games = pd.read_csv(RAW / f'{div}NCAATourneyCompactResults.csv')
        games = games[games.Season.isin(PERIODS)].copy()
        seeds = pd.read_csv(RAW / f'{div}NCAATourneySeeds.csv')
        seeds = seeds[seeds.Season.isin(PERIODS)].copy()
        seeds['SeedNum'] = pd.to_numeric(seeds.Seed.str.extract(r'(\d{2})')[0])
        for prefix in ['W', 'L']:
            games = games.merge(
                seeds[['Season', 'TeamID', 'SeedNum']].rename(
                    columns={'TeamID': f'{prefix}TeamID', 'SeedNum': f'{prefix}SeedNum'}),
                on=['Season', f'{prefix}TeamID'], how='left', validate='many_to_one',
            )
        games = games.dropna(subset=['WSeedNum', 'LSeedNum']).copy()
        games['Gap'] = (games.WSeedNum - games.LSeedNum).abs()
        # Equal seeds have no defined worse-seeded team; do not count them.
        games = games[games.Gap > 0].copy()
        games['Upset'] = (games.WSeedNum > games.LSeedNum).astype(int)
        games['Band'] = pd.cut(games.Gap, bins=bins, labels=bands)
        grouped = games.groupby('Band', observed=True).Upset.agg(['sum', 'count']).reindex(bands)
        if grouped.isna().any().any():
            raise ValueError(f'Missing seed-gap group for {name}')
        for band, row in grouped.iterrows():
            k, n = int(row['sum']), int(row['count'])
            z = 1.96
            phat = k / n
            denominator = 1 + z*z/n
            center = (phat + z*z/(2*n)) / denominator
            half = z / denominator * np.sqrt(phat*(1-phat)/n + z*z/(4*n*n))
            records.append(dict(Division=name, GapGroup=band, Games=n,
                                Upsets=k, Rate=phat, Lower=center-half, Upper=center+half))
    return pd.DataFrame(records)


def draw_seed_upsets():
    """Compare historical men's and women's upset frequency across seed gaps."""
    stats = seed_upset_table()
    fig, ax = plt.subplots(figsize=(3.35, 2.18))
    bands = ['1–2', '3–4', '5–7', '8–11', '12–15']
    x = np.arange(len(bands))
    for div, offset, col, marker in [('Men', -0.055, NAVY, 'o'),
                                      ('Women', 0.055, RED, 's')]:
        z = stats[stats.Division.eq(div)].set_index('GapGroup').loc[bands]
        rates = z.Rate.to_numpy()
        ax.errorbar(x + offset, rates, yerr=[rates-z.Lower.to_numpy(), z.Upper.to_numpy()-rates],
                    color=col, marker=marker, markersize=3.6, lw=1.20, capsize=2.0,
                    label=f'{div} (n={z.Games.sum()})')
    ax.set_ylim(0, .64); ax.set_xlim(-.27, len(x)-.75)
    ax.set_xticks(x, bands)
    ax.set_yticks([0, .2, .4, .6], ['0%', '20%', '40%', '60%'])
    ax.set_xlabel('Difference in numerical tournament seeds')
    ax.set_ylabel('Worse-seeded team win rate')
    ax.grid(axis='y', lw=.65, color=GRID); ax.set_axisbelow(True)
    ax.legend(loc='upper right', frameon=False, fontsize=7)
    fig.tight_layout(pad=.55)
    save('eda_seed_upsets.png', fig)
    return stats


def margin_distribution_table():
    """Load winner-minus-loser point margins before and during NCAA tournaments."""
    collections = []
    rows = []
    for div, label in [('M', 'Men'), ('W', 'Women')]:
        for kind, stage in [('RegularSeason', 'Regular season'), ('NCAATourney', 'NCAA tournament')]:
            t = pd.read_csv(RAW / f'{div}{kind}CompactResults.csv')
            t = t[t.Season.isin(PERIODS)]
            margins = (t.WScore - t.LScore).to_numpy(float)
            if not np.all(np.isfinite(margins)) or np.any(margins<=0):
                raise ValueError('Winning margin must be positive and finite')
            collections.append(margins)
            rows.append(dict(Division=label, Type=stage, Games=len(margins), Median=float(np.median(margins)),
                             Q1=float(np.quantile(margins,.25)), Q3=float(np.quantile(margins,.75)),
                             P95=float(np.quantile(margins,.95))))
    return collections, pd.DataFrame(rows)


def draw_scoring_margins():
    """Display the winner-margin distributions in both divisions and game types."""
    samples, summary = margin_distribution_table()
    fig, ax = plt.subplots(figsize=(3.35, 2.02))
    positions = [0,1,2.4,3.4]
    b = ax.boxplot(samples, positions=positions, widths=.58, patch_artist=True,
                   whis=(5,95), showfliers=False,
                   medianprops={'color':INK,'linewidth':1.25},
                   whiskerprops={'color':SLATE,'linewidth':.9},
                   capprops={'color':SLATE,'linewidth':.9},
                   boxprops={'linewidth':.9,'edgecolor':'#637e90'})
    for patch,col in zip(b['boxes'],[SLATE,NAVY,SLATE,NAVY]):
        patch.set_facecolor(col);patch.set_alpha(.85)
    ax.set_xticks(positions, ['Men\nregular','Men\nNCAA','Women\nregular','Women\nNCAA'])
    ax.set_ylabel('Winning margin (points)')
    ax.set_ylim(0,50)
    ax.grid(axis='y',lw=.65,color=GRID);ax.set_axisbelow(True)
    fig.tight_layout(pad=.55)
    save('eda_scoring_margins.png', fig)
    return summary


def team_season_statistics():
    """Compute pre-tournament team-season statistics from regular-season box scores."""
    results = []
    count_cols = ['FGM','FGA','FGM3','FGA3','TO','Ast']
    for div in 'MW':
        games = pd.read_csv(RAW / f'{div}RegularSeasonDetailedResults.csv')
        games = games[games.Season.isin(PERIODS)]
        sides = []
        for own,opp,win in [('W','L',1),('L','W',0)]:
            perspective = pd.DataFrame({
                'Season': games.Season, 'TeamID':games[f'{own}TeamID'],
                'Win':win, 'Margin':games[f'{own}Score']-games[f'{opp}Score'],
                'ReboundEdge': games[f'{own}OR']+games[f'{own}DR']-games[f'{opp}OR']-games[f'{opp}DR'],
            })
            for stat in count_cols:perspective[stat]=games[f'{own}{stat}']
            sides.append(perspective)
        combined = pd.concat(sides,ignore_index=True)
        aggregation = {'Win':['size','mean'],'Margin':'mean','ReboundEdge':'mean',
                       **{stat:'sum' for stat in count_cols}}
        season = combined.groupby(['Season','TeamID'],as_index=False).agg(aggregation)
        season.columns = ['Season','TeamID','Games','Win rate','Score margin','Rebound edge']+count_cols
        season = season.loc[season.Games>=15].copy()
        season['Effective FG%'] = (season.FGM+.5*season.FGM3)/season.FGA
        season['Three-point%'] = season.FGM3/season.FGA3.replace(0,np.nan)
        season['Turnovers/game'] = season.TO/season.Games
        season['Assists/game'] = season.Ast/season.Games
        season['Division'] = div
        results.append(season)
    return pd.concat(results,ignore_index=True)


FEATURE_NAMES = ['Win rate', 'Score margin', 'Effective FG%', 'Three-point%',
                 'Rebound edge', 'Turnovers/game', 'Assists/game']


def correlation_table():
    """Calculate associations after standardizing feature scales in each division."""
    t = team_season_statistics().dropna(subset=FEATURE_NAMES).copy()
    for feature in FEATURE_NAMES:
        t[feature] = t.groupby('Division')[feature].transform(lambda values: (values-values.mean())/values.std())
    return t[FEATURE_NAMES].corr(), len(t)


def draw_feature_correlations():
    """Summarize redundant team-strength indicators before modeling."""
    corr,n = correlation_table()
    fig, ax = plt.subplots(figsize=(3.40, 2.87))
    img = ax.imshow(corr.to_numpy(), vmin=-1,vmax=1, cmap='RdBu_r', interpolation='nearest')
    labels = ['Win rate','Score margin','eFG%','3PT%','Rebound edge','TO/game','AST/game']
    ax.set_xticks(range(len(labels)),labels,rotation=43,ha='right',fontsize=6.1)
    ax.set_yticks(range(len(labels)),labels,fontsize=6.7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val=corr.iloc[i,j]
            ax.text(j,i,f'{val:.2f}',color='white' if abs(val)>.70 else INK,
                    ha='center',va='center',fontsize=5.8)
    ax.tick_params(length=0)
    ax.set_title(f'Team-season features (n={n:,})',fontsize=8.2,pad=5)
    colorbar=fig.colorbar(img,ax=ax,shrink=.65,aspect=20,pad=.035)
    colorbar.set_ticks([-1,0,1]);colorbar.ax.tick_params(labelsize=6)
    fig.subplots_adjust(left=.255,bottom=.25,right=.94,top=.94)
    save('eda_feature_correlations.png',fig)
    return corr,n


def build_eda_figures():
    """Regenerate all EDA plots and save their numerical summaries for verification."""
    seed=draw_seed_upsets()
    margins=draw_scoring_margins()
    correlations,n=draw_feature_correlations()
    # Keep machine-readable summaries next to the figures for transparent reporting.
    seed.to_csv(F/'eda_seed_upset_counts.csv',index=False)
    margins.to_csv(F/'eda_scoring_margin_summary.csv',index=False)
    correlations.to_csv(F/'eda_feature_correlations.csv')
    print(f'EDA: {len(seed)} upset-rate groups, {len(margins)} margin groups, {n} team-seasons')


if __name__ == '__main__':
    build_eda_figures()
    print(f'Generated 11 figures in {F}')
