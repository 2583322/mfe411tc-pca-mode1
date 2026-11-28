"""Rebuild the Mode 1 PCA monitoring results from the original workbooks.

The program fits preprocessing and PCA on the chronological training split of
the normal-operation workbook, calibrates T-squared and Q/SPE limits, scores
normal validation and all 210 fault runs, then exports aggregate tables and
an input checksum manifest. Raw workbooks are read from ``data/raw`` and are
never copied into the output directory.
"""
from pathlib import Path
import argparse, hashlib, json, re, sys, time, zipfile
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw'
PAT=re.compile(r'^mode1_(\d+)_(\d+)\.xlsx$',re.I)
ONSET=8.0

def main():
 """Run the complete analysis pipeline and write its audit trail.

 The output directory is supplied by the caller so independent runs can be
 compared without overwriting one another. Each major phase logs progress,
 which makes a long fault-scoring run easier to monitor and diagnose.
 """
 ap=argparse.ArgumentParser(); ap.add_argument('--output-dir',type=Path,required=True); a=ap.parse_args()
 out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); logp=out/'progress.log'
 def log(s):
  """Print a timestamped progress message and append it to the run log."""
  line=f'{time.strftime("%H:%M:%S")} | {s}'; print(line,flush=True); logp.open('a',encoding='utf8').write(line+'\n')
 log(f'Environment: Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}')
 # Fail early when the active Python/NumPy installation cannot perform PCA's
 # core linear algebra operation; some broken BLAS setups otherwise crash late.
 log('Linear algebra preflight started (small SVD)')
 np.linalg.svd(np.eye(4))
 log('Linear algebra preflight passed')
 # Audit the complete expected fault matrix before doing expensive analysis.
 normal_path=RAW/'mode1_normal_50.xlsx'
 files=sorted((p for p in RAW.glob('mode1_*_*.xlsx') if PAT.fullmatch(p.name)),key=lambda p:tuple(map(int,PAT.fullmatch(p.name).groups())))
 expected={(f,r) for f in range(1,22) for r in range(1,11)}; got={tuple(map(int,PAT.fullmatch(p.name).groups())) for p in files}
 assert got==expected,(len(got), sorted(expected-got)[:5])
 for i,p in enumerate(files,1):
  assert zipfile.is_zipfile(p) and p.stat().st_size>1000,p.name
  if i%20==0 or i==len(files): log(f'Input package audit {i}/210')
 # Fit every learned transformation on the first 80% of normal data only.
 # The final 20% is reserved for a normal-operation validation check.
 log('Load normal data and fit model')
 df=pd.read_excel(normal_path,sheet_name=0)
 excluded=[c for c in df if str(c).strip().lower() in {'time','timestamp','sample','sample_id','index','label','fault','class'}]
 features=[c for c in df.select_dtypes(include='number').columns if c not in excluded]
 X=df[features]; assert not X.isna().any().any() and np.isfinite(X.to_numpy()).all()
 split=int(len(X)*.8); train,val=X.iloc[:split],X.iloc[split:]
 scale_mean=train.mean(axis=0); scale_std=train.std(axis=0,ddof=0).replace(0,1)
 tr=(train-scale_mean)/scale_std; va=(val-scale_mean)/scale_std
 pca_center=tr.mean(axis=0).to_numpy(); centered=tr.to_numpy()-pca_center
 _,singular,vt=np.linalg.svd(centered,full_matrices=False)
 # SVD singular values yield sample variances; retain the smallest component
 # count whose cumulative explained variance reaches the 95% target.
 variance=singular**2/(len(tr)-1); ratios=variance/variance.sum()
 k=int(np.searchsorted(np.cumsum(ratios),.95)+1); components=vt[:k]; latent=variance[:k]
 def score(z):
  """Return Hotelling T², Q/SPE, and residuals for scaled observations.

  PCA scores measure distance within the retained component space (T²);
  squared reconstruction residuals measure distance outside that space (Q).
  """
  scores=(z.to_numpy()-pca_center)@components.T; reconstructed=scores@components+pca_center; residual=z.to_numpy()-reconstructed
  return np.sum(scores**2/latent,axis=1),np.sum(residual**2,axis=1),residual
 # Calibrate both limits from training statistics, then assess the held-out
 # normal split to summarize the false-alarm behavior under normal operation.
 t2tr,qtr,_=score(tr); t2v,qv,_=score(va); tlim=float(np.quantile(t2tr,.99)); qlim=float(np.quantile(qtr,.99))
 limits={'method':'empirical training 99th percentile','alpha':.99,'T2_limit':tlim,'Q_SPE_limit':qlim,'n_components':k,'training_rows':len(train),'validation_rows':len(val),'pca_fit_on':'scaled training split only'}
 nval=pd.DataFrame({'T2':t2v,'Q_SPE':qv},index=val.index); nval['T2_alarm']=nval.T2>tlim; nval['Q_alarm']=nval.Q_SPE>qlim
 def segments(flag):
  """Group adjacent validation alarm positions into continuous segments."""
  pos=np.flatnonzero(nval[flag].to_numpy()); groups=np.split(pos,np.where(np.diff(pos)>1)[0]+1) if len(pos) else []
  return groups
 nsum=pd.DataFrame([{'metric':m,'control_limit':lim,'validation_samples':len(val),'alarm_samples':int(nval[flag].sum()),'normal_validation_alarm_rate':float(nval[flag].mean()),'alarm_segments':len(segments(flag)),'longest_alarm_segment':max((len(g) for g in segments(flag)),default=0)} for m,flag,lim in [('T2','T2_alarm',tlim),('Q/SPE','Q_alarm',qlim)]])
 # Normalize variable names and preserve their identity across workbook files.
 runs=[]; delays=[]; contrib=[]
 # Workbook headers vary in spacing and separators; map XMV columns by their
 # numeric identifier so each fault file uses the same feature ordering.
 varid=lambda x:(int(m.group(1)) if (m:=re.fullmatch(r'\s*xmv\s*[-_ ]?(\d+)\s*',str(x),re.I)) else None)
 # Time headers also vary slightly between workbook exports.
 norm=lambda x:re.sub(r'\s+','',str(x)).casefold()
 # Apply the fixed normal model to each fault workbook; do not refit per fault.
 for i,path in enumerate(files,1):
  ftype,rid=map(int,PAT.fullmatch(path.name).groups()); f=pd.read_excel(path,sheet_name=0)
  byid={varid(c):c for c in f.columns if varid(c) is not None}; ids=[varid(c) for c in features]
  assert set(ids)==set(byid) and len(ids)==len(byid),path.name
  tc=next((c for c in f.columns if norm(c) in {'time(h)','timeh','time'}),None); assert tc is not None,path.name
  sample=f[[byid[x] for x in ids]].copy(); sample.columns=features
  assert not sample.isna().any().any() and np.isfinite(sample.to_numpy()).all(),path.name
  scaled=pd.DataFrame((sample-scale_mean)/scale_std,columns=features); t2,q,res=score(scaled); a2=t2>tlim; aq=q>qlim; ae=a2|aq
  runs.append({'fault_type':ftype,'run_id':rid,'file':path.name,'samples':len(f),'T2_alarm_samples':int(a2.sum()),'T2_alarm_rate':float(a2.mean()),'Q_alarm_samples':int(aq.sum()),'Q_alarm_rate':float(aq.mean()),'either_alarm_samples':int(ae.sum()),'either_alarm_rate':float(ae.mean()),'T2_limit':tlim,'Q_SPE_limit':qlim})
  hours=pd.to_numeric(f[tc],errors='coerce').to_numpy(); assert np.isfinite(hours).all()
  post=hours>=ONSET; pre=hours<ONSET; postix=np.flatnonzero(post)
  # Report the first post-onset alarm and the first three consecutive post-
  # onset samples where either monitoring statistic alarms.
  first=int(postix[np.flatnonzero(ae[post])[0]]) if ae[post].any() else None
  sustained=next((int(j) for j in postix if j+2<len(ae) and post[j:j+3].all() and ae[j:j+3].all()),None)
  fh=float(hours[first]) if first is not None else np.nan; sh=float(hours[sustained]) if sustained is not None else np.nan
  delays.append({'fault_type':ftype,'run':rid,'file':path.name,'samples':len(f),'pre_onset_alarm_rate':float(ae[pre].mean()) if pre.any() else np.nan,'post_onset_T2_alarm_rate':float(a2[post].mean()) if post.any() else np.nan,'post_onset_Q_alarm_rate':float(aq[post].mean()) if post.any() else np.nan,'post_onset_either_alarm_rate':float(ae[post].mean()) if post.any() else np.nan,'first_alarm_hours':fh,'first_alarm_delay_minutes':max(0,(fh-ONSET)*60) if np.isfinite(fh) else np.nan,'first_3_consecutive_alarm_hours':sh,'sustained_alarm_delay_minutes':max(0,(sh-ONSET)*60) if np.isfinite(sh) else np.nan})
  if post.any(): contrib.extend({'fault_type':ftype,'feature':feature,'mean_squared_residual':float(v)} for feature,v in zip(features,np.mean(res[post]**2,axis=0)))
  if i%20==0 or i==210: log(f'Fault scoring {i}/210 ({path.name})')
 # Convert run-level measurements into the aggregate tables used by Step 20.
 run=pd.DataFrame(runs).sort_values(['fault_type','run_id']).reset_index(drop=True)
 typ=run.groupby('fault_type').agg(runs=('file','count'),total_samples=('samples','sum'),mean_run_T2_alarm_rate=('T2_alarm_rate','mean'),median_run_T2_alarm_rate=('T2_alarm_rate','median'),mean_run_Q_alarm_rate=('Q_alarm_rate','mean'),median_run_Q_alarm_rate=('Q_alarm_rate','median'),mean_run_either_alarm_rate=('either_alarm_rate','mean'),median_run_either_alarm_rate=('either_alarm_rate','median'),T2_alarm_samples=('T2_alarm_samples','sum'),Q_alarm_samples=('Q_alarm_samples','sum'),either_alarm_samples=('either_alarm_samples','sum')).reset_index()
 # Report both per-run averages and pooled sample-level alarm fractions.
 for metric in ['T2','Q','either']: typ[f'pooled_{metric}_alarm_rate']=typ[f'{metric}_alarm_samples']/typ.total_samples
 dr=pd.DataFrame(delays).sort_values(['fault_type','run']).reset_index(drop=True)
 dt=dr.groupby('fault_type').agg(runs=('run','count'),median_first_alarm_delay_min=('first_alarm_delay_minutes','median'),median_sustained_delay_min=('sustained_alarm_delay_minutes','median'),no_alarm_runs=('first_alarm_delay_minutes',lambda s:int(s.isna().sum())),mean_pre_onset_alarm_rate=('pre_onset_alarm_rate','mean'),mean_post_onset_alarm_rate=('post_onset_either_alarm_rate','mean')).reset_index()
 cr=pd.DataFrame(contrib); top=cr.sort_values(['fault_type','mean_squared_residual'],ascending=[True,False]).groupby('fault_type',as_index=False).head(5)
 # Write aggregate outputs plus a row-level normal-validation trace for audit.
 outputs={'mode1_fault_run_detection_summary.csv':run,'mode1_fault_type_detection_summary.csv':typ,'mode1_fault_detection_delay_by_run.csv':dr,'mode1_fault_detection_delay_by_type.csv':dt,'mode1_fault_qspe_variable_contributions.csv':cr,'mode1_fault_qspe_top5_variables_by_type.csv':top,'mode1_normal_50_normal_validation_summary.csv':nsum}
 for name,frame in outputs.items(): frame.to_csv(out/name,index=False)
 nval.to_csv(out/'mode1_normal_50_validation_monitoring.csv',index_label='sample_index'); (out/'mode1_normal_50_monitoring_limits.json').write_text(json.dumps(limits,indent=2),encoding='utf8')
 def digest(path):
  """Return the SHA-256 checksum of a source workbook, read in chunks."""
  h=hashlib.sha256()
  with path.open('rb') as stream:
   for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
  return h.hexdigest()
 manifest={'normal_file_sha256':digest(normal_path),'faults':[{ 'name':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in files],'fault_count':len(files),'fault_types':21,'runs_per_type':10,'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__,'pca_solver':'numpy.linalg.svd(full_matrices=False)','pca_components':k,'T2_limit':tlim,'Q_SPE_limit':qlim,'onset_assumption_hours':ONSET}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8'); 
 log(f'COMPLETE: 210 runs, 21 types, k={k}; limits=({tlim:.9f},{qlim:.9f})')
if __name__=='__main__':main()



