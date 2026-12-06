import streamlit as st
import pandas as pd, numpy as np, time
from pathlib import Path
from inference import load_resources,predict
ROOT=Path(__file__).resolve().parent
@st.cache_resource
def resources():return load_resources(ROOT)
st.title('UrduGate — podcast emotion timeline')
st.caption('Research predictions; check model provenance in metadata. Not independently verified emotions.')
f=st.file_uploader('Upload a podcast CSV',type='csv')
if f is not None:
 try:d=pd.read_csv(f,keep_default_na=False)
 except Exception as e:st.error(f'Could not read CSV: {e}');st.stop()
 missing={'start_s','transcript'}-set(d)
 if missing:st.error('Missing required columns: '+', '.join(sorted(missing)));st.stop()
 t=pd.to_numeric(d.start_s,errors='coerce')
 if d.empty or not np.isfinite(t).all() or (t<0).any() or d.transcript.astype(str).str.strip().eq('').any():st.error('Empty or invalid transcripts/timestamps');st.stop()
 if 'episode' in d and d.episode.nunique()>1:st.error('Upload one episode at a time');st.stop()
 if st.button('Predict'):
  r=resources();progress=st.progress(0.);started=time.perf_counter();p=predict(d.transcript.astype(str).tolist(),r,progress.progress);elapsed=time.perf_counter()-started
  d['emotion']=[r[0]['labels'][i] for i in p.argmax(1)];d['confidence']=p.max(1);st.caption(f'Warmed CPU prediction time: {elapsed:.1f} seconds');st.dataframe(d);st.download_button('Download CSV',d.to_csv(index=False).encode('utf-8-sig'),'predictions.csv','text/csv');st.line_chart(pd.crosstab((t//300)*5,d.emotion,normalize='index'));st.scatter_chart(pd.DataFrame({'minute':t/60,'emotion':d.emotion}),x='minute',y='emotion')
