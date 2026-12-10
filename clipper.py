"""Gameplay Highlight Detector MVP. Works offline; only optional LM Studio requests use LAN.

Usage: python clipper.py path/to/gameplay.mp4 --out output --clips 5
Options: --transcribe --llm  (optional packages: faster-whisper, requests)
"""
from __future__ import annotations
import argparse, csv, json, math, os, shutil, subprocess, tempfile, wave
from pathlib import Path
import numpy as np
import cv2


def cmd(args, *, check=True):
    return subprocess.run([str(x) for x in args], check=check, capture_output=True, text=True)


def probe(path):
    r=cmd(['ffprobe','-v','error','-show_entries','format=duration','-of','json',path])
    return float(json.loads(r.stdout)['format']['duration'])


def audio_series(video, duration, interval):
    """Decode 8kHz mono PCM to temporary WAV; get windowed RMS; handles videos without audio."""
    n=max(1,int(math.ceil(duration/interval)))
    rms=np.zeros(n, dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        wav=Path(td)/'a.wav'
        p=cmd(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',video,'-vn','-ac','1','-ar','8000','-c:a','pcm_s16le',wav],check=False)
        if p.returncode!=0 or not wav.exists():
            print('Audio unavailable: visual-only analysis')
            return rms
        with wave.open(str(wav),'rb') as f:
            rate=f.getframerate()
            size=max(1,round(interval*rate))
            for i in range(n):
                samples=f.readframes(size)
                if not samples: break
                v=np.frombuffer(samples,dtype=np.int16).astype(np.float32)/32768
                rms[i]=float(np.sqrt(np.mean(v*v))) if len(v) else 0
    return rms


def visual_series(video, duration, interval, width=320):
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise RuntimeError(f'Unable to open video: {video}')
    n=max(1,int(math.ceil(duration/interval)))
    motion=np.zeros(n,dtype=np.float32)
    frames=np.zeros(n,dtype=np.float32)
    prev=None
    try:
        for i in range(n):
            cap.set(cv2.CAP_PROP_POS_MSEC,i*interval*1000)
            ok,fr=cap.read()
            if not ok: continue
            h,w=fr.shape[:2]
            resized=cv2.resize(fr,(width,max(2,int(h*width/w))))
            gray=cv2.cvtColor(resized,cv2.COLOR_BGR2GRAY)
            gray=cv2.GaussianBlur(gray,(5,5),0)
            if prev is not None:
                frames[i]=float(np.mean(cv2.absdiff(prev,gray))/255)
                flow=cv2.calcOpticalFlowFarneback(prev,gray,None,0.5,2,15,2,5,1.2,0)
                mag=cv2.magnitude(flow[:,:,0],flow[:,:,1])
                motion[i]=float(np.mean(np.minimum(mag,12))/12)
            prev=gray
            if (i+1)%300==0: print(f'Analyzed {i+1}/{n} frame samples')
    finally: cap.release()
    return motion,frames


def scene_timestamps(video):
    try:
        from scenedetect import detect, ContentDetector
        scenes=detect(str(video),ContentDetector(threshold=30.0, min_scene_len='1s'),show_progress=False)
        return [float(s.get_seconds()) for s,e in scenes[1:]]
    except Exception as exc:
        print('Scene detection skipped:',exc)
        return []


def robust_scale(x):
    x=np.asarray(x,dtype=np.float32)
    lo,hi=np.percentile(x,[10,95])
    if hi-lo<1e-7: return np.zeros_like(x)
    return np.clip((x-lo)/(hi-lo),0,1)


def moving_avg(x,n):
    if n<=1:return x
    return np.convolve(np.pad(x,(n//2,n-1-n//2),mode='edge'),np.ones(n)/n,mode='valid')


def compute_scores(motion,change,audio,scene_ts,interval):
    m=robust_scale(motion); d=robust_scale(change); a=robust_scale(audio)
    # Compare with preceding 12s of activity (the transition quiet -> busy).
    baseline_window=max(2,round(12/interval))
    baseline=np.array([np.mean(m[max(0,i-baseline_window):i]) if i else m[0] for i in range(len(m))])
    rising=np.clip(m-baseline,0,1)
    ab=np.array([np.mean(a[max(0,i-baseline_window):i]) if i else a[0] for i in range(len(a))])
    audio_rise=np.clip(a-ab,0,1)
    scenes=np.zeros(len(m),dtype=np.float32)
    for t in scene_ts:
        i=int(t/interval)
        if 0<=i<len(scenes): scenes[i]=1
    # Weight scene cuts lightly: busy menus can cause false positives.
    score=.27*m+.25*a+.20*rising+.12*d+.10*audio_rise+.06*scenes
    return moving_avg(score,max(1,round(2/interval))), {'motion':m,'frame_change':d,'audio':a,'rise':rising,'scene_cut':scenes}


def candidates(scores,duration,interval,min_d,max_d,pre,post,threshold):
    # Peak detection with local maxima, minimum separation; each peak produces a contextual candidate.
    n=len(scores); peaks=[]
    radius=max(1,round(12/interval))
    for i in range(1,n-1):
        if scores[i]>=threshold and scores[i]>=scores[i-1] and scores[i]>scores[i+1]:
            if scores[i]>=np.max(scores[max(0,i-radius):min(n,i+radius+1)])-1e-7:
                peaks.append(i)
    if not peaks and n:
        peaks=[int(np.argmax(scores))]
    picks=[]
    for i in sorted(peaks,key=lambda k:float(scores[k]),reverse=True):
        t=i*interval
        start=max(0,t-pre); end=min(duration,t+post)
        if end-start<min_d:
            extra=min_d-(end-start)
            start=max(0,start-extra/2); end=min(duration,max(end,start+min_d))
            start=max(0,end-min_d)
        if end-start>max_d: end=start+max_d
        if end-start<min(3,min_d):continue
        # Non-overlap and dedupe nearby peaks.
        if any(max(start,x['start'])<min(end,x['end'])+3 for x in picks):continue
        picks.append({'start':round(start,2),'end':round(end,2),'peak':round(t,2),'score':round(float(scores[i]),4)})
    return sorted(picks,key=lambda d:d['score'],reverse=True)


def transcribe(video):
    from faster_whisper import WhisperModel
    print('Transcribing on CPU (base / int8) ...')
    model=WhisperModel('base',device='cpu',compute_type='int8')
    segs,_=model.transcribe(str(video),beam_size=3,vad_filter=True)
    return [{'start':round(s.start,2),'end':round(s.end,2),'text':s.text.strip()} for s in segs]


def speech_candidates(segs, duration, min_d, max_d):
    """Propose speech-first windows even where video and audio activity are quiet.

    This is deliberately basic. Rank semantic quality with --llm for better selections.
    """
    if not segs: return []
    out=[]
    for j in range(0,len(segs),3):
        segment=segs[j]
        start=max(0,float(segment['start'])-4)
        end=min(duration,start+min(max_d,max(min_d,35)))
        if end-start<min(3,min_d): continue
        overlapping=[s for s in segs if s['start']<=end and s['end']>=start]
        dialogue=' '.join(s['text'] for s in overlapping).strip()
        if len(dialogue.split())<12:continue
        # Rough speech activity signal, NOT a semantic quality estimate.
        density=min(1,len(dialogue.split())/max(1,(end-start)*2.5))
        heuristic=.22+.18*density
        out.append({'start':round(start,2),'end':round(end,2),'peak':round(float(segment['start']),2),
                    'score':round(heuristic,4),'source':'speech','dialogue':dialogue[:1400]})
    return out


def deduplicate(items,limit,overlap_tolerance=3):
    result=[]
    for item in sorted(items,key=lambda z:z.get('combined_score',z['score']),reverse=True):
        a,b=item['start'],item['end']
        if any(max(a,x['start'])<min(b,x['end'])+overlap_tolerance for x in result):continue
        result.append(item)
        if len(result)>=limit:break
    return result


def attach_dialogue(items,segs):
    for item in items:
        item['dialogue']=' '.join(s['text'] for s in segs if s['end']>=item['start'] and s['start']<=item['end'])[:1400]


def llm_rank(items, url, model):
    import requests
    endpoint=url.rstrip('/')+'/chat/completions'
    models_url=url.rstrip('/')+'/models'
    if not model:
        models=requests.get(models_url,timeout=10).json().get('data',[])
        if not models: raise RuntimeError('LM Studio has no loaded models')
        model=models[0]['id']
    for item in items:
        if not item.get('dialogue'):continue
        prompt=('Assess this GTA gameplay clip for YouTube Shorts. Rate if dialogue contains an engaging, self-contained funny, shocking, surprising, or narratively meaningful moment. Return ONLY a JSON object {"speech_score":0.0,"reason":"..."}, speech_score in [0,1]. Do not infer unseen visuals.\nTranscript: '+item['dialogue'])
        try:
            res=requests.post(endpoint,json={'model':model,'messages':[{'role':'user','content':prompt}],'temperature':0.1,'max_tokens':150},timeout=120)
            res.raise_for_status()
            raw=res.json()['choices'][0]['message']['content']
            import re
            obj=json.loads(re.search(r'\{.*\}',raw,re.S).group())
            item['speech_score']=max(0,min(1,float(obj['speech_score'])))
            item['speech_reason']=str(obj.get('reason',''))[:300]
            item['combined_score']=round(.7*item['score']+.3*item['speech_score'],4)
        except Exception as exc:
            item['speech_error']=str(exc)[:180]
    return sorted(items,key=lambda v:v.get('combined_score',v['score']),reverse=True)


def extract(video,items,out,layout='blur'):
    clips=out/'clips'; clips.mkdir(parents=True,exist_ok=True)
    for i,item in enumerate(items,1):
        target=clips/f'clip_{i:02d}.mp4'
        if layout=='blur':
            # Full 16:9 gameplay remains visible above a blurred portrait background.
            filt=('[0:v]split=2[bg][fg];'
                  '[bg]scale=540:960:force_original_aspect_ratio=increase,crop=540:960,boxblur=18:8[back];'
                  '[fg]scale=540:960:force_original_aspect_ratio=decrease[front];'
                  '[back][front]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]')
        else:
            filt='[0:v]scale=540:960:force_original_aspect_ratio=increase,crop=540:960,format=yuv420p[v]'
        args=['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(item['start']),'-i',video,
              '-t',str(round(item['end']-item['start'],2)),'-filter_complex',filt,'-map','[v]',
              '-map','0:a:0?','-c:v','libx264','-preset','veryfast','-crf','23','-pix_fmt','yuv420p',
              '-c:a','aac','-b:a','128k','-movflags','+faststart',target]
        p=cmd(args,check=False)
        if p.returncode: print(f'Clip {i} failed: {p.stderr[-400:]}')
        else: print('Created:',target)


def chart(scores,items,interval,out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(13,3.5))
        t=np.arange(len(scores))*interval
        ax.plot(t/60,scores,label='Combined activity score')
        for item in items: ax.axvspan(item['start']/60,item['end']/60,alpha=.18)
        ax.set(xlabel='Minutes',ylabel='Score',title='Gameplay activity and chosen clips')
        ax.legend();fig.tight_layout();fig.savefig(out/'activity.png',dpi=150);plt.close(fig)
    except ImportError: pass


def main():
    ap=argparse.ArgumentParser(description='Local gameplay highlight detector')
    ap.add_argument('video',type=Path)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--clips',type=int,default=5)
    ap.add_argument('--interval',type=float,default=.5)
    ap.add_argument('--threshold',type=float,default=.35)
    ap.add_argument('--min-duration',type=float,default=15)
    ap.add_argument('--max-duration',type=float,default=55)
    ap.add_argument('--pre',type=float,default=16)
    ap.add_argument('--post',type=float,default=19)
    ap.add_argument('--layout',choices=['blur','crop'],default='blur')
    ap.add_argument('--transcribe',action='store_true')
    ap.add_argument('--llm',action='store_true',help='Rank candidates with loaded LM Studio model, requires --transcribe')
    ap.add_argument('--lm-url',default='http://localhost:1234/v1')
    ap.add_argument('--lm-model',default='')
    ap.add_argument('--no-scenes',action='store_true')
    ap.add_argument('--analyze-only',action='store_true')
    args=ap.parse_args()
    if not args.video.is_file():ap.error('Input video not found')
    if args.interval<=0 or args.clips<1 or args.min_duration>args.max_duration:ap.error('Invalid sampling/clip settings')
    if args.llm and not args.transcribe:ap.error('--llm requires --transcribe')
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):ap.error('Install FFmpeg and add it to PATH')
    args.out.mkdir(parents=True,exist_ok=True)
    video=str(args.video.resolve()); duration=probe(video)
    print(f'Video duration: {duration:.1f}s')
    print('Analyzing video motion ...')
    motion,changes=visual_series(video,duration,args.interval)
    print('Analyzing audio energy ...')
    audio=audio_series(video,duration,args.interval)
    print('Detecting scene cuts ...')
    scene_ts=[] if args.no_scenes else scene_timestamps(video)
    scores,parts=compute_scores(motion,changes,audio,scene_ts,args.interval)
    items=candidates(scores,duration,args.interval,args.min_duration,args.max_duration,args.pre,args.post,args.threshold)
    for item in items:item['source']='activity'
    # Broaden candidate pool when dialogue ranking requested.
    pool=items[:max(args.clips*4,10)]
    if args.transcribe:
        segs=transcribe(video)
        (args.out/'transcript.json').write_text(json.dumps(segs,indent=2,ensure_ascii=False),encoding='utf-8')
        attach_dialogue(pool,segs)
        # Speech-first windows catch dialogue that has no visual-action spike.
        pool.extend(speech_candidates(segs,duration,args.min_duration,args.max_duration))
    if args.llm:
        pool=llm_rank(pool,args.lm_url,args.lm_model)
    selected=deduplicate(pool,args.clips)
    (args.out/'highlights.json').write_text(json.dumps(selected,indent=2,ensure_ascii=False),encoding='utf-8')
    with (args.out/'activity.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['time_seconds','score',*parts.keys()])
        for i,s in enumerate(scores):w.writerow([round(i*args.interval,2),round(float(s),4),*[round(float(x[i]),4) for x in parts.values()]])
    chart(scores,selected,args.interval,args.out)
    if not args.analyze_only:extract(video,selected,args.out,args.layout)
    print(f'Done: {len(selected)} candidate(s). Review {args.out.resolve()}')

if __name__=='__main__':main()
