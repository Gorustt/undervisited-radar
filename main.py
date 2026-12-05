"""Undervisited Radar: Theil-Sen trend, log-odds score, drift limits.
V5 deep-quiet reorder: drift < -0.04 adds 2.5 to sort key if nonzero >= 10.
Ranks eligible games (<25000 visits) by odds + slope/engagement percentiles.
"""
import json, math, os, statistics, sys
def cl(x,a,b):
 return a if x<a else b if x>b else x
def ts(v):
 if len(v)<2: return 0.0
 return statistics.median([(v[j]-v[i])/(j-i) for i in range(len(v)) for j in range(i+1,len(v))])
def ti(v):
 if not v: return 0.0,0.0
 s=ts(v)
 return s,statistics.median([v[i]-s*i for i in range(len(v))])
def pc(x,vs):
 n=len(vs)
 if n<=1: return 0.5
 return (sum(1 for y in vs if y<x)+0.5*sum(1 for y in vs if y==x))/(n-1)
def rank_snapshot(s):
 if not isinstance(s,dict): return []
 dr=[]
 for g in s.get("games") or []:
  if not isinstance(g,dict): continue
  dv=[]
  for x in g.get("daily_visits") or []:
   try: dv.append(max(0,int(x)))
   except Exception: dv.append(0)
  if len(dv)>=14:
   a1=sum(dv[:7]); a2=sum(dv[-7:])
   if a1>0 and a2>0: dr.append(math.log(a2/a1))
 dft=statistics.median(dr) if dr else 0.0
 cs=[]
 for g in s.get("games") or []:
  if not isinstance(g,dict): continue
  i=g.get("id")
  if not isinstance(i,str) or not i: continue
  dv=[]
  for x in g.get("daily_visits") or []:
   try: dv.append(max(0,int(x)))
   except Exception: dv.append(0)
  v=g.get("visits")
  try: v=float(v) if v is not None else None
  except Exception: v=None
  if v is None or v<=0: v=sum(dv)
  if v>=25000: continue
  a=g.get("days_since_release")
  try: a=int(a) if a is not None else 0
  except Exception: a=0
  if a<=0: a=len(dv) or 14
  k=min(len(dv),a)
  w=dv[-k:] if k>0 else []
  try: f=float(g.get("favorites") or 0)
  except Exception: f=0.0
  fs=cl(f/v,0,1) if v>0 else 0.0
  try: se=max(0.0,float(g.get("avg_session_min") or 0))
  except Exception: se=0.0
  nz=sum(1 for x in w if x>0)
  lg=[math.log(x+1) for x in w]
  sl,ic=ti(lg)
  lv=max(0.0,math.exp(max(ic+sl*(len(w)-1),0))-1) if w else 0.0
  h=len(lg)//2
  ac=ts(lg[h:])-ts(lg[:h]) if len(lg[:h])>=2 and len(lg[h:])>=2 else 0.0
  rc=ts(lg[-3:])
  jp=0.0
  for p,c in zip(w,w[1:]):
   if p>=20 and c>0: jp=max(jp,c/p)
  df=[lg[t+1]-lg[t] for t in range(len(lg)-1)]
  up=0.5 if not df else sum(1 for d in df if d>0.02)/len(df)
  vo=0.0 if len(df)<=1 else statistics.pstdev(df)
  pk=max(w) if w else 0
  pi=max([t for t,x in enumerate(w) if x==pk]) if w else -1
  dc=w[-1]/pk if pk>0 and pi!=len(w)-1 else 1.0
  q=sl
  if rc<-0.2: q+=0.5*(rc+0.2)
  ev=nz/(nz+6.0)
  rs=q*ev*ev
  q*=ev
  cap=min(0.15,0.04+0.012*nz)
  rt=cl(q*0.8,-0.03,cap)
  lvl=lv
  ft=0.0
  for _ in range(30):
   lvl*=(1+rt)
   ft+=lvl
  od=(ft+v-100000)/30000
  od+=cl(0.5*(fs-0.05)*10,-1,1)
  od+=cl(0.3*(se-13)/5,-1,1)
  od+=cl(0.5*(up-0.4),-0.5,0.5)
  od-=min(1,0.5*vo)
  if a>60: od-=1.0
  od+=cl(ac*5,-1,1)
  if dc<1: od+=math.log(max(dc,0.05))
  if jp>=4.0: od-=3.0
  od=cl(od,-30,30)
  pb=1/(1+math.exp(-od))
  cs.append([i,od,pb,rs,fs,se,nz])
 if dft<-0.08: lim,thr=3,0.95
 elif dft<0: lim,thr=4,0.4
 elif dft<0.12: lim,thr=6,0.4
 else: lim,thr=10,0.4
 rsv=[c[3] for c in cs]; fsv=[c[4] for c in cs]; sev=[c[5] for c in cs]
 for c in cs:
  sp=pc(c[3],rsv); ep=(pc(c[4],fsv)+pc(c[5],sev))/2
  c.append(c[1]+1.5*(sp-0.5)*2+1.5*(ep-0.5)*2)
  if dft<-0.04 and c[6]>=10: c[7]+=2.5
 cs.sort(key=lambda c:(-c[7],c[0]))
 return [c[0] for c in cs if c[2]>=thr][:lim]
def wr(p,r):
 try:
  d=os.path.dirname(p)
  if d: os.makedirs(d,exist_ok=True)
  with open(p,"w",encoding="utf-8") as f: f.write(json.dumps({"ranked":r},separators=(",",":")))
  os.chmod(p,0o644)
 except Exception: pass
def main():
 op=None
 try:
  if len(sys.argv)>1:
   ip=sys.argv[1]
   op=sys.argv[2] if len(sys.argv)>2 else os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR","/output"),os.path.splitext(os.path.basename(ip))[0]+".out")
   with open(ip,encoding="utf-8") as f: s=json.load(f)
   wr(op,rank_snapshot(s))
  else:
   idr=os.environ.get("MAKEFUN_INPUT_DIR","/input"); odr=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
   fs=sorted([x for x in os.listdir(idr) if x.endswith(".in")])
   op=os.path.join(odr,os.path.splitext(fs[0])[0]+".out")
   with open(os.path.join(idr,fs[0]),encoding="utf-8") as f: s=json.load(f)
   wr(op,rank_snapshot(s))
 except Exception:
  try:
   if op is None: op=os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR","/output"),"ranked.out")
   wr(op,[])
  except Exception: pass
 return 0
if __name__=="__main__": sys.exit(main())
