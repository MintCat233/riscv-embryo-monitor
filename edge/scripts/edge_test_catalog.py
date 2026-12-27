"""Create a fixed UI-only official test subset; never use it for quantization tuning."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import hashlib, io, json, math, re, struct, sys, time, urllib.request, zipfile, zlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from embryo.external_data import read_test_archive
from embryo.sampling import build_windows
from embryo.data import sha256_file

URL='https://kondata.uni-konstanz.de/radar-backend/archives/rTBeopbuzdScDwRa/versions/1/content'
ZIP_BASE=11776
WELLS=('Normal/210519_Normal/A001','Nodal/210519_Nodal_7andHalfuM/C001','Nodal/210423_Nodal_40_20_10_5uM/A001')

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',help='Local medaka_test_data.zip for offline catalog generation');p.add_argument('--metadata',help='Legacy metadata directory with remote range fetch');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 if bool(a.archive)==bool(a.metadata):raise SystemExit('Provide exactly one of --archive or --metadata')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if a.archive:
  archive_path=Path(a.archive)
  rows,audit=read_test_archive(archive_path)
 else:
  meta=Path(a.metadata)
  rows,audit=read_test_archive(meta/'annotations_only_not_images.zip')
 config=json.loads(Path(a.manifest).read_text())['config']
 groups=defaultdict(list)
 for r in rows:
  if '/'.join(r['track_id'].split('/')[:-1]) in WELLS and 251<=r['frame_index']<=291: groups[r['track_id']].append(r)
 chosen=[]
 for well in WELLS:
  tracks=sorted(t for t,v in groups.items() if t.rsplit('/',1)[0]==well and len(v)==41 and all(x['label'] in (0,1) for x in v))
  if len(tracks)<2:raise ValueError(f'Not enough complete tracks: {well}')
  chosen+=tracks[:2]
 selected=[r for t in chosen for r in groups[t]]
 windows,_=build_windows(selected,config,external_split='test')
 frames={}
 for r in selected:
  key=r['track_id']+'/'+str(r['frame_index'])
  frames[key]={'path':'crops/'+hashlib.sha256(('official-test/'+key).encode()).hexdigest()[:24]+'.png',
   'relative_time_s':r['relative_time_s'],'frame_index':r['frame_index'],'image_entry':r['image_entry'],
   'annotation_entry':r['annotation_entry'],'annotation_source':'matvey_relabel_json',
   'annotation_class':r['class_name'],'label':r['label'],
   'bbox':[math.floor(r['bbox'][0]),math.floor(r['bbox'][1]),math.ceil(r['bbox'][2]),math.ceil(r['bbox'][3])]}
 by_image=defaultdict(list)
 for f in frames.values():by_image[f['image_entry']].append(f)
 if a.archive:
  with zipfile.ZipFile(archive_path) as z:
   for i,(name,targets) in enumerate(sorted(by_image.items()),1):
    info=z.getinfo(name)
    raw=z.read(name)
    with Image.open(io.BytesIO(raw)) as im:
     rgb=im.convert('RGB')
     for t in targets:
      x0,y0,x1,y1=t['bbox']
      if not 0<=x0<x1<=rgb.width or not 0<=y0<y1<=rgb.height:raise ValueError('Invalid bbox')
      dest=out/t['path'];dest.parent.mkdir(parents=True,exist_ok=True);rgb.crop(t['bbox']).save(dest)
      t['sha256']=sha256_file(dest)
      (out/(t['path']+'.json')).write_text(json.dumps({'source_crc':info.CRC,'sha256':t['sha256']}))
    print(f'images {i}/{len(by_image)}',flush=True)
 else:
  # Member CRCs identify original official files; images are downloaded without full ZIP storage.
  members={m['name']:m for m in json.loads((meta/'zip_members.json').read_text())}
  existing=meta/'official_test_software_subset.zip'
  with zipfile.ZipFile(existing) as z:cached={n:z.read(n) for n in z.namelist() if n in by_image}
  def fetch(item):
   name,targets=item;m=members[name]
   # Resume only previously extracted crops whose source CRC and PNG hash match.
   if all((out/t['path']).exists() and (out/(t['path']+'.json')).exists() for t in targets):
    ok=True
    for t in targets:
     info=json.loads((out/(t['path']+'.json')).read_text());t['sha256']=sha256_file(out/t['path']);ok &= info=={'source_crc':m['crc'],'sha256':t['sha256']}
    if ok:return name
   if name in cached:raw=cached[name]
   else:
    start=ZIP_BASE+m['offset'];end=start+30+len(name.encode())+65535+m['compressed_size']-1
    for attempt in range(3):
     try:
      req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
      with urllib.request.urlopen(req,timeout=90) as response:
       if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-'):raise ValueError('Server did not honor exact Range')
       body=response.read(end-start+2)
      if body[:4]!=b'PK\x03\x04':raise ValueError('Bad ZIP local header')
      n,e=struct.unpack_from('<HH',body,26);payload=body[30+n+e:30+n+e+m['compressed_size']]
      raw=zlib.decompress(payload,-15) if m['compression']==8 else payload
      break
     except Exception:
      if attempt==2:raise
      time.sleep(1+attempt)
   if len(raw)!=m['size'] or zlib.crc32(raw)&0xffffffff!=m['crc']:raise ValueError('Official image CRC mismatch')
   with Image.open(io.BytesIO(raw)) as im:
    for t in targets:
     x0,y0,x1,y1=t['bbox']
     if not 0<=x0<x1<=im.width or not 0<=y0<y1<=im.height:raise ValueError('Invalid bbox')
     dest=out/t['path'];dest.parent.mkdir(parents=True,exist_ok=True);im.convert('RGB').crop(t['bbox']).save(dest)
     t['sha256']=sha256_file(dest)
     (out/(t['path']+'.json')).write_text(json.dumps({'source_crc':m['crc'],'sha256':t['sha256']}))
   return name
  with ThreadPoolExecutor(max_workers=4) as pool:
   for i,_ in enumerate(pool.map(fetch,by_image.items()),1):print(f'images {i}/{len(by_image)}',flush=True)
 samples=[]
 for r in selected:
  f=frames[r['track_id']+'/'+str(r['frame_index'])]
  samples.append({'id':'test-single-'+hashlib.sha256((r['track_id']+str(r['frame_index'])).encode()).hexdigest()[:16],
   'split':'test','available_models':['single'],'track_id':r['track_id'],'experiment':r['experiment'],
   'label':r['label'],'relative_time_s':r['relative_time_s'],'frames':[f]})
 for w in windows:
  fs=[frames[selected[i]['track_id']+'/'+str(selected[i]['frame_index'])] for i in w['indices']]
  samples.append({'id':'test-gru-'+hashlib.sha256((w['track_id']+str(w['frame_index'])).encode()).hexdigest()[:16],
   'split':'test','available_models':['gru_dt'],'track_id':w['track_id'],'experiment':w['experiment'],
   'label':w['label'],'relative_time_s':w['time_s'],'frames':fs})
 catalog={'schema_version':2,'purpose':'official_test_demo_only','source':'EmbryoNet official medaka_test_data.zip',
  'source_doi':'10.48606/34','source_url':URL,'annotation_source':'matvey_relabel_json',
  'label_definition':audit['label_definition'],'time_definition':audit['time_definition'],
  'selection':'first two complete labeled tracks per fixed well, LO251–291; no model scores used',
  'scope':'fixed demonstration subset; not a replacement for full official test evaluation',
  'not_for_calibration':True,'samples':samples}
 (out/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2))
 print(json.dumps({'tracks':len(chosen),'crops':len(frames),'single_samples':len(selected),'multi_samples':len(windows),'catalog_sha256':sha256_file(out/'catalog.json')}))
if __name__=='__main__':main()
