#!/usr/bin/env python3
"""Fetch the source data and check the file hashes."""
import argparse,hashlib,json,sys
from pathlib import Path
from urllib.request import Request,urlopen
ROOT=Path(__file__).resolve().parent

def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--raw-dir',type=Path,required=True)
 p.add_argument('--choices',type=Path)
 p.add_argument('--horizon',type=Path)
 p.add_argument('--mode',choices=['full','choices','horizon'],default='full')
 p.add_argument('--download',action='store_true'); p.add_argument('--timeout',type=float,default=120)
 a=p.parse_args(); target=a.raw_dir.resolve(); target.mkdir(parents=True,exist_ok=True); failed=False; report=[]
 for item in json.loads((ROOT/'RAW_SOURCES.json').read_text()):
  if a.mode!='full' and item['family']!=a.mode: continue
  dest=target/item['file']; given=a.choices if item['family']=='choices' else (a.horizon/item['file'] if a.horizon else None)
  try:
   if given is not None: raw=given.read_bytes(); method='local'
   elif dest.exists(): raw=dest.read_bytes(); method='existing'
   elif a.download:
    with urlopen(Request(item['url'],headers={'User-Agent':'JOCM academic replication'}),timeout=a.timeout) as response:raw=response.read()
    method='download'
   else: raise FileNotFoundError(f'Supply {item["file"]} or use --download')
   digest=sha(raw)
   if digest!=item['sha256'] and ('sha256_lf' not in item or sha(raw.replace(b'\r\n',b'\n'))!=item['sha256_lf']): raise ValueError('SHA-256 mismatch; source not accepted')
   if not dest.exists() or dest.read_bytes()!=raw: dest.write_bytes(raw)
   report.append(dict(file=item['file'],status='verified',method=method,sha256=digest,bytes=len(raw)))
   print('VERIFIED',item['file'],digest,flush=True)
  except Exception as e:
   failed=True; report.append(dict(file=item['file'],status='blocked',error=str(e)));print('BLOCKED',item['file'],str(e),flush=True)
 (target/'INPUT_STATUS.json').write_text(json.dumps(report,indent=2)+'\n')
 if failed:sys.exit(2)
if __name__=='__main__':main()
