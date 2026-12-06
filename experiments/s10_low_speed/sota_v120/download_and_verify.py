"""Download or join the current simulation submission; Python standard library."""
import argparse,hashlib,json,urllib.request,zipfile
from pathlib import Path
BASE='https://raw.githubusercontent.com/maxwelllls/rl_training/evidence/s10-sim-v120/'
EXPECTED='e2832178ddbed06203a0ba9bc65a5ad615b1fb3c4271ef6797c16f94eef177dc'
p=argparse.ArgumentParser();p.add_argument('--local-parts',type=Path);p.add_argument('--directory',type=Path,default=Path.cwd());a=p.parse_args()
a.directory.mkdir(parents=True,exist_ok=True)
if a.local_parts:manifest=json.loads((a.local_parts/'manifest.json').read_text())
else:
 with urllib.request.urlopen(BASE+'manifest.json',timeout=45) as source:manifest=json.load(source)
assert manifest['archive_sha256']==EXPECTED
output=a.directory/manifest['archive'];digest=hashlib.sha256();total=0
with output.open('wb') as destination:
 for part in manifest['parts']:
  print('Reading',part['path'],flush=True);part_digest=hashlib.sha256();size=0
  source=(a.local_parts/part['path']).open('rb') if a.local_parts else urllib.request.urlopen(BASE+part['path'],timeout=180)
  with source:
   while block:=source.read(1024**2):destination.write(block);digest.update(block);part_digest.update(block);size+=len(block)
  assert size==part['bytes'] and part_digest.hexdigest()==part['sha256'];total+=size
assert total==manifest['archive_bytes'] and digest.hexdigest()==EXPECTED
with zipfile.ZipFile(output) as archive:assert archive.testzip() is None
print('Verified simulation archive',output,EXPECTED)
