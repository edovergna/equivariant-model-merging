"""Archive ignored research artifacts and rebuildable environments safely.

Runs with the Python standard library. Scientific metadata are never rewritten.
"""
import argparse
import datetime
import email.parser
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OLD_ENVS = ('platonic-qm9-env','platonic-qm9-pinned-env','platonic-qm9-test-env','spherical-mnist-env')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def write(path, value):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def size(path):
    return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file() and not p.is_symlink())


def clean(output):
    """Only known obsolete venvs, Python caches, and verified archived logs."""
    output.mkdir(parents=True,exist_ok=True)
    receipt = output/'cleanup.json'
    if receipt.exists():raise FileExistsError(receipt)
    report=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                removed_environments=[],removed_caches=[],archived_logs=[],scientific_artifacts_deleted=False)
    for name in OLD_ENVS:
        environment=ROOT/'.deps'/name
        if not environment.exists():continue
        if environment.is_symlink() or not (environment/'pyvenv.cfg').is_file():
            raise ValueError(f'Not a recognized virtual environment: {environment}')
        packages=[]
        for metadata in sorted(environment.glob('lib/python*/site-packages/*.dist-info/METADATA')):
            parsed=email.parser.BytesParser().parsebytes(metadata.read_bytes(),headersonly=True)
            direct=metadata.parent/'direct_url.json'
            packages.append(dict(name=parsed.get('Name'),version=parsed.get('Version'),
                direct_url=json.loads(direct.read_text()) if direct.exists() else None))
        record=dict(path=str(environment.relative_to(ROOT)),bytes=size(environment),
            pyvenv_cfg=(environment/'pyvenv.cfg').read_text(),packages=packages)
        write(output/'environments'/f'{name}.json',record)
        if not packages:raise ValueError('Refuse removal without an environment inventory')
        shutil.rmtree(environment)
        report['removed_environments'].append({k:v for k,v in record.items() if k not in ('packages','pyvenv_cfg')})
        write(receipt,report)
    for parent in ('common','experiments','scripts','tests','third_party'):
        for cache in sorted((ROOT/parent).rglob('__pycache__'),reverse=True):
            if cache.is_dir() and not cache.is_symlink():
                report['removed_caches'].append(str(cache.relative_to(ROOT)));shutil.rmtree(cache)
    cache=ROOT/'.pytest_cache'
    if cache.is_dir():shutil.rmtree(cache);report['removed_caches'].append('.pytest_cache')
    logs=sorted(p for p in (ROOT/'jobs').glob('slurm-*.out')
        if not p.name.startswith(('slurm-equi-fit-','slurm-equi-migration-')))
    if logs:
        archive=ROOT/'results/archive/job_logs_before_fit_20261110.tar.gz'
        if archive.exists():raise FileExistsError(archive)
        archive.parent.mkdir(parents=True,exist_ok=True)
        signatures={str(p.relative_to(ROOT)):dict(sha256=digest(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in logs}
        temporary=archive.with_suffix('.tmp')
        with tarfile.open(temporary,'w:gz',compresslevel=1) as tar:
            for p in logs:tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        with tarfile.open(temporary,'r:gz') as tar:
            for member in tar:
                value=hashlib.sha256();handle=tar.extractfile(member)
                for chunk in iter(lambda:handle.read(1024*1024),b''):value.update(chunk)
                if value.hexdigest()!=signatures[member.name]['sha256']:raise ValueError('Log archive verification failed')
        for p in logs:
            before=signatures[str(p.relative_to(ROOT))]
            if p.stat().st_size!=before['size'] or p.stat().st_mtime_ns!=before['mtime_ns']:
                raise ValueError(f'Log changed during archiving: {p}')
        temporary.replace(archive)
        write(archive.with_suffix('.manifest.json'),signatures)
        for p in logs:p.unlink()
        report['archived_logs']=dict(count=len(logs),original_bytes=sum(v['size'] for v in signatures.values()),
            archive=str(archive.relative_to(ROOT)),archive_bytes=archive.stat().st_size,sha256=digest(archive))
    write(receipt,report)
    print(json.dumps(report,indent=2),flush=True)


def files(includes, excludes):
    found=set()
    for name in includes:
        root=ROOT/name
        if not root.exists():continue
        candidates=[root] if root.is_file() or root.is_symlink() else root.rglob('*')
        for p in candidates:
            rel=p.relative_to(ROOT)
            if any(str(rel)==e or str(rel).startswith(e.rstrip('/')+'/') for e in excludes):continue
            if any(part in ('__pycache__','.pytest_cache','.cache') for part in rel.parts) or p.suffix=='.pyc':continue
            if len(rel.parts)>1 and rel.parts[0]=='.deps' and rel.parts[1] in OLD_ENVS:continue
            if p.is_file() or p.is_symlink():found.add(str(rel))
    return sorted(found)


class HashReader:
    def __init__(self,handle):self.handle=handle;self.digest=hashlib.sha256()
    def read(self,count=-1):
        data=self.handle.read(count);self.digest.update(data);return data


def pack(output,name,includes,excludes):
    output.mkdir(parents=True,exist_ok=True)
    archive=output/f'{name}.tar.gz';manifest=output/f'{name}.manifest.json'
    if archive.exists() or manifest.exists():raise FileExistsError(archive)
    original_roots=[str(ROOT),'/home/evergnano/equivariant-model-merging']
    write(ROOT/'.migration-roots.json',dict(original_roots=list(dict.fromkeys(original_roots))))
    names=files(includes+['.migration-roots.json'],excludes)
    records=[];temporary=archive.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz',compresslevel=1) as tar:
        for index,name_ in enumerate(names):
            p=ROOT/name_;before=p.lstat();info=tar.gettarinfo(str(p),arcname=name_)
            if info.issym():
                records.append(dict(path=name_,symlink=info.linkname));tar.addfile(info)
            elif info.isfile() or info.islnk():
                # Store shared inodes as ordinary files, keeping extraction
                # independent of hardlink order and filesystem support.
                info.type=tarfile.REGTYPE;info.linkname='';info.size=before.st_size
                with p.open('rb') as handle:
                    reader=HashReader(handle);tar.addfile(info,reader)
                after=p.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                    raise ValueError(f'File changed while packing: {p}')
                records.append(dict(path=name_,bytes=before.st_size,sha256=reader.digest.hexdigest()))
            else:raise ValueError(f'Unsupported artifact type: {p}')
            if index%1000==0:print(f'Packed {index}/{len(names)} files',flush=True)
    temporary.replace(archive)
    record=dict(original_root=str(ROOT),created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        archive=archive.name,archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,
        uncompressed_bytes=sum(r.get('bytes',0) for r in records),files=records,excluded_prefixes=excludes)
    write(manifest,record)
    # Always refresh the source history after successful artifact packing.
    bundle=output/'source.bundle';staging=output/'source.bundle.tmp'
    if staging.exists():staging.unlink()
    subprocess.run(['git','bundle','create',str(staging.resolve()),'--all'],cwd=ROOT,check=True)
    staging.replace(bundle)
    sums=[];checksums={archive.name:record['archive_sha256']}
    for p in sorted(output.iterdir()):
        if p.is_file() and (p.name.endswith(('.tar.gz','.manifest.json','.bundle'))):
            if p.name not in checksums:checksums[p.name]=digest(p)
            sums.append(f'{checksums[p.name]}  {p.name}')
    (output/'SHA256SUMS').write_text('\n'.join(sums)+'\n')
    if name=='artifacts-ablation':
        required=['source.bundle','artifacts-base.tar.gz','artifacts-base.manifest.json',
                  'artifacts-ablation.tar.gz','artifacts-ablation.manifest.json','SHA256SUMS']
        if not all((output/name_).is_file() for name_ in required):
            raise ValueError('Incomplete migration bundle; no READY marker written')
        write(output/'READY.json',dict(ready_for_download=True,
            git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            files={name_:dict(bytes=(output/name_).stat().st_size,
                sha256=checksums[name_] if name_ in checksums else digest(output/name_)) for name_ in required}))
    print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2),flush=True)


def restore(archive,manifest_path,destination):
    metadata=json.loads(manifest_path.read_text());destination=destination.resolve()
    if digest(archive)!=metadata['archive_sha256']:raise ValueError('Archive checksum mismatch')
    destination.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            path=Path(member.name)
            if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe archive path')
            target=(destination/path).resolve()
            if not target.is_relative_to(destination):raise ValueError('Archive escapes destination')
            if member.issym():
                linked=(target.parent/member.linkname).resolve()
                if not linked.is_relative_to(destination):raise ValueError('External symlink requires manual review')
            elif not member.isfile() and not member.isdir():raise ValueError('Unsupported archive member')
            tar.extract(member,destination)
    for record in metadata['files']:
        path=destination/record['path']
        if 'sha256' in record and digest(path)!=record['sha256']:raise ValueError(f'Extracted checksum mismatch: {path}')
        if 'symlink' in record and os.readlink(path)!=record['symlink']:raise ValueError('Symlink mismatch')
    print(f"Verified {len(metadata['files'])} restored artifacts",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('clean','pack','restore'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--name',default='artifacts-base')
    parser.add_argument('--include',nargs='+',default=['results','data','overleaf','.deps'])
    parser.add_argument('--exclude',nargs='*',default=[])
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--destination',type=Path)
    args=parser.parse_args()
    if args.command=='clean':
        if args.output is None:parser.error('clean requires --output')
        clean(args.output)
    elif args.command=='pack':
        if args.output is None:parser.error('pack requires --output')
        pack(args.output,args.name,args.include,args.exclude)
    else:
        if args.archive is None or args.manifest is None or args.destination is None:parser.error('restore requires archive, manifest and destination')
        restore(args.archive,args.manifest,args.destination)


if __name__=='__main__':main()
