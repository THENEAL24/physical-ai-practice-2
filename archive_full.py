"""Export measured runs and the newest valid checkpoint of each active experiment."""
import argparse
from pathlib import Path
import zipfile

from experiment import PLAN


def archive(root, output):
    root, output = Path(root), Path(output)
    files = set()
    results = root/'results'
    files.update(p for p in results.rglob('*') if p.is_file())
    work = root/'work'
    for name in PLAN:
        folder = work/'logs'/name
        for path in [work/f'{name}.log',work/f'{name}.eval.log',work/f'{name}.resume.log',
                     *[folder/f for f in ('config.json','scales.json','finished.json')],
                     *folder.glob('events.out.tfevents.*'),
                     *(folder/'resume_history').rglob('*')]:
            if path.is_file():
                files.add(path)
        models = sorted((p for p in folder.glob('model_*.pt') if p.stem[6:].isdigit()),
                        key=lambda p:int(p.stem[6:]),reverse=True)
        for model in models:
            try:
                with zipfile.ZipFile(model) as z:
                    if z.testzip() is None:
                        files.add(model)
                        break
            except (zipfile.BadZipFile,OSError):
                continue
    if not files:
        raise ValueError('No files to archive')
    output.parent.mkdir(exist_ok=True,parents=True)
    temp = output.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            z.write(path,path.relative_to(root))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError('Archive CRC check failed')
    temp.replace(output)
    print(output.name,output.stat().st_size,flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();archive(args.root,args.output)
