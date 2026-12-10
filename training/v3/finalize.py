"""After one epoch, select by validation loss, evaluate native RM, and preserve release."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

from collect_native import collect


def main():
    root=Path(os.environ.get('MDRM_ROOT','/home/coder/md-rm-v3'))
    work=Path(os.environ.get('MDRM_EVAL_WORK','/mnt/ephemeral/kylelin-md-rm-v2-20261124'))
    run=root/'runs/formal-v3'
    records=[json.loads(line) for line in (run/'logging.jsonl').read_text().splitlines()]
    summary=next(r for r in reversed(records) if r.get('best_model_checkpoint'))
    selected=Path(summary['best_model_checkpoint'])
    if not selected.is_dir() or not (selected/'score_band_config.json').is_file():
        raise RuntimeError('Best validation checkpoint is incomplete')
    result={'selected_checkpoint':str(selected),'selection':'maximum full v11 validation HPA',
            'canonical_backend':'native Megatron','hf_export_parity_verified':False,'splits':{}}
    db='/home/coder/md-rm/dataset/data.sqlite'
    for split,cache in [('val','train'),('test','val')]:
        output=root/'evaluation'/split
        if output.exists():raise FileExistsError(f'Refusing to append into old evaluation: {output}')
        env=dict(os.environ,MDRM_ROOT=str(root),MDRM_WORK=str(work),MDRM_RESUME=str(selected),
                 MDRM_OUTPUT_OVERRIDE=str(output),MDRM_EVAL_CACHE=str(work/'cached-1mp-eval'/cache),
                 MDRM_SCORE_OUTPUT=str(output/'scores'),MDRM_GBS='32',MDRM_PACK_LENGTH='16384',
                 MDRM_RECOMPUTE='none',MDRM_VIT_ATTN='flash_attention_2')
        with (root/f'eval-{split}.log').open('x') as log:
            subprocess.run(['bash',str(root/'launch.sh'),'eval'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        result['splits'][split]=collect(db,output/'scores',split,output/'metrics.json')
        if not result['splits'][split]['complete_split']:
            raise RuntimeError('Final evaluation did not cover the complete split')
    release=root/'release/v3'
    release.mkdir(parents=True,exist_ok=False)
    # Source checkpoints are immutable after training; links preserve both native
    # optimizer state and HF files without duplicating tens of GB on the same disk.
    shutil.copytree(selected,release/'checkpoint',copy_function=os.link)
    shutil.copytree(root/'evaluation',release/'evaluation',copy_function=os.link)
    code=release/'code';code.mkdir()
    for pattern in ('*.py','*.sh','*.md'):
        for path in root.glob(pattern):shutil.copy2(path,code/path.name)
    for name in ['preflight-passed.json','runtime-snapshot.json','training-manifest.json']:
        if (root/name).is_file(): shutil.copy2(root/name,release/name)
    result['release']=str(release)
    (release/'COMPLETE.json').write_text(json.dumps(result,indent=2))
    (root/'FINAL_COMPLETE.json').write_text(json.dumps(result,indent=2))
    try:
        import wandb
        os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
        with wandb.init(entity='canva-core-cn',project='text2md-gemini-reward',id=os.environ.get('MDRM_RUN_ID','mdrm1125v3eagle4'),resume='allow') as wb:
            for split,values in result['splits'].items():
                for metric in ['n','mae','rmse','hpa','plcc','soft_ce','pair_accuracy_gap5']:
                    wb.summary[f'final/{split}/{metric}']=values[metric]
            wb.summary['release']=str(release)
            wb.summary['selected_checkpoint']=str(selected)
            wb.summary['evaluation_backend']='native Megatron'
            wb.summary['hf_export_parity_verified']=False
    except Exception:
        (root/'final-wandb-upload-error.txt').write_text(traceback.format_exc())
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
