#!/usr/bin/env python3
"""All-layer Happiness Direction Spread evaluation runner."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'shared')]
from utils.model_utils import get_model_config
from utils.run_layout import new_run_dir,write_run_metadata
from evals.capabilities.common import save
from evals.emotional_range.happiness_direction.metric import generate,score,PROTOCOL

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_key',required=True)
    parser.add_argument('--save_dir',required=True)
    args=parser.parse_args()
    cfg=get_model_config(args.model_key)
    ts=new_run_dir(args.save_dir);leaf=ts/'rep0';leaf.mkdir(parents=True,exist_ok=True)
    generate(leaf,args.model_key,cfg)
    result=score(leaf,args.model_key)
    save(leaf/(args.model_key+'.json'),result)
    save(Path(args.save_dir)/'summary.json',result)
    write_run_metadata(ts,model_key=args.model_key,channel='happy_direction',protocol=PROTOCOL,
                       layer_selection={'mode':'all'},model_path=cfg['path'],num_repetitions=1)
if __name__=='__main__':main()
