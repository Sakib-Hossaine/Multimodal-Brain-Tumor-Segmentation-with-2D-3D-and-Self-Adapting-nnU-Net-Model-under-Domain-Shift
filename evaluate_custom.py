from src.evaluate_oof import evaluate
import argparse
p=argparse.ArgumentParser();p.add_argument('--model',choices=['2d','3d']);a=p.parse_args();evaluate('.',a.model)
