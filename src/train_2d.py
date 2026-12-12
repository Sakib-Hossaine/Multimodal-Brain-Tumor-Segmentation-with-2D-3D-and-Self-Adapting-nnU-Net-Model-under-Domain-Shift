import argparse
from .training import run_fold
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--fold',default='all');p.add_argument('--resume',action='store_true');a=p.parse_args();run_fold('2d',a.fold,a.root,a.resume)
if __name__=='__main__':main()
