import argparse
from .evaluation import evaluate
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();evaluate(a.root,'3d')
if __name__=='__main__':main()
