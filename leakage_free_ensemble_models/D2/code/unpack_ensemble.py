"""Restore losslessly archived KRR files into a new destination."""
from pathlib import Path
import argparse
import hdf5_ensemble as storage

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--package',type=Path,help='One dataset/level HDF5 file')
    group.add_argument('--dataset-root',type=Path,help='Restore every archived file in one D1/D2 package')
    parser.add_argument('--output',type=Path,required=True,help='A new directory; existing files are never overwritten')
    args=parser.parse_args()
    restored=(storage.unpack(args.package,args.output) if args.package else storage.unpack_dataset(args.dataset_root,args.output))
    print(f'Restored {len(restored)} original files, each verified by SHA256. Plain code/results/figures remain alongside the HDF5 packages.')

if __name__=='__main__':main()
