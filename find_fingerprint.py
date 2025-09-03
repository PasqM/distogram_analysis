#!/usr/bin/env python3

import json
import pickle
import os
import scipy.special
import numpy as np
import pandas as pd
import argparse
from tqdm import tqdm

def find_fingerprint(input_file, partner_length):
    d = pickle.load(open(input_file, 'rb'))
    bins = list(d['distogram']['bin_edges'] - 5/32)
    bins.append(21.84375)
    bins = np.array(bins)
    pdist = d['distogram']['logits'][:partner_length, partner_length:, :]
    pdist = scipy.special.softmax(pdist, axis=-1)
    # Compute expected value
    pdist = np.multiply(pdist, bins)
    pdist = np.sum(pdist, axis=-1)
    fingerprint = np.min(pdist, axis=-1).reshape(partner_length)
    return fingerprint

def main():
    parser = argparse.ArgumentParser(description="Create a dataframe of interaction fingerprints.")
    parser.add_argument("-i", "--interactors", required=True, help="File containing list of interactors.")
    parser.add_argument("-dir", "--model_dir", required=True, help="Directory containing model subdirectories.")
    parser.add_argument("-o", "--output", required=True, help="Output file for the distance profile matrix.")
    parser.add_argument("-n", "--partner_name", type=str, default="Q5S007", help="Name of the partner protein (default: Q5S007 (LRRK2)).")
    parser.add_argument("-p", "--partner_length", type=int, default=2527, help="Length of the partner protein (default: 2527 (LRRK2)).")
    args = parser.parse_args()

    input_dir = args.model_dir
    output_file = args.output
    partner_length = args.partner_length
    partner_name = args.partner_name

    confidence_scores = []

    interactome_file = open(args.interactors)
    interactome = []
    for row in interactome_file:
        interactome.append(row.strip())
    interactome_file.close()
    matrix = {}
    for p in tqdm(interactome):
        rank = json.load(open(os.path.join(input_dir, p, f"{partner_name}_{p}", "ranking_debug.json")))
        model = rank["order"][0]
        confidence_scores.append([rank['iptm+ptm'][model]])
        matrix[p] = find_fingerprint(os.path.join(input_dir, p, f"{partner_name}_{p}", f'result_{model}.pkl'), partner_length)
    df = pd.DataFrame(matrix).T
    df['Confidence'] = pd.Series(confidence_scores, index=df.index)
    df.to_csv(output_file, sep='\t')

if __name__ == "__main__":
    main()
