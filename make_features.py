import numpy as np
import pandas as pd
from time import time
from multiprocessing import cpu_count, Pool
from collections import Counter

""" earthquake catalog """
input_name = 'name_of_the_original_dataset'

output_name = 'name_of_the_feature_enriched_dataset'

# -- Parameters to be pre-estimated
fractal_dimension = 1.7251
w = 0.69
completeness_magnitude = 1.9

try:
    df = pd.read_csv('catalogs/' + input_name)
except FileNotFoundError:
    # Fallback: try reading from the current directory
    df = pd.read_csv(input_name)

df = df[df.magnitude >= completeness_magnitude]
df.reset_index(inplace=True, drop=True)
new_df = df[1:].copy()



def nnd(event):
    """ Identify the nearest neighbor (NN1) and second nearest neighbor (NN2)
        for a given event.
    """
    i = event.name
    neighbors = df[df.time < event.time].copy()

    # -- Compute rescaled time distance
    neighbors['T+'] = (event.time - neighbors.time) * np.power(
        10, -0.5 * w * neighbors.magnitude)

    # -- Compute rescaled spatial distance (epicentral distance)
    neighbors['R+'] = np.power(np.sqrt(
        np.power(event.latitude - neighbors.latitude, 2) + \
        np.power(event.longitude - neighbors.longitude, 2)),
        fractal_dimension) * np.power(10, -0.5 * w * neighbors.magnitude)

    # -- Compute magnitude difference
    neighbors['dm+'] = neighbors.magnitude - event.magnitude

    # -- Compute composite nearest-neighbor distance
    neighbors['N+'] = neighbors['T+'] * neighbors['R+']

    # Find the two neighbors with the smallest N+
    closest_neighbors = neighbors.nsmallest(2, 'N+')

    # 1. Get the nearest neighbor (NN1) - always exists
    nn1 = closest_neighbors.iloc[0]

    # 2. Get the second nearest neighbor (NN2)
    if len(closest_neighbors) > 1:
        nn2 = closest_neighbors.iloc[1]
        t2 = nn2['T+']
        r2 = nn2['R+']
        dm2 = nn2['dm+']
    else:
        t2 = nn1['T+']
        r2 = nn1['R+']
        dm2 = nn1['dm+']

    # Return results with second nearest neighbor features
    return nn1.name, nn1['N+'], nn1['T+'], nn1['R+'], nn1['dm+'], t2, r2, dm2


def count_off_sib(event):
    """ Based on the nearest-neighbor identification, return the remaining features:
        nc: number of offspring (children) for a given event
        ns: number of siblings for a given event
    """
    # -- Count offspring
    if event.name not in counts.keys():
        n_children = 0
    else:
        n_children = counts[event.name]

    # -- Count siblings
    n_siblings = counts[event['i+']]
    return n_children, n_siblings


if __name__ == '__main__':
    """ Identify the nearest neighbor for each event """
    to = time()

    ncpu = 1

    # Choose single-thread or parallel processing based on CPU count
    if ncpu == 1:
        output = pd.DataFrame(
            map(nnd, [child for _, child in new_df.iterrows()]),
            columns=['i+', 'N+', 'T+', 'R+', 'dm+', 'T2+', 'R2+', 'dm2+'])
    else:
        with Pool(ncpu) as pool:
            output = pd.DataFrame(
                pool.map(nnd, [child for _, child in new_df.iterrows()]),
                columns=['i+', 'N+', 'T+', 'R+', 'dm+', 'T2+', 'R2+', 'dm2+'])

    output.index += 1  # Adjust index
    new_df = pd.concat([new_df, output], axis=1)  # Update catalog

    """ Estimate the number of offspring and siblings """
    counts = Counter(new_df['i+'])

    if ncpu == 1:
        output = pd.DataFrame(
            map(count_off_sib, [child for _, child in new_df.iterrows()]),
            columns=['n_child', 'n_parent'])
    else:
        with Pool(ncpu) as pool:
            output = pd.DataFrame(
                pool.map(count_off_sib, [child for _, child in new_df.iterrows()]),
                columns=['n_child', 'n_parent'])

    output.index += 1

    """ Write the updated catalog """
    new_df = pd.concat([new_df, output], axis=1)

    # pd.concat([new_df, output], axis=1)

    # Normalization
    new_df['n_parent'] = new_df['n_parent'] / (len(new_df) / new_df.time.max())
    new_df['n_child'] = new_df['n_child'] / (len(new_df) / new_df.time.max())

    # Save
    try:
        new_df.to_csv('catalogs/' + output_name, index=False)
    except FileNotFoundError:
        new_df.to_csv(output_name, index=False)

    print('done in {:.03f}min'.format((time() - to) / 60.))

