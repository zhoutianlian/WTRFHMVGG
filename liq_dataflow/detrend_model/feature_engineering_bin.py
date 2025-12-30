# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def kmeans_binning(df, n_clusters, col):
    """
    Do K-means Binning on RPN
    :param df:
    :param n_clusters:
    :param col:
    :return:
    """
    df = df.copy()
    # Reshape data for clustering
    rpn_data = np.array(df[col]).reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(rpn_data)
    df['bin_index_orig'] = kmeans.predict(rpn_data)

    # Retrieve and sort cluster centers
    cluster_centers = kmeans.cluster_centers_.flatten()
    sorted_indices = np.argsort(cluster_centers)  # Sort cluster centers by their values

    # Map old bin indices to new ordered indices
    # Create a mapping from the original labels to the sorted labels
    label_map = {old_label: new_label for new_label, old_label in enumerate(sorted_indices)}
    df['bin_index'] = df['bin_index_orig'].map(label_map)

    df.drop(columns='bin_index_orig', inplace=True)
    return df

# Usage
# df_rpn_kmeans = kmeans_binning(df_rpn, 9, 'risk_priority_number')


def kmeans_sub_binning(df, n_clusters, col):
    df = df.copy()
    # Define the high and low bin regions
    high_bins = [6, 7, 8]
    low_bins = [0, 1, 2]
    # Function to perform sub-binning on grouped bins
    def apply_grouped_sub_binning(df, bins_to_group, n_sub_bins=n_clusters):
        subset = df[df['bin_index'].isin(bins_to_group)].copy()

        rpn_subset = np.array(subset[col]).reshape(-1, 1)
        kmeans = KMeans(n_clusters=n_sub_bins, random_state=42, n_init=10).fit(rpn_subset)
        subset['sub_bin_index_orig'] = kmeans.predict(rpn_subset)

        # Retrieve and sort cluster centers
        cluster_centers = kmeans.cluster_centers_.flatten()
        sorted_indices = np.argsort(cluster_centers)  # Sort cluster centers by their values

        # Map old bin indices to new ordered indices
        # Create a mapping from the original labels to the sorted labels
        label_map = {old_label: new_label for new_label, old_label in enumerate(sorted_indices)}
        subset['sub_bin_index'] = subset['sub_bin_index_orig'].map(label_map)

        #df.drop(columns='sub_bin_index_orig', inplace=True)

        df.loc[subset.index, 'sub_bin_index'] = subset['sub_bin_index']
        return df

    # Initialize sub_bin_index
    df['sub_bin_index'] = -1

    # Apply sub-binning for grouped high and low bins
    df = apply_grouped_sub_binning(df, high_bins)
    df = apply_grouped_sub_binning(df, low_bins)

    return df

# Usage
# df_rpn_kmeans_sub = kmeans_sub_binning(df_rpn, 9, 'risk_priority_number')

def get_kmeans_stats(df):
    N = len(df)
    stats = df.groupby('bin_index')['risk_priority_number'].agg(
      interval=lambda x: (x.max() - x.min()),
      count='count',
      median='median',
      mean='mean',
      std='std',
      min='min',
      max='max'
    ).reset_index()
    stats['proportion'] = stats['count'] / N
    stats['acc_prop'] = stats['proportion'].cumsum().shift(1).fillna(0)
    stats = stats.rename(columns={
      'proportion': 'prop_q_high',
      'acc_prop': 'prop_q_low'
    })
    stats['prop_q_high'] = stats['prop_q_low'] + stats['prop_q_high']
    return stats

# Usage
# df_kmeans_stats = get_kmeans_stats(df_rpn_kmeans)
