import pandas as pd
import hdbscan

pois_train = pd.read_csv('data/mushroom_poisonous_train.csv')
pois_test = pd.read_csv('data/mushroom_poisonous_test.csv')
habi_train = pd.read_csv('data/mushroom_habitat_train.csv')
habi_test = pd.read_csv('data/mushroom_habitat_test.csv')

pois = pd.concat([pois_train, pois_test], ignore_index=True)
habi = pd.concat([habi_train, habi_test], ignore_index=True)

clusterer = hdbscan.HDBSCAN(min_cluster_size = 10,
                            min_samples = 3,
                            metric = 'hamming')

def analyze_clusters(df, target, dataset_name):

    print("\n" + "=" * 70)
    print(f"CLUSTER ANALYSIS: {dataset_name}")
    print("=" * 70)

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # HDBSCAN requires numerical input
    # Convert categorical columns to integer codes
    X_encoded = X.copy()

    for col in X_encoded.columns:
        X_encoded[col] = X_encoded[col].astype('category').cat.codes

    # Ensure all values are numeric
    X_encoded = X_encoded.astype(float)

    # Handle missing values (-1 represents missing values)
    X_encoded = X_encoded.fillna(-1)

    # Verify conversion
    print("\nChecking encoded data types:")
    print(X_encoded.dtypes)
    print("All numeric:", X_encoded.select_dtypes(exclude='number').empty)

    # Run HDBSCAN
    model = hdbscan.HDBSCAN(
        min_cluster_size=100,
        min_samples=3,
        metric='hamming'
    )

    cluster_labels = model.fit_predict(X_encoded)

    # Add cluster labels to dataframe
    results = df.copy()
    results['cluster'] = cluster_labels

    # Exclude noise points (-1) for cluster statistics
    clustered = results[results['cluster'] != -1]

    # Basic clustering statistics
    n_clusters = clustered['cluster'].nunique()
    n_noise = (cluster_labels == -1).sum()
    avg_cluster_size = (
        len(clustered) / n_clusters if n_clusters > 0 else 0
    )

    print(f"\nTotal mushrooms: {len(df)}")
    print(f"Number of clusters: {n_clusters}")
    print(f"Noise points: {n_noise} ({n_noise / len(df):.2%})")
    print(f"Average cluster size: {avg_cluster_size:.2f}")

    # --------------------------------------------------
    # Target consistency per cluster
    # --------------------------------------------------

    target_stats = []

    for cluster_id, group in clustered.groupby('cluster'):

        target_counts = group[target].value_counts()
        majority_target = target_counts.index[0]

        consistency = target_counts.iloc[0] / len(group)

        target_stats.append({
            'Cluster': cluster_id,
            'Size': len(group),
            'Majority Target': majority_target,
            'Target Consistency': consistency,
            'Target Distribution': target_counts.to_dict()
        })

    target_table = pd.DataFrame(target_stats)

    if not target_table.empty:
        target_table = target_table.sort_values(
            'Target Consistency',
            ascending=False
        )

        print("\nTARGET CONSISTENCY BY CLUSTER")
        print(
            target_table.to_string(
                index=False,
                formatters={
                    'Target Consistency': '{:.2%}'.format
                }
            )
        )

    # --------------------------------------------------
    # Most consistent features per cluster
    # --------------------------------------------------

    feature_stats = []

    for cluster_id, group in clustered.groupby('cluster'):

        for feature in X.columns:

            # Most common value for this feature in the cluster
            value_counts = group[feature].value_counts(
                normalize=True,
                dropna=False
            )

            if value_counts.empty:
                continue

            most_common_value = value_counts.index[0]
            consistency = value_counts.iloc[0]

            feature_stats.append({
                'Cluster': cluster_id,
                'Feature': feature,
                'Most Common Value': most_common_value,
                'Consistency': consistency,
                'Cluster Size': len(group)
            })

    feature_table = pd.DataFrame(feature_stats)

    if not feature_table.empty:

        # Sort strongest indicators first within each cluster
        feature_table = feature_table.sort_values(
            ['Cluster', 'Consistency'],
            ascending=[True, False]
        )

        print("\nTOP 5 MOST CONSISTENT FEATURES PER CLUSTER")

        for cluster_id in sorted(feature_table['Cluster'].unique()):

            print(f"\nCluster {cluster_id}:")

            cluster_features = feature_table[
                feature_table['Cluster'] == cluster_id
            ].head(5)

            print(
                cluster_features[
                    ['Feature', 'Most Common Value', 'Consistency']
                ].to_string(
                    index=False,
                    formatters={
                        'Consistency': '{:.2%}'.format
                    }
                )
            )

    return results, target_table, feature_table


# --------------------------------------------------
# Run HDBSCAN on both datasets
# --------------------------------------------------

pois_results, pois_target_stats, pois_features = analyze_clusters(
    pois,
    target='poisonous',
    dataset_name='MUSHROOM POISONOUS DATASET'
)

habi_results, habi_target_stats, habi_features = analyze_clusters(
    habi,
    target='habitat',
    dataset_name='MUSHROOM HABITAT DATASET'
)


# --------------------------------------------------
# Export results to CSV
# --------------------------------------------------

pois_results.to_csv('results/hdbscan/poisonous_cluster_results.csv', index=False)
habi_results.to_csv('results/hdbscan/habitat_cluster_results.csv', index=False)

pois_target_stats.to_csv('results/hdbscan/poisonous_target_stats.csv', index=False)
habi_target_stats.to_csv('results/hdbscan/habitat_target_stats.csv', index=False)

pois_features.to_csv('results/hdbscan/poisonous_feature_stats.csv', index=False)
habi_features.to_csv('results/hdbscan/habitat_feature_stats.csv', index=False)

print("\nAnalysis complete. Results exported to CSV.")