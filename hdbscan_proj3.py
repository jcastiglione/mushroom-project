import pandas as pd

pois_train = pd.read_csv('data/mushroom_poisonous_train.csv')
pois_test = pd.read_csv('data/mushroom_poisonous_test.csv')
habi_train = pd.read_csv('data/mushroom_habitat_train.csv')
habi_test = pd.read_csv('data/mushroom_habitat_test.csv')

#HDBSCAN Model
#Combine the test and train data sets since this is clustering
#Run HDBSCAN to cluster all the points
#Display some clustering stats
#   How many clusters, avg cluster size, consistency in target across each cluster
#Make table (per cluster?) of the most consistent variables
#   Example: Cluster 4 has 94% of muchrooms with green cap, so green cap is a strong indicator
#That's really the whole thing.