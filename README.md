# FIFA 20 Player Segmentation Using Clustering

## Project Overview

This project explores the FIFA 20 player dataset and applies unsupervised machine learning techniques to group football players according to their demographic, physical, and playing-skill attributes.

The notebook covers data understanding, data cleaning, exploratory data analysis (EDA), feature engineering, feature selection, preprocessing, clustering, model evaluation, and cluster profiling.

The objective is to discover groups of players with similar attribute profiles and interpret those groups using their football skills and playing positions.

## Dataset

- **Dataset file:** `players_20.csv`
- **Original shape:** 18,278 rows × 104 columns
- **Observations:** Each row represents a football player.
- **Features:** Player demographics, physical attributes, wages, playing positions, and football skill ratings.

The notebook expects `players_20.csv` to be in the same directory as the notebook. If it is stored elsewhere, update the file path in the data-loading cell.

```python
data = pd.read_csv("players_20.csv")
```

> The dataset is not included in this repository. Add the dataset separately and ensure that its use and redistribution comply with its original source's terms.

## Project Workflow

1. **Data understanding**
   - Inspect the dataset dimensions, data types, descriptive statistics, and missing values.
   - Review numerical and categorical features.

2. **Data cleaning**
   - Investigate missing-value patterns, including position-specific missingness in goalkeeper and outfield attributes.
   - Remove columns with very high missing-value percentages.
   - Identify goalkeepers and handle structural missing values.
   - Check duplicate records and investigate duplicated goalkeeper attributes.

3. **Exploratory data analysis**
   - Examine numerical feature distributions and outliers.
   - Explore categorical feature frequencies.
   - Investigate relationships between player age, overall rating, wages, nationality, and playing attributes.

4. **Feature engineering and selection**
   - Split `work_rate` into `attack_work_rate` and `defense_work_rate`.
   - Select player demographic and skill attributes for clustering.
   - Exclude positional-rating columns and selected general attributes to reduce redundant information.
   - Retain genuine extreme values rather than automatically removing or capping them.

5. **Preprocessing**
   - Split the feature data into training and testing subsets using an 80:20 split (`random_state=42`).
   - Apply `StandardScaler` to numerical features.
   - Apply One-Hot Encoding to `preferred_foot`.
   - Apply Ordinal Encoding to attacking and defensive work-rate categories.

6. **Clustering**
   - K-Means
   - Agglomerative Clustering
   - DBSCAN
   - Gaussian Mixture Model (GMM)
   - Spectral Clustering

7. **Evaluation and interpretation**
   - Compare clustering results using Silhouette Score, Davies-Bouldin Score, and Calinski-Harabasz Score.
   - Profile clusters using average player attributes and playing-position distributions.
   - Visualise and interpret the resulting player groups.

## Model Results

The following scores are reported in the notebook. DBSCAN's evaluation excludes noise observations, so its scores should not be compared directly with scores calculated over all observations.

| Clustering algorithm | Number of clusters | Silhouette Score | Davies-Bouldin Score | Calinski-Harabasz Score |
|---|---:|---:|---:|---:|
| K-Means | 3 | 0.2277 | 1.4940 | 7408.50 |
| Agglomerative Clustering | 3 | 0.1953 | 1.6665 | 6745.52 |
| DBSCAN | 4 | 0.0906 | 1.0241* | 2955.04* |
| Gaussian Mixture Model | 3 | 0.2077 | 1.5738 | 6940.37 |
| Spectral Clustering | 3 | 0.2239 | 1.4807 | 7235.89 |

\* DBSCAN metrics were calculated after excluding noise points.

### Main Findings

- K-Means achieved the highest Silhouette Score and Calinski-Harabasz Score among the evaluated models.
- Spectral Clustering achieved the lowest Davies-Bouldin Score among the models evaluated on all observations.
- DBSCAN identified four clusters and classified 3,170 observations (21.68%) as noise.
- K-Means with three clusters was selected as the preferred model for further investigation.
- The K-Means clusters were interpreted broadly as:
  - **Cluster 0:** Goalkeepers, with high goalkeeping attributes.
  - **Cluster 1:** Attacking and technically skilled players.
  - **Cluster 2:** More defensive and physically balanced players.

The Silhouette Score indicates that the clusters have some overlap. The groups should therefore be interpreted as useful patterns in the data, not as perfectly separated player categories.

## Repository Structure

```text
FIFA-20-Player-Segmentation/
│
├── PRCP-1004-Fifa20(4).ipynb
├── players_20.csv                 # Add the dataset here
├── README.md
└── requirements.txt
```

## Installation

1. Clone or download this repository.
2. Open a terminal in the project directory.
3. Create and activate a virtual environment (recommended).
4. Install the required packages:

```bash
pip install -r requirements.txt
```

5. Place `players_20.csv` in the project directory.
6. Start Jupyter Notebook:

```bash
jupyter notebook
```

7. Open `PRCP-1004-Fifa20(4).ipynb` and run the cells.

## Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Notes and Limitations

- This is an exploratory unsupervised-learning project; there is no target variable used to train the clustering models.
- Cluster labels are arbitrary identifiers. Their meaning is inferred by examining the attributes and positions of players in each group.
- Clustering quality scores are relatively modest, indicating overlap between some player groups.
- The notebook's preprocessing and clustering steps should be validated on new data before any real-world deployment.
- The notebook uses `players_20.csv` as an external input; the CSV must be supplied separately.

## Author

**Yaswanth S.**
