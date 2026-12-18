import plotly.express as px
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import dcc, dash_table, html,ctx, callback, Output, Input, State, clientside_callback, no_update
import pages.data.retrieve_data as retrieve_data
import umap
import pickle
from dash.exceptions import PreventUpdate

from sklearn.model_selection import RandomizedSearchCV, train_test_split
from scipy.stats import randint
import polars as pl
import pyarrow as pa
from dash_iconify import DashIconify
import dash_ag_grid as dag
import dash_mantine_components as dmc
import plotly.figure_factory as ff
import os
import sys
import hashlib
import logging
# Add these imports for Leiden clustering
import igraph as ig
import leidenalg as la
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.metrics import adjusted_rand_score
import seaborn as sns

# all symbols with -open; used for grouping data points in the UMAP plot
symbols = [100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115]
colorMap = px.colors.qualitative.Dark24


def apply_normalization(df, mode):
    """Apply normalization to a participant × item DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Numeric participant × item matrix.
    mode : str | bool
        Normalization mode.  Accepts:
        - 'none' or False/None  → no transformation
        - 'zscore' or True      → row-wise Z-score per participant (mean=0, std=1)
        - 'zscore_col'          → column-wise Z-score per item (mean=0, std=1 across participants)
        - 'mean_center'         → row-wise mean centering per participant (subtract participant mean)
        - 'mean_center_col'     → column-wise mean centering per item (subtract item mean)
        - 'residuals'           → two-way residualization: R[n,p] - item_mean[p] - subject_mean[n] + grand_mean
        - 'l2'                  → row-wise L2 normalization (unit norm)
        - 'mean_l2'             → mean-center rows then L2 normalize
    Returns
    -------
    pd.DataFrame with the same shape as *df*.
    """
    from sklearn.preprocessing import normalize as sk_normalize

    df = df.apply(pd.to_numeric, errors='coerce')

    # Coerce legacy boolean values
    if mode is True:
        mode = 'zscore'
    elif mode is False or mode is None:
        mode = 'none'

    if mode == 'none':
        return df
    elif mode == 'zscore':
        row_means = df.mean(axis=1)
        row_stds = df.std(axis=1).replace(0, 1).fillna(1)
        df = df.sub(row_means, axis=0).div(row_stds, axis=0)
    elif mode == 'zscore_col':
        col_means = df.mean(axis=0)
        col_stds = df.std(axis=0).replace(0, 1).fillna(1)
        df = df.sub(col_means, axis=1).div(col_stds, axis=1)
    elif mode == 'mean_center':
        row_means = df.mean(axis=1)
        df = df.sub(row_means, axis=0)
    elif mode == 'mean_center_col':
        col_means = df.mean(axis=0)
        df = df.sub(col_means, axis=1)
    elif mode == 'residuals':
        grand_mean = df.stack().mean()
        item_means = df.mean(axis=0)   # mean across participants for each item (column-wise)
        subject_means = df.mean(axis=1)  # mean across items for each participant (row-wise)
        df = df.sub(item_means, axis=1).sub(subject_means, axis=0).add(grand_mean)
    elif mode == 'l2':
        normed = sk_normalize(df.fillna(0).values, norm='l2')
        df = pd.DataFrame(normed, index=df.index, columns=df.columns)
    elif mode == 'mean_l2':
        row_means = df.mean(axis=1)
        df = df.sub(row_means, axis=0)
        normed = sk_normalize(df.fillna(0).values, norm='l2')
        df = pd.DataFrame(normed, index=df.index, columns=df.columns)
    return df


# ============================================================================
# PERCEPTUAL SCALE

# Non-linear mapping from 0-5 Likert scale to perceptual percentage values.
# Source: user-defined perceptual equivalence scale.
PERCEPTUAL_SCALE = {0: 0, 1: 11, 2: 27, 3: 67, 4: 83, 5: 100}
PERCEPTUAL_SCALE_TICKS = [0, 11, 27, 67, 83, 100]
PERCEPTUAL_SCALE_LABELS = ["No-one (0%)", "Few (11%)", "Some (27%)", "Many (67%)", "Most (83%)", "Everyone (100%)"]
PERCEPTUAL_SCALE_RANGE = [-2, 105]


def apply_perceptual_scale(df, item_cols):
    """Convert 0-5 ratings in *item_cols* to perceptual percentage values (0–100).

    Values that cannot be mapped (NaN or out-of-range) remain NaN.
    The original DataFrame is not mutated; a copy is returned.
    """
    df = df.copy()
    for col in item_cols:
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors='coerce')
            df[col] = numeric.map(PERCEPTUAL_SCALE)
    return df


# ============================================================================
# CENTRALIZED VARIETY ORDERING AND CLASSIFICATION
# ============================================================================

def get_variety_classification():
    """
    Central definition of variety types and their ordering.
    Returns a dictionary with variety mappings and ordered lists.
    """
    return {
        "ENL": [
            "England", "Scotland", "US", "Ireland",
            "England_North", "England_South", "England_UNCLEAR",
            "England (North)", "England (South)", "England (UNCLEAR)",
            "Ireland (GB-NIR)", "Ireland (IRL)",
        ],
        "ESL": ["Gibraltar", "India", "Malta", "Puerto Rico"], 
        "EFL": ["Germany", "Slovenia", "Sweden"]
    }

def get_variety_mapping():
    """Get variety to type mapping (e.g., 'England' -> 'ENL', 'AI-GPT-England' -> 'AI-ENL')"""
    classification = get_variety_classification()
    mapping = {}
    for vtype, varieties in classification.items():
        for variety in varieties:
            mapping[variety] = vtype
            mapping[f"AI-GPT-{variety}"] = f"AI-{vtype}"
    return mapping

def get_ordered_varieties():
    """Get all varieties in the standard order: ENL, ESL, EFL (alphabetical within each type)"""
    classification = get_variety_classification()
    ordered = []
    for vtype in ["ENL", "ESL", "EFL"]:
        ordered.extend(classification[vtype])
    return ordered

def sort_varieties_by_standard_order(varieties):
    """Sort a list of varieties according to the standard ordering"""
    standard_order = get_ordered_varieties()
    # Create a mapping of variety to its position in standard order
    order_map = {variety: idx for idx, variety in enumerate(standard_order)}
    # Sort varieties by their position in standard order, unknown varieties go to end
    return sorted(varieties, key=lambda x: order_map.get(x, 999))

def sort_groups_for_plot(groups, groupby="variety"):
    """
    Sort groups according to appropriate ordering rules.
    For varieties, use standard variety order. For other groups, use alphabetical.
    """
    if groupby == "variety":
        # These are actual variety names - use standard ordering
        return sort_varieties_by_standard_order(groups)
    elif groupby in ["vtype", "vtype_balanced"]:
        # These are variety types (ENL, ESL, EFL, AI-ENL, AI-ESL, AI-EFL) - use standard type order
        type_order = ["ENL", "ESL", "EFL", "AI-ENL", "AI-ESL", "AI-EFL"]
        return sorted(groups, key=lambda x: type_order.index(x) if x in type_order else 999)
    else:
        # For gender or other categories, use alphabetical
        return sorted(groups)

def getEmptyPlot(msg="No data available."):
        # empty figure that says you should check the selected range
        fig = go.Figure()
        fig.add_annotation(
        text=msg,
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=12)
         )
        fig.update_layout(template="simple_white")
        return fig

def find_non_zero_positions_values_and_ids(symbols, ids):
    # Get positions, values and corresponding IDs for curves in scatterplot
    # This function is a helper function of getGroupingsFromFigure
    result = [(i, symbol, ids[i]) for i, symbol in enumerate(symbols) if symbol != 0]
    return result


def getGroupingsFromFigure(figure):
    # Extract scatter-plot groups for auxiliary plots and group comparison.
    marked_points = []
    
    # Handle None or empty figure
    if figure is None or 'data' not in figure:
        return marked_points
    
    for trace in figure['data']:
        # Skip subplot 2 traces in 4D mode (duplicates of subplot 1)
        _meta = trace.get('meta') if isinstance(trace, dict) else getattr(trace, 'meta', None)
        if isinstance(_meta, dict) and _meta.get('subplot') == 2:
            continue
        if 'marker' in trace and 'symbol' in trace['marker'] and 'opacity' in trace['marker']:
            # Only consider markers with opacity > 0
            marker_opacity = trace['marker']['opacity']
            # marker_opacity can be a single value or a list
            if isinstance(trace['marker']['symbol'], list):
                symbols = trace['marker']['symbol']
                ids = trace['ids']
                # If opacity is a list, filter by each point; if scalar, apply to all
                if isinstance(marker_opacity, list):
                    filtered = [
                        (i, sym, id_)
                        for i, (sym, id_, op) in enumerate(zip(symbols, ids, marker_opacity))
                        if op > 0
                    ]
                else:
                    if marker_opacity > 0:
                        filtered = [
                            (i, sym, id_)
                            for i, (sym, id_) in enumerate(zip(symbols, ids))
                        ]
                    else:
                        filtered = []
                if filtered:
                    grouped_points = [(pos, sym, id_) for pos, sym, id_ in filtered if sym !=0]
                    marked_points.append(grouped_points)
    # concat to dataframe
    if marked_points:
        df = pd.concat([pd.DataFrame(group, columns=['position', 'symbol', 'id']) 
                       for group in marked_points], ignore_index=True)
    else:
        df = pd.DataFrame(columns=['position', 'symbol', 'id'])
    return {"dataframe": df.to_dict("records")}
"""
def getGroupingsFromFigure(figure):
    # Extract scatter-plot groups for auxiliary plots and group comparison.
    marked_points = []
    
    # Handle None or empty figure
    if figure is None or 'data' not in figure:
        return {"dataframe": []}
    
    for trace in figure['data']:
        if 'marker' in trace and 'symbol' in trace['marker']:
            if isinstance(trace['marker']['symbol'], list):
                symbols = trace['marker']['symbol']
                ids = trace['ids']
                grouped_points = find_non_zero_positions_values_and_ids(symbols, ids)
                marked_points.append(grouped_points)
    # comcat to dataframe
    df = pd.concat([pd.DataFrame(group, columns=['position', 'symbol', 'id']) 
                   for group in marked_points], ignore_index=True)
    return {"dataframe":df.to_dict("records")}
"""
def getColorGroupingsFromFigure(figure):
    # get groupings based on varietes from a figure.
    # assumes that there are no groupings in the figure
    curves_info = []
    
    # Handle None or empty figure
    if figure is None or 'data' not in figure:
        return curves_info
    
    # Check if the figure contains subplots
    if 'data' in figure:
        traces = figure['data']
        
        for trace in traces:
            # Skip subplot 2 traces in 4D mode (duplicates of subplot 1)
            _meta = trace.get('meta') if isinstance(trace, dict) else getattr(trace, 'meta', None)
            if isinstance(_meta, dict) and _meta.get('subplot') == 2:
                continue
            # Process both 2D scatter and 3D scatter traces
            _type = trace.get('type') if isinstance(trace, dict) else getattr(trace, 'type', '')
            if _type in ('scatter', 'scatter3d') and 'marker' in trace:
                # Extract info from each trace
                if 'marker' in trace and 'color' in trace['marker']:
                    color = trace['marker']['color']
                    color = color[0] if isinstance(color, tuple) else color
                    ids = trace['ids'],
                    ids = ids[0] if isinstance(ids, tuple) else ids
                    name = [trace['name']] * len(color)
                    curve_info = pd.DataFrame({'color': color, 'ids': ids, 'name': name})
                    curves_info.append(curve_info)
    
    # Convert to DataFrame
    if curves_info:
        df = pd.concat(curves_info, ignore_index=True)
    else:
        df = pd.DataFrame(columns=['color', 'ids', 'name'])
        
    return {"dataframe": df.to_dict("records")}

def getAuxiliaryPlot(Informants,participants,items):
    # histogram of selected data points in UMAP plot;
    # to do: mode switch for groups vs age/gender selection
    if len(participants) == 0:
        fig = getEmptyPlot()
        return fig
    #data = retrieve_data.getInformantDataGrammar(participants=participants, imputed=True)
    data = Informants.copy(deep=True)
    data = data.loc[data['InformantID'].isin(participants)]
    data['Age'] = data['Age'].astype(float)
    # distribution of age and gender
    fig = px.histogram(data, x='Age', color='Gender', title='Histogram: Age/Gender', barmode="overlay", range_x=[0, 60])
    fig.update_layout(template="simple_white")
    return fig

def performLeidenClustering(data, n_neighbors=15, resolution=0.5, mode="connectivity",metric="cosine"):
    """
    Perform Leiden clustering on the data
    
    Args:
        data (pd.DataFrame): The filtered grammar data
        n_neighbors (int): Number of neighbors for k-NN graph construction
        resolution (float): Resolution parameter for Leiden clustering
    
    Returns:
        np.array: Cluster assignments for each data point
    """
    # Create k-NN graph
    knn_graph = kneighbors_graph(data, n_neighbors=n_neighbors, mode=mode,metric=metric)
    
    # Convert to igraph
    sources, targets = knn_graph.nonzero()
    g = ig.Graph()
    g.add_vertices(len(data))
    g.add_edges(list(zip(sources, targets)))
    
    # Perform Leiden clustering
    #partition = g.community_leiden(resolution=resolution)
    partition = la.find_partition(g, la.ModularityVertexPartition)
    return partition.membership

def compute_umap_quality_metrics(X, embedding, k=10):
    """
    Compute UMAP information retention metrics.

    - Trustworthiness: are low-D neighbours also close in high-D? (false-neighbour penalty)
    - Continuity: are high-D neighbours also close in low-D? (missing-neighbour penalty)
    - KNN preservation: fraction of k-NN shared between high-D and low-D spaces

    All values are in [0, 1]; higher is better.
    """
    from sklearn.manifold import trustworthiness as _trustworthiness
    from sklearn.neighbors import NearestNeighbors
    import numpy as np

    X = np.array(X, dtype=float)
    embedding = np.array(embedding, dtype=float)
    n = len(X)
    k = min(k, n - 1)

    trust = float(_trustworthiness(X, embedding, n_neighbors=k))
    cont  = float(_trustworthiness(embedding, X, n_neighbors=k))

    nbrs_high = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(X)
    nbrs_low  = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(embedding)
    idx_high = nbrs_high.kneighbors(X, return_distance=False)[:, 1:]
    idx_low  = nbrs_low.kneighbors(embedding, return_distance=False)[:, 1:]
    knn_pres = float(np.mean([
        len(set(idx_high[i]) & set(idx_low[i])) / k
        for i in range(n)
    ]))

    return {
        'trustworthiness': round(trust, 3),
        'continuity':      round(cont,  3),
        'knn_preservation': round(knn_pres, 3),
        'k': k,
    }

def compute_neighbourhood_purity(X, labels, k, metric):
    """Describe label agreement among the k nearest *other* labelled participants.

    per_participant contains (label, purity) pairs in input order; an undefined
    score is None. Both composition axes follow the group order in summary.
    """
    X = np.asarray(X)
    labels = pd.Series(labels, dtype='string').str.strip().replace('', pd.NA)
    if X.ndim != 2 or len(X) != len(labels):
        raise ValueError("Expected one label per row of the participant-by-item matrix")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")

    codes, groups = pd.factorize(labels, sort=True)
    valid = codes >= 0
    codes = codes[valid]
    n = len(codes)
    k = max(0, min(int(k), n - 1))
    scores = np.full(len(labels), None, dtype=object)
    result = {'k': k, 'mean': None, 'summary': [], 'composition': []}
    if k:
        profiles = X[valid]
        # With no query argument sklearn excludes self, including for duplicate profiles.
        neighbours = NearestNeighbors(n_neighbors=k, metric=metric).fit(profiles).kneighbors(return_distance=False)
        if metric == 'cosine':
            # UMAP defines distance between two all-zero profiles as 0; sklearn uses 1.
            nonzero_mask = profiles.any(axis=1)
            zero = np.flatnonzero(~nonzero_mask)
            if len(zero) > 1:
                nonzero = np.flatnonzero(nonzero_mask)
                for i in zero:
                    neighbours[i] = np.concatenate((zero[zero != i], nonzero))[:k]

        neighbour_groups = codes[neighbours]
        purity = (codes[:, None] == neighbour_groups).mean(axis=1)
        scores[valid] = purity
        sizes = np.bincount(codes)
        g = len(groups)
        counts = np.bincount((codes[:, None] * g + neighbour_groups).ravel(), minlength=g * g)
        composition = counts.reshape(g, g) / (sizes[:, None] * k)
        result['mean'] = float(purity.mean())
        result['composition'] = composition.tolist()
        for group, size, observed in zip(groups, sizes.tolist(), composition.diagonal().tolist()):
            chance = (size - 1) / (n - 1)
            result['summary'].append({
                'group': group, 'n': size, 'mean': observed, 'chance': chance,
                'difference': observed - chance, 'unreliable': size <= k,
            })

    result['per_participant'] = list(zip(labels.to_numpy(dtype=object, na_value=None), scores.tolist()))
    return result


UMAP_FIGURE_VERSION = 5
UMAP_HOVER_COLUMNS = [
    'InformantID', 'MainVariety', 'MainVariety_Original', 'Age', 'Gender',
    'RatioMainVariety', 'YearsLivedInMainVariety', 'CountryCollection', 'Year',
]
UMAP_LANGUAGE_COLUMNS = ['LanguageHome', 'LanguageMother', 'LanguageFather']
UMAP_HOVER_LABELS = [
    'InformantID', 'Main Variety', 'Main Variety (other)', 'Age', 'Gender',
    'Ratio (Main Variety)', 'Years lived in (Main Variety)', 'CountryCollection', 'Year',
]
UMAP_LANGUAGE_LABELS = ['Languages used at home', "Language mother", "Language father"]


def getUMAPplot(grammarData, GrammarItemsCols, leiden=False, distance_metric='cosine',pairs=False, regional_mapping=False, umap_3d=False, umap_4d=False, **kwargs):
    """
    Generate UMAP plot for grammar data with Leiden clustering
    
    Args:
        grammarData (pd.DataFrame): Grammar data
        GrammarItemsCols (list): List of grammar item columns
        distance_metric (str): Distance metric for UMAP ['euclidean','manhattan','cosine']
        **kwargs: Additional parameters including leiden_resolution
    """

    
    # to do: return no_update when no data is selected
        #data = retrieve_data.getGrammarData(imputed=True, items=items, participants=participants)
    data = grammarData
    items=[]
    selected_informants=[]
    ratio_as_opacity=False
    dataCols = GrammarItemsCols
    n_neighbours = 15
    min_dist = 0.1
    force_rerender = False
    leiden_resolution = 0.8
    standardize=False
    densemap=False
    dens_lambda=2.0
    # filter data
    for key, value in kwargs.items():
        if key == 'items':
            # filter data by grammatical items, supplied is a list of column names
            items = value
        if key == 'informants':
            informants = value
            informants = informants['InformantID'].to_list()
        if key == 'selected_informants':
            selected_informants = value
        if key == 'ratio_as_opacity':
            ratio_as_opacity = value
        if key == 'n_neighbours':
            n_neighbours = value
        if key == 'min_dist':
            min_dist = value
        if key == 'force_rerender':
            force_rerender = value
        if key == 'leiden_resolution':
            leiden_resolution = value
        if key == 'distance_metric':
            distance_metric = value
        if key == 'standardize':
            standardize = value
        if key == 'densemap':
            densemap = value
        if key == 'dens_lambda':
            dens_lambda = value
        if key == 'umap_3d':
            umap_3d = value
        if key == 'umap_4d':
            umap_4d = value
    # 4D and 3D are mutually exclusive; 4D takes precedence
    if umap_4d:
        umap_3d = False


    # Determine which informants to use for UMAP calculation
    umap_informants = selected_informants or informants
    data = data.loc[data['InformantID'].isin(umap_informants)].reset_index()
    if items:
        dataCols = [item for item in dataCols if item in items]

    # Try to load prerendered UMAP plot if available
    preset_dir = os.path.join(os.path.dirname(__file__), "umap_presets")
    def _hash_list(lst):
        return hashlib.md5(str(sorted(lst)).encode()).hexdigest() if lst else "all"
    umap_informants_hash = _hash_list(data['InformantID'].tolist())
    items_hash = _hash_list(list(dataCols))
    # --- include distance_metric and regional_mapping in the hash/filename ---
    regional_suffix = "_regional" if regional_mapping else ""
    dim_suffix = "_4d" if umap_4d else ("_3d" if umap_3d else "")
    # Include a style version so cached figures stay in sync with marker/contour styling updates.
    mode_suffix = ("_pairs" if pairs else "") + (f"_leiden{leiden_resolution}" if leiden else "")
    style_suffix = f"{mode_suffix}_stylev{UMAP_FIGURE_VERSION}"
    preset_filename = f"umap_{umap_informants_hash}_{items_hash}_{n_neighbours}_{min_dist}_{distance_metric}_{standardize}_{densemap}_{dens_lambda if densemap else 'nd'}{regional_suffix}{dim_suffix}{style_suffix}.pkl"
    database_identity = retrieve_data.current_database().identity
    preset_dir = os.path.join(preset_dir, database_identity)
    preset_path = os.path.join(preset_dir, preset_filename)
    if os.path.exists(preset_path) and not force_rerender:
        try:
            with open(preset_path, "rb") as f:
                fig, quality_metrics = pickle.load(f)
            return fig, quality_metrics
        except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
            logging.getLogger(__name__).warning("Cannot read UMAP preset %s; recomputing: %s", preset_path, exc)
    
    filtered_data = data.loc[:,dataCols]

    filtered_data = apply_normalization(filtered_data, standardize)

    # run umap
    # Note: it *might* cause a problem with PyInstaller on Windows if UMAP tries to use process-based parallelism (joblib) in a background callback. Setting njobs to 1 would be the safer option. Let's see if the deserialization was the real culprit.
    umap_n_jobs = -1
    reducer = umap.UMAP(
        n_components=4 if umap_4d else (3 if umap_3d else 2),
        n_neighbors=n_neighbours,
        min_dist=min_dist,
        metric=distance_metric,
        n_jobs=umap_n_jobs,
        low_memory=False,
        densmap=densemap,
        dens_lambda=dens_lambda
    )
    embedding_array = reducer.fit_transform(filtered_data)

    # Compute quality metrics on the raw numpy arrays before converting to DataFrame
    # Use n_neighbours as k so the metrics reflect exactly what UMAP was optimising for
    try:
        quality_metrics = compute_umap_quality_metrics(
            filtered_data.values,
            embedding_array,
            k=n_neighbours
        )
    except Exception:
        quality_metrics = {}

    variety_types = data.get('Variety_Type', pd.Series(index=data.index, dtype='string'))
    variety_types = variety_types.astype('string').str.strip().str.removeprefix('AI-')
    varieties = data['MainVariety'].astype('string').str.strip()
    # The display pools unclear responses and genuine small varieties into "Other".
    original = data['MainVariety_Original'].astype('string').str.strip().fillna('')
    unlabelled = varieties.eq('UNCLEAR') | (varieties.eq('Other') & original.isin(['', 'UNCLEAR']))
    purity_labels = {
        'MainVariety': varieties.mask(unlabelled),
        'Variety_Type': variety_types.where(variety_types.isin(['ENL', 'ESL', 'EFL'])),
    }
    purity_points = {}
    quality_metrics['neighbourhood_purity'] = {}
    for field, labels in purity_labels.items():
        purity = compute_neighbourhood_purity(filtered_data, labels, n_neighbours, distance_metric)
        purity_points[field] = {
            'k': purity['k'],
            'participants': dict(zip(data['InformantID'].astype(str), purity.pop('per_participant'))),
        }
        quality_metrics['neighbourhood_purity'][field] = purity

    # to dataframe for plotting
    if umap_4d:
        embedding = pd.DataFrame(embedding_array, columns=['x', 'y', 'z', 'w'])
    elif umap_3d:
        embedding = pd.DataFrame(embedding_array, columns=['x', 'y', 'z'])
    else:
        embedding = pd.DataFrame(embedding_array, columns=['x', 'y'])


    embedding['CountryCollection'] = data['CountryCollection']
    embedding['MainVariety'] = data['MainVariety'].fillna('Not available')
    embedding['MainVariety_Original'] = data['MainVariety_Original']
    embedding['InformantID'] = data['InformantID']
    embedding['Year'] = data['Year']
    embedding['Gender'] = data['Gender']
    embedding['RatioMainVariety'] = data['RatioMainVariety']
    embedding['YearsLivedInMainVariety'] = data['YearsLivedInMainVariety']
    embedding['Age'] = data['Age']
    for column in UMAP_LANGUAGE_COLUMNS:
        values = data[column].astype('string').str.strip()
        embedding[column] = values.mask(values.eq(''), pd.NA).fillna('Not available')


    # Assign an ascending number to each unique value of column "CountryCollection"
    #country_mapping = {country: idx for idx, country in enumerate(embedding['MainVariety'].unique())}
    #embedding['color_int'] = embedding['MainVariety'].map(country_mapping)
    
    # Create a color sequence for each unique CountryCollection
    #unique_countries = embedding['MainVariety'].unique()
    #color_sequence = px.colors.qualitative.Dark24[:len(unique_countries)]
    #color_sequence = px.colors.qualitative.Plotly[:len(unique_countries)]
    #color_map = {country: color_sequence[idx] for idx, country in enumerate(unique_countries)}
    #embedding['color'] = embedding['MainVariety'].map(color_map)
    #embedding['color'] = embedding['MainVariety'].apply(lambda variety: retrieve_data.get_color_for_variety(variety, type="grammar"))

    variety_to_color = retrieve_data.get_color_for_variety(type="grammar")

    # Apply the mapping efficiently, with fallback color for any unmapped varieties
    embedding['color'] = embedding['MainVariety'].map(lambda x: variety_to_color.get(x, variety_to_color.get('Other', '#c49c94')))
    
    if leiden:
        leiden_clusters = performLeidenClustering(filtered_data, n_neighbors=n_neighbours, resolution=leiden_resolution)
        embedding['leiden_cluster'] = leiden_clusters
        # Use Leiden clusters for symbols instead of varieties
        unique_clusters = sorted(set(leiden_clusters))
        symbol_sequence = symbols[:len(unique_clusters)]
        cluster_symbol_map = {cluster: symbol_sequence[idx] for idx, cluster in enumerate(unique_clusters)}
        embedding['symbol'] = embedding['leiden_cluster'].map(cluster_symbol_map)
    # Create subplots: main UMAP plot and confusion matrix
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('UMAP: Informant similarity with Leiden clusters', 'Confusion Matrix: Varieties vs Clusters'),
            specs=[[{"type": "scatter"}, {"type": "heatmap"}]]
        )
    elif umap_4d:
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Dimensions 1 & 2', 'Dimensions 3 & 4'),
            horizontal_spacing=0.06,
        )
    else:
        fig = go.Figure()
        


    # else:
    embedding['opacity'] = 0.8

    # Add density contour traces per variety (2D only)
    if not umap_3d:
        for c in sorted(embedding['MainVariety'].unique()):
            df_contour = embedding[embedding['MainVariety'] == c]
            if len(df_contour) < 3:
                continue

            is_ai_variety = isinstance(c, str) and c.startswith('AI-')
            variety_color = variety_to_color.get(c, '#c49c94')
            hex_c = variety_color.lstrip('#')
            r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
            color_transparent = f'rgba({r},{g},{b},0)'
            color_fill = f'rgba({r},{g},{b},{0.20 if is_ai_variety else 0.26})'
            contour_trace = go.Histogram2dContour(
                x=df_contour['x'],
                y=df_contour['y'],
                name=c + ' (density)',
                legendgroup=c,
                colorscale=[[0, color_transparent], [1, color_fill]],
                showscale=False,
                contours=dict(coloring='fill', showlines=True),
                line=dict(color=variety_color, width=1.3 if is_ai_variety else 1.15),
                ncontours=10,
                showlegend=False,
                hoverinfo='skip',
                visible=False,
                meta={'kde_contour': True},
            )
            if leiden:
                fig.add_trace(contour_trace, row=1, col=1)
            elif umap_4d:
                fig.add_trace(contour_trace, row=1, col=1)
                contour_trace_34 = go.Histogram2dContour(
                    x=df_contour['z'],
                    y=df_contour['w'],
                    name=c + ' (density 3&4)',
                    legendgroup=c,
                    colorscale=[[0, color_transparent], [1, color_fill]],
                    showscale=False,
                    contours=dict(coloring='fill', showlines=True),
                    line=dict(color=variety_color, width=1.3 if is_ai_variety else 1.15),
                    ncontours=10,
                    showlegend=False,
                    hoverinfo='skip',
                    visible=False,
                    meta={'kde_contour': True},
                )
                fig.add_trace(contour_trace_34, row=1, col=2)
            else:
                fig.add_trace(contour_trace)

            # Add an extra black dotted contour line for AI varieties to improve contrast.
            if is_ai_variety:
                contour_trace_dotted = go.Histogram2dContour(
                    x=df_contour['x'],
                    y=df_contour['y'],
                    name=c + ' (density dots)',
                    legendgroup=c,
                    showscale=False,
                    contours=dict(coloring='none', showlines=True),
                    line=dict(color='rgba(0,0,0,0.65)', width=1.1, dash='dot'),
                    ncontours=10,
                    showlegend=False,
                    hoverinfo='skip',
                    visible=False,
                    meta={'kde_contour': True},
                )
                if leiden:
                    fig.add_trace(contour_trace_dotted, row=1, col=1)
                elif umap_4d:
                    fig.add_trace(contour_trace_dotted, row=1, col=1)
                    contour_trace_dotted_34 = go.Histogram2dContour(
                        x=df_contour['z'],
                        y=df_contour['w'],
                        name=c + ' (density dots 3&4)',
                        legendgroup=c,
                        showscale=False,
                        contours=dict(coloring='none', showlines=True),
                        line=dict(color='rgba(0,0,0,0.65)', width=1.1, dash='dot'),
                        ncontours=10,
                        showlegend=False,
                        hoverinfo='skip',
                        visible=False,
                        meta={'kde_contour': True},
                    )
                    fig.add_trace(contour_trace_dotted_34, row=1, col=2)
                else:
                    fig.add_trace(contour_trace_dotted)

    # Add UMAP traces - sort varieties alphabetically for consistent legend order
    hover_columns = UMAP_HOVER_COLUMNS + (['leiden_cluster'] if leiden and not umap_3d else []) + UMAP_LANGUAGE_COLUMNS
    hover_labels = UMAP_HOVER_LABELS + (['Leiden Cluster'] if leiden and not umap_3d else []) + UMAP_LANGUAGE_LABELS
    hovertemplate = '<br>'.join(
        f'{label}: %{{customdata[{index}]}}' for index, label in enumerate(hover_labels)
    )
    for c in sorted(embedding['MainVariety'].unique()):
        df_color = embedding[embedding['MainVariety'] == c]
        is_ai_variety = isinstance(c, str) and c.startswith('AI-')
        marker_line_style = dict(
            color='rgba(30,30,30,0.35)' if is_ai_variety else 'rgba(0,0,0,0)',
            width=0.8 if is_ai_variety else 0
        )
        if umap_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=df_color['x'],
                    y=df_color['y'],
                    z=df_color['z'],
                    name=c,
                    legendgroup=c,
                    mode='markers',
                    text=df_color['InformantID'],
                    ids=df_color['InformantID'],
                    marker=dict(color=df_color['color'], size=3, opacity=0.8, line=marker_line_style),
                    showlegend=True,
                    customdata=df_color[hover_columns],
                    hovertemplate=hovertemplate,
                )
            )
        elif leiden:
            fig.add_trace(
                go.Scatter(
                    x=df_color['x'], 
                    y=df_color['y'],
                    name=c,
                    legendgroup=c,
                    mode='markers',
                    text=df_color['InformantID'],
                    ids=df_color['InformantID'],
                    marker=dict(color=df_color['color'], size=5, opacity=0.8, symbol=df_color['symbol'], line=marker_line_style), 
                    showlegend=True, 
                    customdata=df_color[hover_columns],
                    hovertemplate=hovertemplate, hoverinfo='text'
                ),
                row=1, col=1
            )
        elif umap_4d:
            _customdata = df_color[hover_columns]
            # Subplot 1: dimensions 1 & 2
            fig.add_trace(
                go.Scatter(
                    x=df_color['x'],
                    y=df_color['y'],
                    name=c,
                    legendgroup=c,
                    mode='markers',
                    text=df_color['InformantID'],
                    ids=df_color['InformantID'],
                    marker=dict(color=df_color['color'], size=5, opacity=0.8, symbol=0, line=marker_line_style),
                    showlegend=True,
                    customdata=_customdata,
                    hovertemplate=hovertemplate,
                    hoverinfo='text',
                ),
                row=1, col=1
            )
            # Subplot 2: dimensions 3 & 4
            fig.add_trace(
                go.Scatter(
                    x=df_color['z'],
                    y=df_color['w'],
                    name=c,
                    legendgroup=c,
                    mode='markers',
                    text=df_color['InformantID'],
                    ids=df_color['InformantID'],
                    marker=dict(color=df_color['color'], size=5, opacity=0.8, symbol=0, line=marker_line_style),
                    showlegend=False,
                    customdata=_customdata,
                    hovertemplate=hovertemplate,
                    hoverinfo='text',
                    meta={'subplot': 2},
                ),
                row=1, col=2
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=df_color['x'], 
                    y=df_color['y'],
                    name=c,
                    legendgroup=c,
                    mode='markers',
                    text=df_color['InformantID'],
                    ids=df_color['InformantID'],
                    marker=dict(color=df_color['color'], size=5, opacity=0.8, symbol=0, line=marker_line_style), 
                    showlegend=True, 
                    customdata=df_color[hover_columns],
                    hovertemplate=hovertemplate, hoverinfo='text'
                )
            )
    if leiden:
        # Create confusion matrix
        cm = pd.crosstab(embedding['MainVariety'], embedding['leiden_cluster'].astype(str))
        varieties = sorted(embedding['MainVariety'].unique())
        clusters = sorted(str(c) for c in unique_clusters)
        
        # Add confusion matrix heatmap
        fig.add_trace(
            go.Heatmap(
                z=cm,
                x=[f'Cluster {c}' for c in clusters],
                y=varieties,
                colorscale='Blues',
                showscale=True,
                hovertemplate='Variety: %{y}<br>Cluster: %{x}<br>Count: %{z}<extra></extra>'
            ),
            row=1, col=2
        )

    # if all markers of a trace have the same opacity, plotly sets opacity to a single value
    # when hiding data points via opacity, this needs to be a list of the same value for each data point
    if not umap_3d:
        for trace in fig.data:
            if hasattr(trace, 'marker'):
                marker = getattr(trace, 'marker', None)
                ids = getattr(trace, 'ids', None)
                if marker and hasattr(marker, 'opacity'):
                    opacity = marker.opacity
                    if isinstance(opacity, (int, float)) and ids is not None:
                        marker.opacity = [opacity] * len(ids)

    fig.update_layout(template="simple_white", meta={'neighbourhood_purity': purity_points})
    if umap_3d:
        fig.update_layout(
            scene=dict(
                xaxis_title="UMAP 1",
                yaxis_title="UMAP 2",
                zaxis_title="UMAP 3",
            )
        )
    elif umap_4d:
        fig.update_xaxes(title_text="UMAP Dimension 1", row=1, col=1)
        fig.update_yaxes(title_text="UMAP Dimension 2", row=1, col=1)
        fig.update_xaxes(title_text="UMAP Dimension 3", row=1, col=2)
        fig.update_yaxes(title_text="UMAP Dimension 4", row=1, col=2)
    elif leiden:
        fig.update_xaxes(title_text="UMAP Dimension 1", row=1, col=1)
        fig.update_yaxes(title_text="UMAP Dimension 2", scaleanchor="x", scaleratio=1, row=1, col=1)
    else:
        fig.update_xaxes(title_text="UMAP Dimension 1")
        fig.update_yaxes(
        title_text="UMAP Dimension 2",
        scaleanchor="x",
        scaleratio=1,
        )


    # Save the pristine plot and its diagnostics together.
    try:
        os.makedirs(preset_dir, exist_ok=True)
        with open(preset_path, "wb") as f:
            pickle.dump((fig, quality_metrics), f)
    except (OSError, pickle.PicklingError) as exc:
        logging.getLogger(__name__).warning("Cannot write UMAP preset %s: %s", preset_path, exc)

    return fig, quality_metrics

def computeDistanceMatrix(grammarData, GrammarItemsCols, distance_metric='cosine', standardize=False, **kwargs):
    """
    Compute distance matrix for grammar data using the same settings as UMAP
    
    Args:
        grammarData (pd.DataFrame): Grammar data
        GrammarItemsCols (list): List of grammar item columns
        distance_metric (str): Distance metric ['euclidean','manhattan','cosine']
        standardize (bool): Whether to apply row-wise Z-score standardization
        **kwargs: Additional parameters (items, informants, selected_informants)
    
    Returns:
        pd.DataFrame: Distance matrix with participant IDs as index and columns
    """
    from sklearn.metrics import pairwise_distances
    
    data = grammarData
    items = []
    selected_informants = []
    dataCols = GrammarItemsCols
    
    # Parse kwargs
    for key, value in kwargs.items():
        if key == 'items':
            items = value
        if key == 'informants':
            informants = value
            informants = informants['InformantID'].to_list()
        if key == 'selected_informants':
            selected_informants = value
    
    # Determine which informants to use
    if selected_informants and len(selected_informants) > 0:
        data = data.loc[data['InformantID'].isin(selected_informants)].reset_index()
    else:
        data = data.loc[data['InformantID'].isin(informants)].reset_index()
    
    # Filter items if specified
    if len(items) > 0:
        dataCols = [item for item in dataCols if item in items]
    
    filtered_data = data.loc[:, dataCols]

    filtered_data = apply_normalization(filtered_data, standardize)

    # Calculate distance matrix
    distance_matrix = pairwise_distances(filtered_data, metric=distance_metric)
    
    # Convert to dataframe with participant IDs as index and columns
    distance_df = pd.DataFrame(
        distance_matrix, 
        index=data['InformantID'], 
        columns=data['InformantID']
    )
    
    return distance_df

def computeKruskalWallisOrdering(items, data, datacols, groupcol, pairs=False):
    """
    Order grammar items by Kruskal-Wallis ε² effect size across groups.

    For each item, the Kruskal-Wallis H statistic is computed across group
    ratings and converted to epsilon-squared:

        ε² = H / (n − 1)

    where n is the total number of observations.  ε² ranges from 0 to 1 and
    represents the proportion of rank variance explained by group membership.
    It is rank-based (no metric assumption) and unaffected by correlations
    between items, making it well-suited for ordering ordinal survey data.

    Args:
        items (list): Item column names (used only for mode lookup).
        data (pd.DataFrame): Grammar data with InformantID and item columns.
        datacols (list): Column names of the items to test.
        groupcol (pd.DataFrame): DataFrame with 'ids' and 'group' columns.
        pairs (bool): Whether items are item pairs (determines mode column).

    Returns:
        pd.DataFrame: Columns: item, importance (ε²), mode — sorted descending.
    """
    from scipy.stats import kruskal

    merged = pd.merge(data, groupcol, left_on='InformantID', right_on='ids')
    group_labels = merged['group'].unique()

    results = []
    for col in datacols:
        group_arrays = [
            pd.to_numeric(merged.loc[merged['group'] == g, col], errors='coerce').dropna().values
            for g in group_labels
        ]
        # Need at least 2 groups with ≥2 observations each
        valid = [g for g in group_arrays if len(g) >= 2]
        if len(valid) < 2:
            results.append({'item': col, 'importance': 0.0})
            continue
        try:
            stat, _ = kruskal(*valid)
            n = sum(len(g) for g in valid)
            eps2 = stat / (n - 1) if n > 1 else 0.0
            eps2 = float(min(eps2, 1.0))
        except Exception:
            eps2 = 0.0
        results.append({'item': col, 'importance': eps2})

    feature_importances = (
        pd.DataFrame(results)
        .sort_values(by='importance', ascending=False)
        .reset_index(drop=True)
    )

    if not pairs:
        spoken = pd.DataFrame({'item': retrieve_data.getGrammarItemsCols("spoken"), 'mode': 'spoken'})
        written = pd.DataFrame({'item': retrieve_data.getGrammarItemsCols("written"), 'mode': 'written'})
        all_items = pd.concat([spoken, written], ignore_index=True)
        feature_importances = feature_importances.merge(all_items, on='item', how='left')
    else:
        feature_importances['mode'] = 'difference'

    return feature_importances


def getRFplot(data, importanceRatings, value_range=[0,5],pairs=False, split_by_variety=False, group_colors=None):
    importance_label = "Kruskal-Wallis ε²"
    if not pairs:
        Rating_map = {'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}
    else:
        Rating_map = {'-5': 'Written only', '-4':'-4', '-3':'-3', '-2':'-2', '-1':'-1', '0':'Neutral', '1':'1', '2':'2', '3':'3', '4':'4', '5':'Spoken only'}
    
    # Helper function to create hover template based on pairs mode
    def create_hover_template(pairs):
        hover_items = [
            'Item: %{customdata[0]}',
            'Group: %{customdata[1]}',
            'Avg rating: %{customdata[2]:.2f}',
            'Number of participants: %{customdata[3]}',
            'Sentence: %{customdata[4]}',
            'Item name: %{customdata[5]}',
            'Item group: %{customdata[6]}',
            'Ewave feature: %{customdata[7]}'
        ]
        # Only add "Twin item" for non-pairs mode
        if not pairs:
            hover_items.append('Twin item: %{customdata[8]}')
        return '<br>'.join(hover_items)
    
    df = data.copy()
    # Ensure required columns exist
    required_cols = {'item', 'mean', 'group', 'mode'}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in data: {missing_cols}")
    # Filter by mean range
    if not pairs:
        df = df.groupby('item', observed=True).filter(lambda x: x['mean'].between(value_range[0], value_range[1]).all()).reset_index(drop=True)
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=12)
        )
        fig.update_layout(template="simple_white")
        return fig
    if not pairs:
        meta = retrieve_data.getGrammarMeta()
    else:
        meta = retrieve_data.getGrammarMeta(type='item_pairs')
    # Merge meta info
    if not pairs:
        df = df.merge(meta, left_on="item", right_on="question_code", how="left")
    else:
        df = df.merge(meta, left_on="item", right_on="item_pair", how="left")
        # In pairs mode, rename question_code_written to also_in_item for consistency
        if 'question_code_written' in df.columns:
            df['also_in_item'] = df['question_code_written']

    # Rename columns if needed
    if 'item_y' in df.columns and 'item_x' in df.columns:
        df.rename(columns={'item_y':'sentence','item_x':'item'}, inplace=True)
    elif 'item' in df.columns and 'sentence' not in df.columns and 'feature' in df.columns:
        df['sentence'] = df['feature']
    # Always convert group to string for plotting
    df['group'] = df['group'].astype(str)
    # Merge importanceRatings if provided and not already present
    if importanceRatings is not None and 'importance' not in df.columns:
        if isinstance(importanceRatings, pd.DataFrame) and 'item' in importanceRatings.columns and 'importance' in importanceRatings.columns:
            df = df.merge(importanceRatings[['item', 'importance']], on='item', how='left')
        else:
            df['importance'] = 0
    elif 'importance' not in df.columns:
        df['importance'] = 0
    # Ensure error bar columns exist
    for col in ['upper_ci', 'lower_ci']:
        if col not in df.columns:
            df[col] = 0
    # Get color mapping for varieties if groups are main varieties
    variety_color_map = None
    known_varieties = get_ordered_varieties()
    if df['group'].isin(known_varieties).any():
        variety_color_map = retrieve_data.get_color_for_variety(type="grammar")
    if group_colors:
        # Colors taken over from the UMAP plot take precedence
        variety_color_map = group_colors
    
    # Check for split by variety mode
    if split_by_variety:
        # Get unique items and groups
        unique_items = sorted(df['item'].unique())
        unique_groups = sort_groups_for_plot(df['group'].unique(), groupby)
        
        # Create item-group position mapping
        item_positions = {}
        current_pos = 0
        
        for item in unique_items:
            item_positions[item] = {}
            for i, group in enumerate(unique_groups):
                item_positions[item][group] = current_pos + i * 0.8  # Space groups within each item
            current_pos += len(unique_groups) + 1  # Space between items
        
        # Create x-axis labels and tick positions
        x_labels = []
        x_positions = []
        
        for item in unique_items:
            for group in unique_groups:
                x_labels.append(f"{item} - {group}")
                x_positions.append(item_positions[item][group])
    
    # --- NEW: check if group contains "100" ---
    use_symbol_only = "100" in df['group'].unique()
    modes = df['mode'].unique()
    if len(modes) == 1:
        if not pairs:
            if split_by_variety:
                plot_groups = unique_groups  # Use the properly ordered groups for split by variety
            else:
                plot_groups = sorted(df['group'].unique())
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            if split_by_variety:
                # Plot with split by variety - each group gets its own x position per item
                for plot_group in plot_groups:
                    tempDF = df[df['group'] == plot_group]
                    color = None
                    if not use_symbol_only and variety_color_map:
                        color = variety_color_map.get(plot_group, None)
                    
                    # Calculate x positions for this group
                    x_vals = []
                    y_vals = []
                    upper_ci_vals = []
                    lower_ci_vals = []
                    custom_data_vals = []
                    
                    for _, row in tempDF.iterrows():
                        item = row['item']
                        if item in item_positions and plot_group in item_positions[item]:
                            x_vals.append(item_positions[item][plot_group])
                            y_vals.append(row['mean'])
                            upper_ci_vals.append(row['upper_ci'])
                            lower_ci_vals.append(row['lower_ci'])
                            
                            # Prepare custom data for hover
                            if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']):
                                custom_data_vals.append([row['item'], row['group'], row['mean'], row['count'], 
                                                       row.get('sentence', 'N/A'), row.get('variant_detail', 'N/A'), 
                                                       row.get('group_finegrained', 'N/A'), row.get('feature_ewave', 'N/A'), 
                                                       row.get('also_in_item', 'N/A')])
                    
                    if x_vals:  # Only add trace if there are data points
                        fig.add_trace(
                            go.Scatter(
                                x=x_vals,
                                y=y_vals,
                                name=plot_group,
                                mode="markers",
                                marker=dict(color=color) if color else None,
                                error_y=dict(
                                    type='data',
                                    symmetric=False,
                                    array=upper_ci_vals,
                                    arrayminus=lower_ci_vals
                                ),
                                customdata=custom_data_vals if custom_data_vals else None,
                                hovertemplate=create_hover_template(pairs) if custom_data_vals else None,
                                hoverinfo='text'
                            ), secondary_y=False
                        )
                
                # Update x-axis with custom labels and positions
                fig.update_layout(
                    xaxis=dict(
                        tickmode='array',
                        tickvals=x_positions,
                        ticktext=x_labels,
                        tickangle=45
                    )
                )
            else:
                # Original plotting logic for normal mode
                for plot_group in plot_groups:
                    tempDF = df[df['group'] == plot_group]
                    color = None
                    if not use_symbol_only and variety_color_map:
                        color = variety_color_map.get(plot_group, None)
                    # --- NEW: use symbol only if use_symbol_only is True ---
                    if use_symbol_only:
                        fig.add_trace(
                            go.Scatter(
                                x=tempDF['item'],
                                y=tempDF['mean'],
                                mode="markers",
                                marker=dict(
                                    symbol=int(plot_group),color="black"
                                ),
                                error_y=dict(
                                    type='data',
                                    symmetric=False,
                                    array=tempDF['upper_ci'],
                                    arrayminus=tempDF['lower_ci']
                                ),
                                customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                hovertemplate=create_hover_template(pairs) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                hoverinfo='text'
                            ), secondary_y=False
                        )
                    else:
                        if plot_group.isdigit():
                            fig.add_trace(
                                go.Scatter(
                                    x=tempDF['item'],
                                    y=tempDF['mean'],
                                    mode="markers",
                                    marker=dict(
                                        symbol=int(plot_group),
                                        color=color
                                    ),
                                    error_y=dict(
                                        type='data',
                                        symmetric=False,
                                        array=tempDF['upper_ci'],
                                        arrayminus=tempDF['lower_ci']
                                    ),
                                    customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                    hovertemplate=create_hover_template(pairs) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                    hoverinfo='text'
                                ), secondary_y=False
                            )
                        else:
                            fig.add_trace(
                                go.Scatter(
                                    x=tempDF['item'],
                                    y=tempDF['mean'],
                                    name=plot_group,
                                    mode="markers",
                                    marker=dict(color=color) if color else None,
                                    error_y=dict(
                                        type='data',
                                        symmetric=False,
                                        array=tempDF['upper_ci'],
                                        arrayminus=tempDF['lower_ci']
                                    ),
                                    customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                    hovertemplate=create_hover_template(pairs) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                    hoverinfo='text'
                                ), secondary_y=False
                            )
            
            # Add importance plot
            if not split_by_variety:
                # Original importance plot logic - sort by importance and update x-axis
                tempDF = df[['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
                fig.update_xaxes(categoryorder='array', categoryarray=tempDF['item'].to_list(), range=[-1,10])
                fig.add_trace(
                    go.Scatter(
                        y=tempDF['importance'],
                        x=tempDF['item'],
                        xaxis='x',
                        name=importance_label,
                        visible='legendonly',
                    ), secondary_y=True
                )
            else:
                # Importance plot for split-by-variety mode
                tempDF = df[['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
                
                # Calculate x positions for importance values (use middle position for each item)
                importance_x_vals = []
                importance_y_vals = []
                
                for _, row in tempDF.iterrows():
                    item = row['item']
                    if item in item_positions:
                        # Use the middle position of all groups for this item
                        group_positions = list(item_positions[item].values())
                        middle_pos = sum(group_positions) / len(group_positions)
                        importance_x_vals.append(middle_pos)
                        importance_y_vals.append(row['importance'])
                
                fig.add_trace(
                    go.Scatter(
                        y=importance_y_vals,
                        x=importance_x_vals,
                        name=importance_label,
                        mode="markers+lines",
                        line=dict(color="black", dash="dash"),
                        marker=dict(color="black", symbol="diamond"),
                        visible='legendonly',
                    ), secondary_y=True
                )
            
            fig.update_layout(height=400)
        else:
            plot_groups = sorted(df['group'].unique())
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            for plot_group in plot_groups:
                tempDF = df[df['group'] == plot_group]
                color = None
                if not use_symbol_only and variety_color_map:
                    color = variety_color_map.get(plot_group, None)
                # --- NEW: use symbol only if use_symbol_only is True ---
                if use_symbol_only:
                    fig.add_trace(
                        go.Scatter(
                            x=tempDF['item'],
                            y=tempDF['mean'],
                            mode="markers",
                            marker=dict(
                                symbol=int(plot_group),color="black"
                            ),
                            error_y=dict(
                                type='data',
                                symmetric=False,
                                array=tempDF['upper_ci'],
                                arrayminus=tempDF['lower_ci']
                            ),
                            customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                            hovertemplate='<br>'.join([
                                'Item: %{customdata[0]}',
                                'Group: %{customdata[1]}',
                                'Avg rating: %{customdata[2]}',
                        'Number of participants: %{customdata[3]}',
                                'Sentence: %{customdata[4]}',
                                'Item name: %{customdata[5]}',
                                'Item group: %{customdata[6]}',
                                'Ewave feature: %{customdata[7]}',
                                'Twin item: %{customdata[8]}'
                            ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                            hoverinfo='text'
                        ), secondary_y=False
                    )
                else: 
                    if plot_group.isdigit():
                        fig.add_trace(
                            go.Scatter(
                                x=tempDF['item'],
                                y=tempDF['mean'],
                                mode="markers",
                                marker=dict(
                                    symbol=int(plot_group),
                                    color=color
                                ),
                                error_y=dict(
                                    type='data',
                                    symmetric=False,
                                    array=tempDF['upper_ci'],
                                    arrayminus=tempDF['lower_ci']
                                ),
                                customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave',]] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                hovertemplate='<br>'.join([
                                    'Item: %{customdata[0]}',
                                    'Group: %{customdata[1]}',
                                    'Avg rating: %{customdata[2]}',
                        'Number of participants: %{customdata[3]}',
                                    'Sentence: %{customdata[4]}',
                                    'Item name: %{customdata[5]}',
                                    'Item group: %{customdata[6]}',
                                    'Ewave feature: %{customdata[7]}',
                                    'Twin item: %{customdata[8]}'
                                ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                                hoverinfo='text'
                            ), secondary_y=False
                        )
                    else:
                        fig.add_trace(
                            go.Scatter(
                                x=tempDF['item'],
                                y=tempDF['mean'],
                                name=plot_group,
                                mode="markers",
                                marker=dict(color=color) if color else None,
                                error_y=dict(
                                    type='data',
                                    symmetric=False,
                                    array=tempDF['upper_ci'],
                                    arrayminus=tempDF['lower_ci']
                                ),
                                customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                                hovertemplate='<br>'.join([
                                    'Item: %{customdata[0]}',
                                    'Group: %{customdata[1]}',
                                    'Avg rating: %{customdata[2]}',
                        'Number of participants: %{customdata[3]}',
                                    'Sentence: %{customdata[4]}',
                                    'Item name: %{customdata[5]}',
                                    'Item group: %{customdata[6]}',
                                    'Ewave feature: %{customdata[7]}',
                                    'Twin item: %{customdata[8]}'
                                ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                                hoverinfo='text'
                            ), secondary_y=False
                        )
            
            # Add importance plot
            if not split_by_variety:
                # Original importance plot logic - sort by importance and update x-axis
                tempDF = df[['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
                fig.update_xaxes(categoryorder='array', categoryarray=tempDF['item'].to_list(), range=[-1,10])
                fig.add_trace(
                    go.Scatter(
                        y=tempDF['importance'],
                        x=tempDF['item'],
                        xaxis='x',
                        name=importance_label,
                        visible='legendonly',
                        marker=dict(color="black"),
                    ), secondary_y=True
                )
            else:
                # Importance plot for split-by-variety mode
                tempDF = df[['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
                
                # Calculate x positions for importance values (use middle position for each item)
                importance_x_vals = []
                importance_y_vals = []
                
                for _, row in tempDF.iterrows():
                    item = row['item']
                    if item in item_positions:
                        # Use the middle position of all groups for this item
                        group_positions = list(item_positions[item].values())
                        middle_pos = sum(group_positions) / len(group_positions)
                        importance_x_vals.append(middle_pos)
                        importance_y_vals.append(row['importance'])
                
                fig.add_trace(
                    go.Scatter(
                        y=importance_y_vals,
                        x=importance_x_vals,
                        name=importance_label,
                        mode="markers+lines",
                        line=dict(color="black", dash="dash"),
                        marker=dict(color="black", symbol="diamond"),
                        visible='legendonly',
                    ), secondary_y=True
                )
            
            fig.update_layout(height=400)
    else:
        # Multi-mode section
        axisorder = []
        fig = make_subplots(rows=2,cols=1,specs=[[{"secondary_y": True}], [{"secondary_y": True}]])
        
        # Handle split by variety for multi-mode
        if split_by_variety:
            # Get unique items and groups for multi-mode
            unique_items = sorted(df['item'].unique())
            unique_groups = sort_groups_for_plot(df['group'].unique(), groupby)  # Use centralized ordering
            plot_groups = unique_groups  # Use properly ordered groups for multi-mode split by variety

            
            # Create item-group position mapping for multi-mode
            item_positions_multi = {}
            current_pos = 0
            
            for item in unique_items:
                item_positions_multi[item] = {}
                for i, group in enumerate(unique_groups):
                    item_positions_multi[item][group] = current_pos + i * 0.8  # Space groups within each item
                current_pos += len(unique_groups) + 1  # Space between items
            
            # Create x-axis labels and tick positions for multi-mode
            x_labels_multi = []
            x_positions_multi = []
            
            for item in unique_items:
                for group in unique_groups:
                    x_labels_multi.append(f"{item} - {group}")
                    x_positions_multi.append(item_positions_multi[item][group])
        
        for mode in modes:
            if mode == 'spoken':
                row=1
            else:
                row=2
            
            
            plot_groups = sorted(df['group'].unique(), reverse=True)

            if split_by_variety:
                # Split by variety logic for multi-mode
                for plot_group in plot_groups:
                    tempDF = df[((df['group'] == plot_group) & (df['mode'] == mode))].sort_values("importance",ascending=False)
                    
                    # Determine color for this group
                    color = None
                    if variety_color_map:
                        color = variety_color_map.get(plot_group, None)
                    
                    # Calculate x positions for this group in multi-mode
                    x_vals = []
                    y_vals = []
                    upper_ci_vals = []
                    lower_ci_vals = []
                    custom_data_vals = []
                    
                    for _, data_row in tempDF.iterrows():
                        item = data_row['item']
                        if item in item_positions_multi and plot_group in item_positions_multi[item]:
                            x_vals.append(item_positions_multi[item][plot_group])
                            y_vals.append(data_row['mean'])
                            upper_ci_vals.append(data_row['upper_ci'])
                            lower_ci_vals.append(data_row['lower_ci'])
                            custom_data_vals.append([data_row['item'], data_row['group'], data_row['mean'], data_row['count'], 
                                                   data_row.get('sentence', 'N/A'), data_row.get('variant_detail', 'N/A'), 
                                                   data_row.get('group_finegrained', 'N/A'), data_row.get('feature_ewave', 'N/A'), 
                                                   data_row.get('also_in_item', 'N/A')])
                    
                    if x_vals:  # Only add trace if there are data points
                        fig.add_trace(
                            go.Scatter(
                                x=x_vals,
                                y=y_vals,
                                name=f"{plot_group} ({mode})",
                                mode="markers",
                                marker=dict(color=color) if color else None,
                                error_y=dict(
                                    type='data',
                                    symmetric=False,
                                    array=upper_ci_vals,
                                    arrayminus=lower_ci_vals
                                ),
                                customdata=custom_data_vals if custom_data_vals else None,
                                hovertemplate='<br>'.join([
                                    'Item: %{customdata[0]}',
                                    'Group: %{customdata[1]}',
                                    'Avg rating: %{customdata[2]:.2f}',
                                    'Number of participants: %{customdata[3]}',
                                    'Sentence: %{customdata[4]}',
                                    'Item name: %{customdata[5]}',
                                    'Item group: %{customdata[6]}',
                                    'Ewave feature: %{customdata[7]}',
                                    'Twin item: %{customdata[8]}'
                                ]) if custom_data_vals else None,
                                hoverinfo='text'
                            ),row=row,col=1,secondary_y=False
                        )
                
                # Update x-axis with custom labels for this mode
                if row == 1:
                    fig.update_xaxes(
                        tickmode='array',
                        tickvals=x_positions_multi,
                        ticktext=x_labels_multi,
                        tickangle=45,
                        row=row, col=1
                    )
                else:
                    fig.update_xaxes(
                        tickmode='array',
                        tickvals=x_positions_multi,
                        ticktext=x_labels_multi,
                        tickangle=45,
                        row=row, col=1
                    )
            else:
                # Original multi-mode logic (non-split)

                for plot_group in plot_groups:
                    tempDF = df[((df['group'] == plot_group) & (df['mode'] == mode))].sort_values("importance",ascending=False)
                    
                    # Determine color for this group
                    color = None
                    if variety_color_map:
                        color = variety_color_map.get(plot_group, None)
                    if use_symbol_only:
                        fig.add_trace(
                        go.Scatter(
                            x=tempDF['item'],
                            y=tempDF['mean'],
                            name=f"{str(plot_group)} ({mode})",
                            mode="markers",
                            marker=dict(symbol=plot_group, color=color),
                            error_y=dict(
                                type='data',
                                symmetric=False,
                                array=tempDF['upper_ci'],
                                arrayminus=tempDF['lower_ci']
                                ),
                            customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']],
                            hovertemplate='<br>'.join([
                                'Item: %{customdata[0]}',
                                'Group: %{customdata[1]}',
                                'Avg rating: %{customdata[2]}',
                            'Number of participants: %{customdata[3]}',
                                'Sentence: %{customdata[4]}',
                                'Item name: %{customdata[5]}',
                                'Item group: %{customdata[6]}',
                                'Ewave feature: %{customdata[7]}',
                                'Twin item: %{customdata[8]}'
                        ]), hoverinfo='text'
                        ),row=row,col=1,secondary_y=False
                    )
                    else:
                        fig.add_trace(
                            go.Scatter(
                                x=tempDF['item'],
                                y=tempDF['mean'],
                                name=f"{plot_group} ({mode})",
                                mode="markers",
                                marker=dict(color=color) if color else None,
                                error_y=dict(
                                    type='data',
                                    symmetric=False,
                                    array=tempDF['upper_ci'],
                                    arrayminus=tempDF['lower_ci']
                                ),
                                customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']],
                                hovertemplate='<br>'.join([
                                    'Item: %{customdata[0]}',
                                    'Group: %{customdata[1]}',
                                    'Avg rating: %{customdata[2]}',
                                    'Number of participants: %{customdata[3]}',
                                    'Sentence: %{customdata[4]}',
                                    'Item name: %{customdata[5]}',
                                    'Item group: %{customdata[6]}',
                                    'Ewave feature: %{customdata[7]}',
                                    'Twin item: %{customdata[8]}'
                                ]), hoverinfo='text'
                    ),row=row,col=1,secondary_y=False
                )
            
            # Add importance plot for multi-mode
            tempDF=df[df['mode'] == mode][['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
            axisorder.append(tempDF)
            
            if not split_by_variety:
                fig.update_xaxes(categoryorder='array', categoryarray=tempDF['item'].to_list())
                fig.add_trace(
                    go.Scatter(
                        y=tempDF['importance'],
                        x=tempDF['item'],
                        name=f"{importance_label} ({mode})",
                        visible='legendonly',
                        marker=dict(color="black"),
                    ),row=row,col=1, secondary_y=True
                )
            else:
                # Importance plot for split-by-variety multi-mode
                importance_x_vals = []
                importance_y_vals = []
                
                for _, imp_row in tempDF.iterrows():
                    item = imp_row['item']
                    if item in item_positions_multi:
                        # Use the middle position of all groups for this item
                        group_positions = list(item_positions_multi[item].values())
                        middle_pos = sum(group_positions) / len(group_positions)
                        importance_x_vals.append(middle_pos)
                        importance_y_vals.append(imp_row['importance'])
                
                fig.add_trace(
                    go.Scatter(
                        y=importance_y_vals,
                        x=importance_x_vals,
                        name=f"{importance_label} ({mode})",
                        mode="markers+lines",
                        line=dict(color="black", dash="dash"),
                        marker=dict(color="black", symbol="diamond"),
                        visible='legendonly',
                    ),row=row,col=1, secondary_y=True
                )
        
        axisorder = pd.concat(axisorder)
        axisorder.loc[:,'row'] = 1
        axisorder.loc[axisorder['mode']=='written','row'] = 2
        axisorder.sort_values(by=['row','importance'],inplace=True,ascending=[True,False])
        axisorder.reset_index(inplace=True)
        
        if not split_by_variety:
            fig['layout']['xaxis1']['categoryarray'] = tuple(axisorder.loc[axisorder['mode']=='spoken','item'].to_list())
            fig['layout']['xaxis2']['categoryarray'] = tuple(axisorder.loc[axisorder['mode']=='written','item'].to_list())
            fig.update_layout(
                height=800,
                xaxis1=dict(range=[-0.5,10]),xaxis2=dict(range=[-0.5,10])
            )
        else:
            # For split-by-variety, keep the custom tick positions and labels
            fig.update_layout(height=800)

    # Customize layout
    fig.update_layout(
        xaxis_title='Grammatical item',
        yaxis_title='Rating (average + 95% CI)',
        template='simple_white')
    
    if not pairs:
        if value_range[1] > 5:
            # Perceptual scale active
            fig.update_yaxes(
                title_text="Average rating (perceptual %)",
                secondary_y=False,
                fixedrange=True,
                tickvals=PERCEPTUAL_SCALE_TICKS,
                ticktext=PERCEPTUAL_SCALE_LABELS,
                range=PERCEPTUAL_SCALE_RANGE,
            )
        else:
            fig.update_yaxes(
                title_text="Average rating",
                secondary_y=False,
                fixedrange=True,
                tickvals=[0, 1, 2, 3, 4, 5],
                ticktext=[Rating_map[str(i)] for i in range(6)],
                range=[0, 5.1]
            )
    else:
        fig.update_yaxes(
            title_text="Average difference in ratings",
            secondary_y=False,
            fixedrange=True,
            tickvals=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
            ticktext=[Rating_map[str(i)] for i in range(-5, 6)],
            range=[-5.5, 5.5]
        )
    return fig


def getAuxiliaryTable(Informants,participants):
    data = Informants.copy(deep=True)
    if len(participants) == 0:
        return dash_table.DataTable()

    columns = ['InformantID','MainVariety','MainVariety_Original','AdditionalVarieties','Age','Gender','Nationality','EthnicSelfID','CountryID','LanguageHome','YearsLivedInMainVariety','RatioMainVariety','CountryCollection','Year','LanguageMother','LanguageFather','Qualifications','Occupation','OccupMother','OccupFather','OccupPartner','QualiMother','QualiFather','QualiPartner','YearsLivedOutside','YearsLivedInside','YearsLivedOtherEnglish']
    data = data.loc[data['InformantID'].isin(participants),columns].reset_index()


    table = dag.AgGrid(
        id="umap-selection-table",
        rowData=data.to_dict("records"),
        columnDefs=[
            {"field": col, 
             "filter": "agTextColumnFilter", 
             "sortable": True,
             "resizable": True,
             "minWidth": 100,
             "flex": 1} 
            for col in data.columns
        ],
        defaultColDef={
            "filter": "agTextColumnFilter",
            "sortable": True,
            "resizable": True,
            "minWidth": 100,
            "flex": 1
        },
        className="ag-theme-quartz compact",
        columnSize="autoSize",
        style={"height": "400px"},
        dashGridOptions={
            "suppressMenuHide": True,
            "animateRows": True,
            "enableRangeSelection": True,
            "pagination": True,
            "paginationPageSize": 15,
            "headerHeight": 30
        }
    )       

    # distribution of age and gender
    return table

def getMetaTable(data, pairs=False, preset_data=None):
    # style for surrounding div
    style = {"height": "calc(-180px + 100vh)", "display": "flex", "flex-direction": "column"}
    if pairs:
        # For item pairs, filter to only show items with twins and format appropriately
        # Filter out rows without a twin item (question_code_written should not be empty)
        data = data[data['question_code_written'].notna() & (data['question_code_written'] != '')].copy()
        
        # Create combined item code column (e.g., "A1 - G21")
        data['combined_item_code'] = data['question_code'] + ' - ' + data['question_code_written']
        
        # Column mapping for pairs
        column_mapping = {
            'combined_item_code': 'Item Code',
            'group_finegrained': 'Group',
            'feature_ewave': 'eWAVE',
            'feature_ewave_id': 'eWAVE ID',
            'item': 'Item',
            'group_ewave': 'eWAVE Area',
            'feature': 'Feature',
            'section': 'Section'
        }
        
        # Select and reorder columns - Item Code, Group, eWAVE, Item first
        selected_columns = ['combined_item_code', 'group_finegrained', 'feature_ewave', 'feature_ewave_id', 'item', 'group_ewave', 'feature', 'section']
        data = data[selected_columns].copy()
        
        # Rename columns
        data = data.rename(columns=column_mapping)
    else:
        # Original behavior for non-pairs mode
        # Select only specific columns in the desired order and rename them
        column_mapping = {
            'question_code': 'Item Code',
            'group_finegrained': 'Group',
            'feature_ewave': 'eWAVE',
            'feature_ewave_id': 'eWAVE ID',
            'item': 'Item',
            'group_ewave': 'eWAVE Area',
            'feature': 'Feature',
            'section': 'Section'
        }
        
        # Select and reorder columns - Item Code, Group, eWAVE, Item first
        selected_columns = ['question_code', 'group_finegrained', 'feature_ewave', 'feature_ewave_id', 'item', 'group_ewave', 'feature', 'section']
        data = data[selected_columns].copy()
        
        # Rename columns
        data = data.rename(columns=column_mapping)
    
    # Add button and helper text for table features
    controls = dmc.Stack([
        dmc.Group([
            dmc.TextInput(
                id="grammar-items-quick-filter",
                placeholder="Quick search across all columns...",
                leftSection=DashIconify(icon="tabler:search", width=14),
                style={"width": "300px", "minWidth": "220px", "flex": "1 1 240px"},
                size="xs"
            ),
            dmc.Button(
                "Show selected",
                id="filter-grammar-items-table",
                size="xs",
                variant="light",
                color="blue",
                style={"minWidth": "140px"},
                leftSection=DashIconify(icon="tabler:filter", width=14),
            ),
            dmc.Button(
                "Clear filters",
                id="show-all-grammar-items-table",
                size="xs",
                variant="light",
                color="gray",
                style={"minWidth": "120px"},
                leftSection=DashIconify(icon="tabler:filter-off", width=14),
            ),
            dmc.Button(
                "Download table",
                id="download-grammar-items-table-button",
                size="xs",
                variant="light",
                color="blue",
                style={"minWidth": "140px"},
                leftSection=DashIconify(icon="tabler:download", width=14),
            ),
            dmc.Button(
                "Select rows",
                id="select-rows-in-tree-button",
                size="xs",
                variant="filled",
                color="green",
                style={"minWidth": "140px"},
                leftSection=DashIconify(icon="tabler:check", width=14),
            ),
            dmc.Button(
                "Deselect rows",
                id="deselect-rows-in-tree-button",
                size="xs",
                variant="filled",
                color="red",
                style={"minWidth": "140px"},
                leftSection=DashIconify(icon="tabler:x", width=14),
            ),
        ], gap="xs", wrap="wrap", style={"rowGap": 6}),
        dmc.MultiSelect(
            id="grammar-items-preset-filter",
            label="Filter by Preset",
            placeholder="Select presets to filter table...",
            data=preset_data if preset_data else [],
            searchable=True,
            clearable=True,
            size="xs",
            maxDropdownHeight=300,
            style={"width": "100%"}
        ),
    ], gap="xs", mb=10, style={"backgroundColor": "#f8f9fa", "padding": "8px", "borderRadius": "4px", "border": "1px solid #e9ecef"})
    
    # Define which columns should have category filters (set filter) vs text filters
    category_columns = ['Group', 'eWAVE', 'eWAVE Area', 'eWAVE ID', 'Feature']
    
    # Define column widths and flex for better initial sizing
    column_config = {
        'Group': {'minWidth': 180, 'flex': 1},
        'eWAVE': {'minWidth': 120, 'flex': 1},
        'eWAVE Area': {'minWidth': 150, 'flex': 1},
        'eWAVE ID': {'minWidth': 100, 'flex': 0.5},
        'Item': {'minWidth': 400, 'flex': 3},  # Longest content
        'Item Code': {'minWidth': 100, 'flex': 0.5},
        'Feature': {'minWidth': 200, 'flex': 2},
        'Section': {'minWidth': 100, 'flex': 0.5}
    }
    
    table = dag.AgGrid(
                    id="grammar-items-table",
                    rowData=data.to_dict("records"),
                    columnDefs=[
                        {
                            "field": col, 
                            "headerName": col,
                            "filter": "agSetColumnFilter" if col in category_columns else "agTextColumnFilter",
                            "sortable": True,
                            "resizable": True,
                            "minWidth": column_config.get(col, {}).get('minWidth', 100),
                            "flex": column_config.get(col, {}).get('flex', 1),
                            "cellStyle": {"textAlign": "left"},
                            "headerTooltip": f"Click to sort by {col}. Use filter below to search.",
                            "filterParams": {
                                "buttons": ["reset", "apply"],
                                "closeOnApply": True
                            } if col in category_columns else {}
                        } 
                        for col in data.columns
                    ],
                    defaultColDef={
                        "filter": "agTextColumnFilter",
                        "sortable": True,
                        "resizable": True,
                        "headerTooltip": "Click header to sort, drag borders to resize, use filter below to search"
                    },
                    className="ag-theme-quartz compact",
                    columnSize="sizeToFit",
                    style={"flex": "1"},
                    dashGridOptions={
                        "suppressMenuHide": True,
                        "animateRows": True,
                        "enableRangeSelection": True,
                        "pagination": True,
                        "paginationPageSize": 50,
                        "headerHeight": 30,
                        "suppressColumnVirtualisation": True,
                        "enableBrowserTooltips": True,
                        "tooltipShowDelay": 500,
                        "wrapHeaderText": True,
                        "rowSelection": {
                            "mode": "multiRow",
                            "checkboxes": False,
                            "headerCheckbox": False,
                            "enableClickSelection": True
                        }
                    }
                    )
    
    # Return both controls and table
    return html.Div([controls, table], style=style)

def get_balanced_informants(informants, groupby):
    """Apply balanced random sampling for variety types if needed"""
    if groupby != "vtype_balanced":
        return informants
    
    import numpy as np
    np.random.seed(42)  # For reproducible results
    
    # Get informant data to determine varieties
    informant_data = retrieve_data.getInformantDataGrammar(imputed=True)
    informant_data = informant_data[informant_data['InformantID'].isin(informants)]
    
    # Use Variety_Type column from database to classify informants
    # Filter out unknown varieties (None, UNCLEAR)
    informant_data = informant_data[informant_data['Variety_Type'].notna()]
    informant_data = informant_data[~informant_data['Variety_Type'].isin(['UNCLEAR'])]
    
    # Apply balanced sampling within each variety type (including AI types)
    balanced_informants = []
    
    for vtype in ["ENL", "ESL", "EFL"]:
        # Find all varieties with this type or AI version of this type
        type_mask = informant_data['Variety_Type'].isin([vtype, f"AI-{vtype}"])
        varieties_present = informant_data.loc[type_mask, 'MainVariety'].unique()
        
        if len(varieties_present) > 0:
            # Find minimum sample size across varieties in this type
            min_variety_size = min([
                informant_data[(informant_data['MainVariety'] == variety) & type_mask]['InformantID'].nunique()
                for variety in varieties_present
            ])
            
            # Sample equally from each variety within this type
            for variety in varieties_present:
                variety_informants = informant_data[(informant_data['MainVariety'] == variety) & type_mask]['InformantID'].unique()
                if len(variety_informants) >= min_variety_size:
                    sampled_informants = np.random.choice(
                        variety_informants, 
                        size=min_variety_size, 
                        replace=False
                    )
                    balanced_informants.extend(sampled_informants)
    
    return balanced_informants

def create_dodged_item_plot(df, meandf, groupby, variety_color_map, pairs, use_perceptual_scale, twins=False):
    """Plot item means at deterministic group offsets, optionally joining twins."""
    from pages.data.group_colors import VTYPE_DEFAULTS

    df = df.dropna(subset=['mean'])
    if df.empty:
        return getEmptyPlot("No ratings are available for the selected items and groups.")

    ordered_items = meandf['item'].tolist()
    metadata = df.drop_duplicates('item').set_index('item')
    positions, labels = {}, []
    for item in ordered_items:
        if item not in metadata.index or item in positions:
            continue
        row = metadata.loc[item]
        twin = row.get('also_in_item')
        if twins and pd.notna(twin) and twin in metadata.index and twin not in positions and twin != item:
            twin_row = metadata.loc[twin]
            if str(row.get('section', '')).lower() == 'spoken':
                spoken, written = item, twin
            else:
                spoken, written = twin, item
            label = f"{spoken} - {written}"
            positions[twin] = len(labels)
        else:
            label = str(item)
            if not twins and not pairs:
                section = str(row.get('section', ''))
                if pd.notna(twin) and twin:
                    codes = f"{item}-{twin}" if section.lower() == 'spoken' else f"{twin}-{item}"
                    label = f"{codes}: {section.capitalize()}"
                else:
                    label = f"{item}: {section.capitalize()}"
        positions[item] = len(labels)
        labels.append(label)

    groups = sort_groups_for_plot(df['group'].unique(), groupby)
    offsets = np.linspace(-0.3, 0.3, len(groups)) if len(groups) > 1 else [0]
    fig = go.Figure()
    for index, (group, offset) in enumerate(zip(groups, offsets)):
        subset = df[df['group'] == group]
        color = (variety_color_map or {}).get(group)
        if not color and groupby in ('vtype', 'vtype_balanced'):
            color = VTYPE_DEFAULTS.get(str(group).removeprefix('AI-'))
        color = color or px.colors.qualitative.Plotly[index % len(px.colors.qualitative.Plotly)]
        if twins:
            xs, ys, texts, customdata = [], [], [], []
            text_positions = []
            segments = {'solid': ([], []), 'dash': ([], [])}
            grouped_rows = {position: rows for position, rows in subset.groupby(
                subset['item'].map(positions), observed=True
            )}
            for position in range(len(labels)):
                if position not in grouped_rows:
                    continue
                rows = grouped_rows[position]
                rows = rows.sort_values('section', ascending=False)
                coincident = len(rows) == 2 and rows['mean'].iloc[0] == rows['mean'].iloc[1]
                if len(rows) == 2 and not coincident:
                    written, spoken = rows.iloc[0], rows.iloc[1]
                    style = 'dash' if spoken['mean'] < written['mean'] else 'solid'
                    segment_x, segment_y = segments[style]
                    segment_x.extend([written['mean'], spoken['mean'], None])
                    segment_y.extend([position + offset, position + offset, None])
                for _, row in rows.iterrows():
                    xs.append(row['mean'])
                    ys.append(position + offset)
                    texts.append('s' if str(row['section']).lower() == 'spoken' else 'w')
                    text_positions.append(
                        ('top center' if texts[-1] == 's' else 'bottom center') if coincident else 'middle center'
                    )
                    customdata.append([row['item'], row['group'], row['count'], row['section'], row.get('sentence', '')])
                    xs.append(None)
                    ys.append(None)
                    texts.append(None)
                    text_positions.append('middle center')
                    customdata.append(None)
            for style, (segment_x, segment_y) in segments.items():
                if segment_x:
                    fig.add_trace(go.Scatter(
                        x=segment_x, y=segment_y, name=str(group), legendgroup=str(group),
                        showlegend=False, mode='lines', hoverinfo='skip',
                        line=dict(color=color, width=1.5, dash=style),
                    ))
            fig.add_trace(go.Scatter(
                x=xs, y=ys, text=texts, customdata=customdata, name=str(group), legendgroup=str(group),
                mode='lines+text', line=dict(color=color, width=1.5),
                textfont=dict(color=color, size=14), textposition=text_positions,
                hovertemplate=('Item: %{customdata[0]}<br>Group: %{customdata[1]}'
                               '<br>Mode: %{customdata[3]}<br>Avg rating: %{x:.2f}'
                               '<br>Number of participants: %{customdata[2]}'
                               '<br>Sentence: %{customdata[4]}<extra></extra>'),
            ))
        else:
            custom_columns = ['item', 'group', 'count', 'sentence']
            hover = ['Item: %{customdata[0]}', 'Group: %{customdata[1]}',
                     'Average: %{x:.2f}', 'Number of participants: %{customdata[2]}',
                     'Sentence: %{customdata[3]}']
            for column, name in [('variant_detail', 'Item name'), ('group_finegrained', 'Item group'),
                                 ('feature_ewave', 'Ewave feature'), ('also_in_item', 'Twin item')]:
                if column in subset.columns:
                    hover.append(f'{name}: %{{customdata[{len(custom_columns)}]}}')
                    custom_columns.append(column)
            fig.add_trace(go.Scatter(
                x=subset['mean'], y=[positions[item] + offset for item in subset['item']],
                name=str(group), mode='markers', marker=dict(color=color),
                error_x=dict(type='data', symmetric=False, array=subset['upper_ci'],
                             arrayminus=subset['lower_ci']),
                customdata=subset[custom_columns],
                hovertemplate='<br>'.join(hover) + '<extra></extra>',
            ))

    if pairs:
        ticks = list(range(-5, 6))
        ticktext = ['Written', '-4', '-3', '-2', '-1', 'Neutral', '1', '2', '3', '4', 'Spoken']
        x_range = [-5.5, 5.5]
        title = 'Average difference in rating (spoken - written) + 95% CI'
    elif use_perceptual_scale:
        ticks, ticktext, x_range = PERCEPTUAL_SCALE_TICKS, PERCEPTUAL_SCALE_LABELS, PERCEPTUAL_SCALE_RANGE
        title = 'Average rating (%)' + ('' if twins else ' + 95% CI')
    else:
        ticks = list(range(6))
        ticktext = ['No-one', 'Few', 'Some', 'Many', 'Most', 'Everyone']
        x_range = [-0.2, 5.2]
        title = 'Average rating' + ('' if twins else ' + 95% CI')
    fig.update_layout(
        template='simple_white', height=max(400, len(labels) * max(30, 18 * len(groups))),
        xaxis=dict(title=title, range=x_range, tickvals=ticks, ticktext=ticktext, fixedrange=True),
        xaxis2=dict(range=x_range, tickvals=ticks, ticktext=ticktext, fixedrange=True,
                    overlaying='x', side='top', showgrid=False),
        yaxis=dict(title='Grammatical item', tickmode='array', tickvals=list(range(len(labels))),
                   ticktext=labels),
    )
    if pairs:
        fig.add_vline(x=0, line_width=1, line_dash='dash', line_color='gray', opacity=0.7)
    return fig


def getItemPlot(informants,items,sortby="mean",mean_cutoff_range=[0,5],groupby="variety",pairs=False,use_imputed=False,plot_mode="normal",split_by_variety=False,regional_mapping=False,include_ai=False,use_perceptual_scale=False,ci_method="normal"):
    # groupby: group by column in the data, possible Values: "variety","vtype","vtype_balanced","gender"
    # sortby: column to sort by, . "mean", "sd","alpha"
    #if True:
    #    return go.Figure()
    # to do

    # When perceptual scale is active the mean_cutoff_range needs to cover 0-100
    if use_perceptual_scale and not pairs:
        mean_cutoff_range = [0, 100]

    # Apply balanced sampling if needed
    balanced_informants = get_balanced_informants(informants, groupby)

    if sortby == "twin_difference" and (plot_mode != "twin_means" or pairs):
        return getEmptyPlot("Sorting by spoken-written difference requires the written-spoken comparison.")

    sort_pairs = {}
    data_items = list(items)
    if sortby == "twin_difference":
        sort_meta = retrieve_data.getGrammarMeta().set_index('question_code')
        for item in items:
            if item not in sort_meta.index:
                continue
            row = sort_meta.loc[item]
            twin = row['also_in_item']
            if pd.isna(twin) or not twin or twin not in sort_meta.index:
                continue
            if str(row['section']).lower() == 'spoken':
                spoken, written = item, twin
            else:
                spoken, written = twin, item
            sort_pairs[item] = (spoken, written)
            if twin not in data_items:
                data_items.append(twin)

    Rating_map={'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}
    df = retrieve_data.getGrammarData(imputed=use_imputed, items=data_items, participants=balanced_informants,pairs=pairs,regional_mapping=regional_mapping,include_ai=include_ai)

    # Convert ratings to perceptual scale if requested (only for raw 0-5 ratings, not item differences)
    if use_perceptual_scale and not pairs:
        df = apply_perceptual_scale(df, data_items)
    #df = df.groupby('item').filter(lambda x: x['mean'].between(value_range[0], value_range[1]).all()).reset_index()
    
    if df.empty:
        fig = getEmptyPlot()
        return fig
    
    if not pairs:
        meta = retrieve_data.getGrammarMeta()
        metaCols = meta.columns
    else:
        meta = retrieve_data.getGrammarMeta(type='item_pairs')
        metaCols = meta.columns.to_list()


    if groupby == "variety":
        df['group'] = df['MainVariety']
        # Get color mapping for varieties
        variety_color_map = retrieve_data.get_color_for_variety(type="grammar")
    elif groupby == "vtype" or groupby == "vtype_balanced":
        # Use Variety_Type column from database
        df['group'] = df['Variety_Type'].fillna("Other")
        df = df[~df['group'].isin(["Other", "UNCLEAR"])]  # filter out unknown types
        variety_color_map = None
    elif groupby == "gender":
        df['group'] = df['Gender']
        variety_color_map = None

    if sortby == "twin_difference":
        rating_columns = list(dict.fromkeys(code for pair in sort_pairs.values() for code in pair))
        if rating_columns:
            ratings = df[rating_columns].apply(pd.to_numeric, errors='coerce')
            group_means = ratings.groupby(df['group']).mean()
            differences = {
                item: (group_means[spoken] - group_means[written]).mean()
                for item, (spoken, written) in sort_pairs.items()
            }
        else:
            differences = {}
    
    # to do: melt df, CI calculate, based on group and item
    infoCols = retrieve_data.getInformantDataGrammar(imputed=True).columns.to_list()
    # remove InformantID from the list of columns to melt
    infoCols.remove('InformantID')
    infoCols.append('group')
    df = df.melt(id_vars=infoCols,value_vars=items,var_name='item')

    # convert value to integer

    df['value'] = pd.to_numeric(df['value'], errors='coerce')

    # Define modes early for use in sorting logic
    df['mode'] = df['section'].str.lower() if 'section' in df.columns else pd.Series(['single'] * len(df))
    modes = df['mode'].unique()

    meanplf = pl.from_pandas(df)
    meanplf = meanplf.group_by(['item']).agg(
        pl.mean('value').alias('mean'),
        pl.std('value').alias('std')
    )
    meandf = meanplf.to_pandas()
    if sortby == "twin_difference":
        meandf['twin_difference'] = meandf['item'].map(differences)

    # Pre-compute IQR and KW ε² per item for sort options
    if sortby in ('iqr', 'kw'):
        from scipy.stats import kruskal as _kruskal
        iqr_vals, kw_vals = [], []
        for _item in meandf['item']:
            _vals = df[df['item'] == _item]['value'].dropna()
            iqr_vals.append(float(_vals.quantile(0.75) - _vals.quantile(0.25)) if len(_vals) >= 4 else 0.0)
            if sortby == 'kw':
                _groups = [g['value'].dropna().values for _, g in df[df['item'] == _item].groupby('group')]
                _groups = [g for g in _groups if len(g) >= 1]
                try:
                    _H, _ = _kruskal(*_groups) if len(_groups) >= 2 else (0.0, 1.0)
                    _n = len(_vals)
                    kw_vals.append(_H / (_n - 1) if _n > 1 else 0.0)
                except Exception:
                    kw_vals.append(0.0)
        meandf['iqr'] = iqr_vals
        if sortby == 'kw':
            meandf['kw'] = kw_vals
    if sortby == "twin_difference":
        meandf = meandf.sort_values(
            by=['twin_difference', 'item'], ascending=True, na_position='first', ignore_index=True
        )
    elif (len(modes) > 1 or len(modes) == 1) and not pairs:
        # Create twin item pairs
        meta = retrieve_data.getGrammarMeta()
        item_twins = {}
        
        for item in meandf['item']:
            if item in meta['question_code'].values:
                twin_item = meta[meta['question_code'] == item]['also_in_item'].iloc[0]
                if pd.notna(twin_item) and twin_item != '' and twin_item in meandf['item'].values:
                    item_twins[item] = twin_item
        
        # Calculate combined statistics for twin pairs (for sorting purposes)
        if item_twins and (sortby == "mean" or sortby == "sd"):
            combined_stats = []
            processed_items = set()
            
            for item in meandf['item']:
                if item in processed_items:
                    continue
                    
                if item in item_twins:
                    twin = item_twins[item]
                    if twin in meandf['item'].values:
                        # Calculate combined statistics for the pair
                        item1_data = df[df['item'] == item]['value'].dropna()
                        item2_data = df[df['item'] == twin]['value'].dropna()
                        combined_data = pd.concat([item1_data, item2_data])
                        
                        combined_mean = combined_data.mean()
                        combined_std = combined_data.std()
                        
                        # Create representative entry (use first item as key)
                        pair_key = min(item, twin)  # Use consistent ordering
                        combined_stats.append({
                            'item': pair_key,
                            'mean': combined_mean,
                            'std': combined_std,
                            'is_pair': True,
                            'twin_item': max(item, twin)
                        })
                        processed_items.add(item)
                        processed_items.add(twin)
                    else:
                        # Twin not available, treat as standalone
                        item_stats = meandf[meandf['item'] == item].iloc[0]
                        combined_stats.append({
                            'item': item,
                            'mean': item_stats['mean'],
                            'std': item_stats['std'],
                            'is_pair': False,
                            'twin_item': None
                        })
                        processed_items.add(item)
                else:
                    # Standalone item
                    item_stats = meandf[meandf['item'] == item].iloc[0]
                    combined_stats.append({
                        'item': item,
                        'mean': item_stats['mean'],
                        'std': item_stats['std'],
                        'is_pair': False,
                        'twin_item': None
                    })
                    processed_items.add(item)
            
            # Create new sorting DataFrame
            sort_df = pd.DataFrame(combined_stats)
            
            # Sort based on combined statistics
            if sortby == "sd":
                sort_df = sort_df.sort_values(by="std", ascending=False, ignore_index=True)
            else:  # sortby == "mean"
                sort_df = sort_df.sort_values(by="mean", ascending=True, ignore_index=True)
            
            # Create ordered item list for display
            ordered_items = []
            for _, row in sort_df.iterrows():
                ordered_items.append(row['item'])
                if row['is_pair'] and row['twin_item']:
                    ordered_items.append(row['twin_item'])
            
            # Reorder meandf based on this ordering
            meandf['sort_order'] = meandf['item'].apply(lambda x: ordered_items.index(x) if x in ordered_items else 999)
            meandf = meandf.sort_values(by='sort_order').drop(columns='sort_order').reset_index(drop=True)
        else:
            # Regular sorting for single mode or alpha sorting
            if sortby == "alpha":
                # Use natural sorting for item labels like A1, A2, ..., A10, A11, etc.
                import re
                def natural_key(s):
                    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]
                meandf['item_sort'] = meandf['item'].apply(natural_key)
                meandf = meandf.sort_values(by='item_sort', ascending=False).drop(columns='item_sort').reset_index(drop=True)
            elif sortby == "sd":
                meandf = meandf.sort_values(by="std", ascending=False, ignore_index=True)
            elif sortby in ('iqr', 'kw') and sortby in meandf.columns:
                meandf = meandf.sort_values(by=sortby, ascending=False, ignore_index=True)
            else:
                meandf = meandf.sort_values(by=sortby, ascending=True, ignore_index=True)
    else:
        # Regular sorting for single mode or pairs
        if sortby == "alpha":
            # Use natural sorting for item labels like A1, A2, ..., A10, A11, etc.
            import re
            def natural_key(s):
                return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]
            meandf['item_sort'] = meandf['item'].apply(natural_key)
            meandf = meandf.sort_values(by='item_sort', ascending=False).drop(columns='item_sort').reset_index(drop=True)
        elif sortby == "sd":
            meandf = meandf.sort_values(by="std", ascending=False, ignore_index=True)
        elif sortby in ('iqr', 'kw') and sortby in meandf.columns:
            meandf = meandf.sort_values(by=sortby, ascending=False, ignore_index=True)
        else:
            meandf = meandf.sort_values(by=sortby, ascending=True, ignore_index=True)
    
    # filter by mean cutoff range
    if not pairs:
        meandf = meandf[meandf['mean'].between(mean_cutoff_range[0], mean_cutoff_range[1])].reset_index()
    if meandf.empty:
        fig = getEmptyPlot(msg="No data points remained after applying the filter. Please check the selected cutoff range.")
        return fig

    # filter df by what is left in meandf
    df = df[df['item'].isin(meandf['item'])].reset_index()

    # using polars here for CI calculation, pandas groupby is insanely slow?
    plf = pl.from_pandas(df)
    plf = plf.group_by(['group','item']).agg(
        pl.count('value').alias('count'),
        pl.mean('value').alias('mean'),
        pl.std('value').alias('std')
    )
    # Calculate 95% confidence intervals
    plf = plf.with_columns((pl.lit(1.96) * (plf['std'] / pl.col('count').sqrt())).alias('ci_margin'))
    # Clip CI bounds based on mode: [-5, 5] for pairs (item differences), [0, 5] for regular ratings, [0, 100] for perceptual scale
    if pairs:
        plf = plf.with_columns((plf['mean'] - plf['ci_margin']).clip(-5, None).alias('lower_ci_abs'))
        plf = plf.with_columns((plf['mean'] + plf['ci_margin']).clip(None, 5).alias('upper_ci_abs'))
    elif use_perceptual_scale:
        plf = plf.with_columns((plf['mean'] - plf['ci_margin']).clip(0, None).alias('lower_ci_abs'))
        plf = plf.with_columns((plf['mean'] + plf['ci_margin']).clip(None, 100).alias('upper_ci_abs'))
    else:
        plf = plf.with_columns((plf['mean'] - plf['ci_margin']).clip(0, None).alias('lower_ci_abs'))
        plf = plf.with_columns((plf['mean'] + plf['ci_margin']).clip(None, 5).alias('upper_ci_abs'))
    # Calculate error bar values (difference from mean) for plotting
    plf = plf.with_columns((plf['mean'] - plf['lower_ci_abs']).alias('lower_ci'))
    plf = plf.with_columns((plf['upper_ci_abs'] - plf['mean']).alias('upper_ci'))
    # Drop temporary columns
    plf = plf.drop(['ci_margin', 'lower_ci_abs', 'upper_ci_abs'])
    if ci_method != "normal":
        from pages.data.confidence_intervals import grouped_confidence_intervals
        intervals = grouped_confidence_intervals(df, ['group', 'item'], 'value', ci_method)
        stats = plf.to_pandas().drop(columns=['lower_ci', 'upper_ci'])
        stats = stats.merge(intervals, on=['group', 'item'], how='left')
        low, high = (-5, 5) if pairs else ((0, 100) if use_perceptual_scale else (0, 5))
        stats['lower_ci'] = (stats['mean'] - stats['lower_ci'].clip(lower=low)).clip(lower=0)
        stats['upper_ci'] = (stats['upper_ci'].clip(upper=high) - stats['mean']).clip(lower=0)
        df = stats
    else:
        df = plf.to_pandas()
    # sort df by item column in meandf
    df['item'] = pd.Categorical(df['item'], categories=meandf['item'].to_list(), ordered=True)
    df.sort_values(by='item',inplace=True,ignore_index=True)
    if not pairs:
        df = df.merge(meta,left_on="item",right_on="question_code",how="left")
        df.rename(columns={'item_y':'sentence','item_x':'item'},inplace=True)
    else:
        df = df.merge(meta,left_on="item",right_on="item_pair",how="left")
        df.rename(columns={'item_y':'sentence','item_x':'item'},inplace=True)
    
    if(not pd.api.types.is_integer_dtype(df['group'])):
        df['group'] = df['group'].astype(str)

    if plot_mode == "twin_means" and pairs:
        return getEmptyPlot("Twin means require individual item ratings, not item differences.")
    if plot_mode in ("normal", "twin_means"):
        return create_dodged_item_plot(
            df, meandf, groupby, variety_color_map, pairs, use_perceptual_scale,
            twins=plot_mode == "twin_means",
        )
    
    # Handle split by variety mode
    if split_by_variety:
        # Get unique items respecting the sorting order from meandf, and reverse group order
        unique_items = meandf['item'].to_list()  # Use meandf order which respects sorting
        unique_groups = list(reversed(sort_groups_for_plot(list(df['group'].unique()), groupby)))  # Use centralized variety ordering, then reverse
        total_combinations = len(unique_items) * len(unique_groups)
        
        max_combinations = 275
        if total_combinations > max_combinations:
            # Return warning plot
            fig = go.Figure()
            fig.add_annotation(
                text=f"Too many combinations to display ({total_combinations} > {max_combinations}).<br>"
                     f"Please reduce the number of items or groups.<br>"
                     f"Items: {len(unique_items)}, Groups: {len(unique_groups)}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="red"),
                align="center"
            )
            fig.update_layout(
                title="Too Many Combinations - Please Reduce Selection",
                template='simple_white',
                height=400
            )
            return fig
        
        # Create item-group position mapping
        item_positions = {}
        current_pos = 0
        
        for item in unique_items:
            item_positions[item] = {}
            for i, group in enumerate(unique_groups):
                item_positions[item][group] = current_pos + i * 0.8  # Space groups within each item
            current_pos += len(unique_groups) + 1  # Space between items
        
        # Create x-axis labels and tick positions
        x_labels = []
        x_positions = []
        
        for item in unique_items:
            for group in unique_groups:
                x_labels.append(f"{item} - {group}")
                x_positions.append(item_positions[item][group])
        
        # Create figure
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Create legend order (use standard ordering for legend)
        legend_groups = sort_groups_for_plot(df['group'].unique(), groupby)
        
        # Plot with split by variety - each group gets its own x position per item
        for plot_group in unique_groups:
            tempDF = df[df['group'] == plot_group]
            color = None
            if variety_color_map:
                color = variety_color_map.get(plot_group, None)
            
            # Calculate legend rank to maintain alphabetical order in legend
            legend_rank = legend_groups.index(plot_group) if plot_group in legend_groups else 999
            
            # Calculate x positions for this group
            x_vals = []
            y_vals = []
            upper_ci_vals = []
            lower_ci_vals = []
            custom_data_vals = []
            
            for _, row in tempDF.iterrows():
                item = row['item']
                if item in item_positions and plot_group in item_positions[item]:
                    x_vals.append(item_positions[item][plot_group])
                    y_vals.append(row['mean'])
                    upper_ci_vals.append(row['upper_ci'])
                    lower_ci_vals.append(row['lower_ci'])
                    
                    # Prepare custom data for hover
                    if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']):
                        custom_data_vals.append([row['item'], row['group'], row['mean'], row['count'], 
                                               row.get('sentence', 'N/A'), row.get('variant_detail', 'N/A'), 
                                               row.get('group_finegrained', 'N/A'), row.get('feature_ewave', 'N/A'), 
                                               row.get('also_in_item', 'N/A')])
            
            if x_vals:  # Only add trace if there are data points
                fig.add_trace(
                    go.Scatter(
                        x=y_vals,  # Swap: y-values (ratings) go on x-axis
                        y=x_vals,  # Swap: x-values (positions) go on y-axis
                        name=plot_group,
                        mode="markers",
                        marker=dict(color=color) if color else None,
                        legendrank=legend_rank,  # Maintain legend order
                        error_x=dict(  # Changed from error_y to error_x due to rotation
                            type='data',
                            symmetric=False,
                            array=upper_ci_vals,
                            arrayminus=lower_ci_vals
                        ),
                        customdata=custom_data_vals if custom_data_vals else None,
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}',
                            'Twin item: %{customdata[8]}'
                        ]) if custom_data_vals else None,
                        hoverinfo='text'
                    ), secondary_y=False
                )
        
        # Update axes with custom labels and positions (rotated)
        fig.update_layout(
            yaxis=dict(  # Swapped: y-axis now has the item-group labels
                tickmode='array',
                tickvals=x_positions,
                ticktext=x_labels,
                # No angle rotation needed for y-axis labels
            ),
            xaxis_title='Rating (average + 95% CI)',  # Swapped: x-axis shows ratings
            yaxis_title='Items by Group',  # Swapped: y-axis shows items
            template='simple_white',
            height=max(600, len(unique_items) * len(unique_groups) * 30)
        )
        

        
        # Add mirrored y-axis for better readability with labels
        fig.update_layout(
            yaxis=dict(  # Primary y-axis
                tickmode='array',
                tickvals=x_positions,
                ticktext=x_labels,
                mirror=True,
                side='left'
            ),
            yaxis2=dict(  # Secondary y-axis (mirror of primary)
                tickmode='array',
                tickvals=x_positions,
                ticktext=x_labels,
                overlaying='y',
                side='right',
                showgrid=False,
                zeroline=False
            ),
            xaxis_title='Rating (average + 95% CI)',
            yaxis_title='Items by Group',
            template='simple_white',
            height=max(600, len(unique_items) * len(unique_groups) * 30)
        )
        
        # Add secondary x-axis at top to repeat rating labels
        if not pairs:
            if use_perceptual_scale:
                fig.update_layout(
                    xaxis2=dict(  # Secondary x-axis at top
                        tickvals=PERCEPTUAL_SCALE_TICKS,
                        ticktext=PERCEPTUAL_SCALE_LABELS,
                        overlaying='x1',
                        side='top',
                        showgrid=False,
                        zeroline=False,
                        range=PERCEPTUAL_SCALE_RANGE
                    )
                )
                if len(unique_items) > 5:
                    for rating_val in PERCEPTUAL_SCALE_TICKS:
                        fig.add_vline(
                            x=rating_val,
                            line_width=1,
                            line_dash="dot",
                            line_color="lightgray",
                            opacity=0.5,
                            layer="below"
                        )
            else:
                Rating_map={'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}
                fig.update_layout(
                    xaxis2=dict(  # Secondary x-axis at top
                        tickvals=[0, 1, 2, 3, 4, 5],
                        ticktext=[Rating_map[str(i)] for i in range(6)],
                        overlaying='x1',
                        side='top',
                        showgrid=False,
                        zeroline=False,
                        range=[-0.2, 5.2]
                    )
                )
                
                # Add vertical grid lines at tick positions instead of repeated labels
                if len(unique_items) > 5:
                    for rating_val in [0, 1, 2, 3, 4, 5]:
                        fig.add_vline(
                            x=rating_val,
                            line_width=1,
                            line_dash="dot",
                            line_color="lightgray",
                            opacity=0.5,
                            layer="below"
                        )
        else:
            # Add secondary x-axis at top for pairs as well
            Rating_map = {'-5': 'Written only', '-4':'-4', '-3':'-3', '-2':'-2', '-1':'-1', '0':'Neutral', '1':'1', '2':'2', '3':'3', '4':'4', '5':'Spoken only'}
            fig.update_layout(
                xaxis2=dict(  # Secondary x-axis at top
                    tickvals=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
                    ticktext=[Rating_map[str(i)] for i in range(-5, 6)],
                    overlaying='x1',
                    side='top',
                    showgrid=False,
                    zeroline=False,
                    range=[-5.5, 5.5]
                )
            )
            
            # Add vertical grid lines at tick positions
            if len(unique_items) > 5:
                for rating_val in [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]:
                    fig.add_vline(
                        x=rating_val,
                        line_width=1,
                        line_dash="dot",
                        line_color="lightgray",
                        opacity=0.5,
                        layer="below"
                    )
        # Update primary x-axis with all rating labels (swapped) - always show all labels for split by variety
        if not pairs:
            if use_perceptual_scale:
                fig.update_xaxes(
                    title_text="Average rating (%)",
                    fixedrange=True,
                    tickvals=PERCEPTUAL_SCALE_TICKS,
                    ticktext=PERCEPTUAL_SCALE_LABELS,
                    range=PERCEPTUAL_SCALE_RANGE
                )
            else:
                Rating_map={'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}
                fig.update_xaxes(  # Primary x-axis
                    title_text="Average rating",
                    fixedrange=True,
                    tickvals=[0, 1, 2, 3, 4, 5],
                    ticktext=[Rating_map[str(i)] for i in range(6)],
                    range=[-0.2, 5.2]  # Ensure all labels are visible
                )
        else:
            Rating_map = {'-5': 'Written only', '-4':'-4', '-3':'-3', '-2':'-2', '-1':'-1', '0':'Neutral', '1':'1', '2':'2', '3':'3', '4':'4', '5':'Spoken only'}
            fig.update_xaxes(  # Changed from update_yaxes to update_xaxes
                title_text="Average difference in ratings",
                fixedrange=True,
                tickvals=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
                ticktext=[Rating_map[str(i)] for i in range(-5, 6)],
                range=[-5.5, 5.5]  # Fixed range for item differences
            )
        
        return fig
    
    # Handle twin correlation mode (requires pairs=True upstream, but we use raw data internally)
    if plot_mode == "twin_correlation":
        return create_twin_correlation_plot(balanced_informants, items, groupby=groupby, sortby=sortby, use_imputed=use_imputed, regional_mapping=regional_mapping, include_ai=include_ai)

    # Handle diverging stacked bar chart mode
    if plot_mode == "diverging":
           return create_diverging_stacked_bar_plot(df, items, modes, groupby, variety_color_map, pairs, meta, balanced_informants, sortby, use_imputed, regional_mapping, include_ai=include_ai, use_perceptual_scale=use_perceptual_scale)

    # Handle correlation matrix mode
    if plot_mode == "correlation_matrix":
        return create_correlation_matrix_plot(df, items, balanced_informants, pairs, use_imputed, include_ai=include_ai)
    
    # Handle missing values heatmap mode
    if plot_mode == "missing_values_heatmap":
           return create_missing_values_heatmap(items, balanced_informants, pairs, sortby, use_imputed, regional_mapping, include_ai=include_ai)
    
    # Handle split by variety mode
    if plot_mode == "split_by_variety":
        # Enable split_by_variety flag and use normal plot logic
        split_by_variety = True
    
    # Handle normal mode with axis rotation
    if plot_mode == "normal":
        return create_normal_plot_rotated(df, items, modes, groupby, variety_color_map, pairs, meandf, use_perceptual_scale=use_perceptual_scale)
    
    # Handle informant mean boxplot mode
    if plot_mode == "informant_boxplot":
           return create_informant_mean_boxplot(df, items, modes, groupby, variety_color_map, pairs, meandf, sortby, use_imputed, balanced_informants, regional_mapping, include_ai=include_ai, use_perceptual_scale=use_perceptual_scale)
    
    # Legacy code for backward compatibility (will be removed)
    if len(modes) == 1 and not pairs:
    # for error bars:
        plot_groups = sorted(df['group'].unique(), reverse=True)  # Reverse order for plot, but legend will show normal order
        legend_groups = sorted(df['group'].unique())  # Keep original order for legend ranking
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for plot_group in plot_groups:
            tempDF = df[df['group'] == plot_group]
            
            # Get color for this group if we're grouping by variety
            color = None
            if variety_color_map:
                color = variety_color_map.get(plot_group, None)
            
            # Calculate legend rank to maintain alphabetical order in legend
            legend_rank = legend_groups.index(plot_group) if plot_group in legend_groups else 999
                
            if pd.api.types.is_integer_dtype(plot_group):
                fig.add_trace(
                go.Scatter(
                    x=tempDF['item'],
                    y=tempDF['mean'],
                    name=str(plot_group),
                    mode="markers",
                    marker=dict(
                        symbol=plot_group,
                        color=color
                    ),
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        array=tempDF['upper_ci'],
                        arrayminus=tempDF['lower_ci']
                        ),
                        legendrank=legend_rank,  # Maintain legend order
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}',
                            'Twin item: %{customdata[8]}'
                        ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                        hoverinfo='text'
                    ),secondary_y=False
                )
            else:
                fig.add_trace(
                go.Scatter(
                    x=tempDF['item'],
                    y=tempDF['mean'],
                    name=plot_group,
                    mode="markers",
                    marker=dict(color=color) if color else None,
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        array=tempDF['upper_ci'],
                        arrayminus=tempDF['lower_ci']
                        ),
                        legendrank=legend_rank,  # Maintain legend order
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}',
                            'Twin item: %{customdata[8]}'
                        ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                        hoverinfo='text'
                    ),secondary_y=False
                )
        # importance plot
        tempdf = df
        # Use importance ordering for consistent item sorting
        tempDF = df[['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
        fig.update_xaxes(categoryorder='array', categoryarray=tempDF['item'].to_list(), range=[-1,10])
        
        fig.update_layout(
            height=400
        )
    elif len(modes) == 1 and pairs:

        plot_groups = sorted(df['group'].unique(), reverse=True)  # Reverse order for plot, but legend will show normal order
        legend_groups = sorted(df['group'].unique())  # Keep original order for legend ranking
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for plot_group in plot_groups:
            tempDF = df[df['group'] == plot_group]
            
            # Get color for this group if we're grouping by variety
            color = None
            if variety_color_map:
                color = variety_color_map.get(plot_group, None)
            
            # Calculate legend rank to maintain alphabetical order in legend
            legend_rank = legend_groups.index(plot_group) if plot_group in legend_groups else 999
                
            if pd.api.types.is_integer_dtype(plot_group):
                fig.add_trace(
                go.Scatter(
                    x=tempDF['item'],
                    y=tempDF['mean'],
                    name=str(plot_group),
                    mode="markers",
                    marker=dict(
                        symbol=plot_group,
                        color=color
                    ),
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        array=tempDF['upper_ci'],
                        arrayminus=tempDF['lower_ci']
                        ),
                        legendrank=legend_rank,  # Maintain legend order
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}'
                        ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                        hoverinfo='text'
                    ),secondary_y=False
                )
            else:
                fig.add_trace(
                go.Scatter(
                    x=tempDF['item'],
                    y=tempDF['mean'],
                    name=plot_group,
                    mode="markers",
                    marker=dict(color=color) if color else None,
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        array=tempDF['upper_ci'],
                        arrayminus=tempDF['lower_ci']
                        ),
                        legendrank=legend_rank,  # Maintain legend order
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}'
                        ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                        hoverinfo='text'
                    ),secondary_y=False
                )
        # importance plot
        tempdf = df
        # Use importance ordering for consistent item sorting
        tempDF = df[['item','importance','mode']].drop_duplicates().sort_values("importance",ascending=False)
        fig.update_xaxes(categoryorder='array', categoryarray=tempDF['item'].to_list(), range=[-1,10])
        
        fig.update_layout(
            height=400
        )
    else:
        plot_groups = sorted(df['group'].unique(), reverse=True)  # Reverse order for plot, but legend will show normal order
        legend_groups = sorted(df['group'].unique())  # Keep original order for legend ranking
        axisorder = []
        fig = make_subplots(rows=2,cols=1,specs=[[{"secondary_y": True}], [{"secondary_y": True}]])
        for mode in modes:
            if mode == 'spoken':
                row=1
            else:
                row=2
            for plot_group in plot_groups:
                tempDF = df[((df['group'] == plot_group) & (df['mode'] == mode))]
                
                # Get color for this group if we're grouping by variety
                color = None
                if variety_color_map:
                    color = variety_color_map.get(plot_group, None)
                
                # Calculate legend rank to maintain alphabetical order in legend
                legend_rank = legend_groups.index(plot_group) if plot_group in legend_groups else 999
                
                if pd.api.types.is_integer_dtype(plot_group):
                    fig.add_trace(
                    go.Scatter(
                        x=tempDF['item'],
                        y=tempDF['mean'],
                        name=f"{str(plot_group)} ({mode})",
                        mode="markers",
                        marker=dict(symbol=plot_group, color=color),
                        error_y=dict(
                            type='data',
                            symmetric=False,
                            array=tempDF['upper_ci'],
                            arrayminus=tempDF['lower_ci']
                            ),
                        legendrank=legend_rank,  # Maintain legend order
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']],
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}',
                            'Twin item: %{customdata[8]}'
                    ]), hoverinfo='text'
                    ),row=row,col=1,secondary_y=False
                )
                else:
                    fig.add_trace(
                    go.Scatter(
                        x=tempDF['item'],
                        y=tempDF['mean'],
                        name=f"{plot_group} ({mode})",
                        mode="markers",
                        marker=dict(color=color) if color else None,
                        error_y=dict(
                            type='data',
                            symmetric=False,
                            array=tempDF['upper_ci'],
                            arrayminus=tempDF['lower_ci']
                            ),
                        legendrank=legend_rank,  # Maintain legend order
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']],
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}',
                            'Twin item: %{customdata[8]}'
                    ]), hoverinfo='text'
                    ),row=row,col=1,secondary_y=False
                )


            tempDF=df[df['mode'] == mode][['item','mode']]
            axisorder.append(tempDF)
            # Use meandf ordering for consistent item sorting
            fig.update_xaxes(categoryorder='array', categoryarray=meandf['item'].to_list())
            
        axisorder = pd.concat(axisorder)
        axisorder.loc[:,'row'] = 1
        axisorder.loc[axisorder['mode']=='written','row'] = 2
        #axisorder.sort_values(by=['row','importance'],inplace=True,ascending=[True,False])
        axisorder.reset_index(inplace=True)
        #spokenrange = [-0.5,10]
        #writtenrange = axisorder.loc[axisorder['mode']=='written'].index[0:10].to_list()
        #writtenrange = [writtenrange[0]-0.5,writtenrange[-1]]
        # Use meandf ordering for both subplots to ensure consistent sorting
        fig['layout']['xaxis1']['categoryarray'] = tuple(meandf['item'].to_list())
        fig['layout']['xaxis2']['categoryarray'] = tuple(meandf['item'].to_list())
        fig.update_layout(
            height=800,
            xaxis1=dict(range=[-0.5,10]),xaxis2=dict(range=[-0.5,10])
        )

    # Customize layout
    fig.update_layout(

        xaxis_title='Grammatical item',
        yaxis_title='Rating (average + 95% CI)',
        template='simple_white')
    
    # Add top x-axis mirror for better readability
    if len(modes) == 1:
        # Single mode - add top axis with mirrored ticks and y-axis mirroring
        fig.update_xaxes(
            mirror=True,
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=1
        )
        fig.update_yaxes(mirror=True)  # Add y-axis mirroring for single mode
        # Add divider lines every 3 items for better readability
        if not pairs and len(meandf) > 3:
            for i in range(3, len(meandf), 3):
                fig.add_vline(
                    x=i-0.5, 
                    line_dash="dot", 
                    line_color="gray", 
                    line_width=1,
                    opacity=0.5
                )
    else:
        # Multi-mode - add top axes for both subplots with mirrored ticks
        fig.update_xaxes(
            mirror=True,
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=1
        )
        fig.update_yaxes(mirror=True)  # Add y-axis mirroring for multi-mode
        # Add divider lines every 3 items for both subplots
        if not pairs and len(meandf) > 3:
            for i in range(3, len(meandf), 3):
                fig.add_vline(
                    x=i-0.5, 
                    line_dash="dot", 
                    line_color="gray", 
                    line_width=1,
                    opacity=0.5,
                    row=1, col=1
                )
                fig.add_vline(
                    x=i-0.5, 
                    line_dash="dot", 
                    line_color="gray", 
                    line_width=1,
                    opacity=0.5,
                    row=2, col=1
                )
    
    if not pairs:
        # Always show all rating labels when sorting by mean or for better readability
        fig.update_yaxes(
            title_text="Average rating",
            secondary_y=False,
            fixedrange=True,
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=[Rating_map[str(i)] for i in range(6)],
            range=[-0.2, 5.2]  # Ensure all labels are visible
        )
    else:
        fig.update_yaxes(
            title_text="Stylistic difference",
            secondary_y=False,
            fixedrange=True,
            tickvals=[-5,-4,-3,-2,-1, 0, 1, 2, 3, 4, 5],
            ticktext=['Written only','-4','-3','-2','-1','Neutral','1','2','3','4','Spoken only'],
            range=[-5.5, 5.5]
        )
    fig.update_yaxes(secondary_y=True, fixedrange=True)

    return fig


def drawParticipantsTree(informants):
    #data = retrieve_data.getInformantDataGrammar(columns=['InformantID', 'MainVariety','Year'], imputed=True)
    data = informants.copy(deep=True)
    data = data.loc[:,['InformantID', 'MainVariety','Year']]
    # for each country draw a tree with the years and informants
    countries = sorted(data['MainVariety'].unique())  # Sort alphabetically
    treeData = []
    for country in countries:
        countryData = data[data['MainVariety'] == country]
        years = countryData['Year'].unique()
        country_participant_count = len(countryData)
        year_children = []
        for year in years:
            year_participants = countryData[countryData['Year'] == year]['InformantID']
            year_children.append({
                'label': f"{year}  ({len(year_participants)})",
                'value': country + '_' + year,
                'children': [{'value': informant, 'label': informant} for informant in year_participants]
            })
        countryTree = {
            'value': country,
            'label': f"{country}  ({country_participant_count})",
            'children': year_children
        }
        treeData.append(countryTree)
    #treeData = [{'title': 'Informants', 'key': 'informants', 'children': treeData}]
    return treeData

def drawGrammarItemsTree(grammarMeta,pairs=False):
    #data = retrieve_data.getGrammarData(imputed=True)
    #data = grammarData.copy(deep=True)
    meta = grammarMeta.copy(deep=True)
    
    if not pairs:
        # Determine spoken vs written based on question_code letter
        meta.loc[:,'letter'] = meta['question_code'].str[0]
        spokenLetters = ['A','B','C','D','E','F']
        writtenLetters = ['G','H','I','J','K','L','M','N']
        
        # Filter spoken and written items
        spoken_meta = meta[meta['letter'].isin(spokenLetters)].copy()
        written_meta = meta[meta['letter'].isin(writtenLetters)].copy()
        
        # Group by group_finegrained for spoken items
        spokenChildren = []
        if 'group_finegrained' in spoken_meta.columns:
            # Sort by group_finegrained, then by question_code within each group
            spoken_meta = spoken_meta.sort_values(by=['group_finegrained', 'question_code'])
            spoken_groups = spoken_meta.groupby('group_finegrained', observed=True)
            
            for group_name, group_df in spoken_groups:
                if group_name and pd.notna(group_name) and str(group_name).strip():
                    group_items = [
                        {'label': f"{code}: {feature}", 'value': code} 
                        for code, feature in zip(group_df['question_code'], group_df['feature'])
                    ]
                    spokenChildren.append({
                        'label': f"{str(group_name)}  ({len(group_items)})",
                        'value': f'spoken-group-{group_name}',
                        'children': group_items
                    })
        
        # Group by group_finegrained for written items
        writtenChildren = []
        if 'group_finegrained' in written_meta.columns:
            # Sort by group_finegrained, then by question_code within each group
            written_meta = written_meta.sort_values(by=['group_finegrained', 'question_code'])
            written_groups = written_meta.groupby('group_finegrained', observed=True)
            
            for group_name, group_df in written_groups:
                if group_name and pd.notna(group_name) and str(group_name).strip():
                    group_items = [
                        {'label': f"{code}: {feature}", 'value': code} 
                        for code, feature in zip(group_df['question_code'], group_df['feature'])
                    ]
                    writtenChildren.append({
                        'label': f"{str(group_name)}  ({len(group_items)})",
                        'value': f'written-group-{group_name}',
                        'children': group_items
                    })
        
        # Count total features in spoken and written sections
        spoken_feature_count = len(spoken_meta)
        written_feature_count = len(written_meta)
        
        SpokenCols = {
            'label': f'Spoken section  ({spoken_feature_count})',
            'value': 'spoken',
            'children': spokenChildren
        }

        WrittenCols = {
            'label': f'Written section  ({written_feature_count})',
            'value': 'written',
            'children': writtenChildren
        }
        
        treeData = [SpokenCols, WrittenCols]
    else:
        # For pairs mode, only show spoken items grouped by group_finegrained
        meta.loc[:,'letter'] = meta['question_code'].str[0]
        spokenLetters = ['A','B','C','D','E','F']
        spoken_meta = meta[meta['letter'].isin(spokenLetters)].copy()
        
        spokenChildren = []
        if 'group_finegrained' in spoken_meta.columns:
            # Sort by group_finegrained, then by question_code within each group
            spoken_meta = spoken_meta.sort_values(by=['group_finegrained', 'question_code'])
            spoken_groups = spoken_meta.groupby('group_finegrained', observed=True)
            
            for group_name, group_df in spoken_groups:
                if group_name and pd.notna(group_name) and str(group_name).strip():
                    group_items = [
                        {'label': f"{code}: {feature}", 'value': code} 
                        for code, feature in zip(group_df['item_pair'], group_df['feature'])
                    ]
                    spokenChildren.append({
                        'label': f"{str(group_name)}  ({len(group_items)})",
                        'value': f'pairs-group-{group_name}',
                        'children': group_items
                    })
        
        # Count total features in pairs mode
        pairs_feature_count = len(spoken_meta)
        
        SpokenCols = {
            'label': f'Item pairs  ({pairs_feature_count})',
            'value': 'spoken',
            'children': spokenChildren
        }

        treeData = [SpokenCols]
    return treeData

def getAgeGenderPlot(informants):
    # Get age and gender data from informants
    try:
        data = informants.copy(deep=True)
        
        # Drop rows with missing Age (required for histogram)
        data = data.dropna(subset=['Age'])
        
        # Fill missing Gender values with 'NA' to show in plots
        data['Gender'] = data['Gender'].fillna('NA')
        
        # Convert Age to float for plotting
        data['Age'] = data['Age'].astype(float)
        
        # Define consistent gender color mapping harmonizing with variety colors (blue-orange palette)
        gender_color_map = {
            'Female': '#1f77b4',   # Blue (matching England variety color)
            'Male': '#ff7f0e',     # Orange (matching Scotland variety color)
            'Non-binary': '#9467bd',  # Purple (matching Malta variety color)
            'NA': '#7f7f7f'        # Gray (matching Slovenia variety color)
        }

        # Create a histogram using Plotly's built-in histogram
        fig = px.histogram(
            data,
            x='Age',
            color='Gender',
            template="simple_white",
            category_orders={"Gender": ["Female", "Male", "Non-binary", "NA"]},  # Order of gender categories
            color_discrete_map=gender_color_map,  # Consistent color mapping
            nbins=25  # Adjust the number of bins as needed
        )
        
        # Update axes and layout
        fig.update_xaxes(title_text='Age')
        fig.update_yaxes(title_text='Informants')
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),  # Minimize padding
            showlegend=True,  # Show legend for gender categories
        )
        fig.update_layout(modebar_remove=True)  # Disable modebar
    except Exception as e:
        #print(f"Error creating histogram: {e}")
        fig = getEmptyPlot()  # Use an empty plot if there's an error

    return fig

def getMainVarietiesPlot(informants):
    try:
        # Get main variety data from informants
        data = informants.copy(deep=True)
        
        # Check if required columns exist
        if 'MainVariety' not in data.columns:
            return getEmptyPlot("MainVariety column not found")
        
        # Count occurrences of each variety
        variety_counts = data['MainVariety'].value_counts()
        
        # Group varieties with fewer than 10 informants into "Other"
        data['MainVariety'] = data['MainVariety'].apply(
            lambda x: x if variety_counts[x] >= 10 else 'Other'
        )
        
        # Use Gender column for grouping
        gender_col = 'Gender'
        
        # Define consistent gender color mapping harmonizing with variety colors (blue-orange palette)
        gender_color_map = {
            'Female': '#1f77b4',   # Blue (matching England variety color)
            'Male': '#ff7f0e',     # Orange (matching Scotland variety color)
            'Non-binary': '#9467bd',  # Purple (matching Malta variety color)
            'NA': '#7f7f7f'        # Gray (matching Slovenia variety color)
        }
        
        # Check if Gender column exists for grouping
        if gender_col in data.columns and not data[gender_col].isna().all():
            # Fill missing values with 'NA' to show in plots
            data[gender_col] = data[gender_col].fillna('NA')
            
            # Recalculate counts grouped by MainVariety and Gender
            grouped_counts = data.groupby(['MainVariety', gender_col], observed=True).size().reset_index(name='counts')
            
            # Sort by Gender to ensure consistent ordering (Female, Male, Non-binary, NA)
            gender_order = ['Female', 'Male', 'Non-binary', 'NA']
            grouped_counts[gender_col] = pd.Categorical(grouped_counts[gender_col], categories=gender_order, ordered=True)
            grouped_counts = grouped_counts.sort_values(by=[gender_col])
        else:
            # If no Gender column, just group by MainVariety
            grouped_counts = data.groupby(['MainVariety'], observed=True).size().reset_index(name='counts')
            grouped_counts[gender_col] = 'Unknown'  # Placeholder for plotting
        
        # Calculate overall frequency of each variety for sorting
        overall_counts = grouped_counts.groupby('MainVariety', observed=True)['counts'].sum().reset_index()
        overall_counts = overall_counts.sort_values(by='counts', ascending=False)
        
        grouped_counts = grouped_counts.merge(overall_counts, on='MainVariety', suffixes=('', '_total'))
        grouped_counts = grouped_counts.sort_values(by=['counts_total', gender_col], ascending=[False, True])
        VarietyOrder = overall_counts['MainVariety'].tolist() + ['Other'] if 'Other' in overall_counts['MainVariety'].tolist() else overall_counts['MainVariety'].tolist()
        height = len(VarietyOrder) * 25
        if height < 150:
            height = 150
        
        # Create a bar plot with the grouped varieties, colored by gender
        fig = px.bar(
            grouped_counts,
            y='MainVariety',
            x='counts',
            color=gender_col,
            template="simple_white",
            barmode='stack',
            category_orders={
                'MainVariety': VarietyOrder,
                gender_col: ['Female', 'Male', 'Non-binary', 'NA']
            },
            color_discrete_map=gender_color_map,  # Consistent color mapping
            height=height,
            hover_data={'counts': True, 'counts_total': True}
        )
        
        # Update axes and layout
        fig.update_xaxes(title_text='Informants')
        fig.update_traces(marker_line_width=0.5, marker_line_color="gray")
        fig.update_yaxes(title_text='Main Variety', automargin=True)
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=True,  # Show legend for gender
        )
        fig.update_layout(modebar_remove=True)
    except Exception as e:
        #print(f"Error creating histogram: {e}")
        fig = getEmptyPlot()  # Use an empty plot if there's an error
    return fig

def getYearsLivedOutsidePlot(informants):
    try:
        # Get data for years lived outside home country
        data = informants.copy(deep=True)
        
        # Count NaN values in 'YearsLivedOutside'
        nan_count = data['YearsLivedOutside'].isna().sum()
        
        # Drop rows with missing values in 'YearsLivedOutside'
        data = data.dropna(subset=['YearsLivedOutside'])
        
        # Create a histogram
        fig = px.histogram(
            data,
            x='YearsLivedOutside',
            nbins=20,  # Adjust the number of bins as needed
            title=f'Years Lived Outside Home Country (NA Count: {nan_count})',
            template="simple_white"
        )
        
        # Update axes and layout
        fig.update_xaxes(title_text='Years Lived Outside')
        fig.update_yaxes(title_text='Number of Informants')
        fig.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),  # Minimize padding
            showlegend=False,  # Hide legend if not needed
        )
        fig.update_layout(modebar_remove=True)  # Disable modebar
    except Exception as e:
        #print(f"Error creating histogram: {e}")
        fig = getEmptyPlot()  # Use an empty plot if there's an error
    return fig

def getYearsLivedOtherEnglishPlot(informants):
    try:
        # Get data for years lived in other English-speaking countries
        data = informants.copy(deep=True)
        
        # Count NaN values in 'YearsLivedOtherE'
        nan_count = data['YearsLivedOtherEnglish'].isna().sum()
        
        # Drop rows with missing values in 'YearsLivedOtherE'
        data = data.dropna(subset=['YearsLivedOtherEnglish'])
        
        # Create a histogram
        fig = px.histogram(
            data,
            x='YearsLivedOtherEnglish',
            nbins=20,  # Adjust the number of bins as needed
            title=f'Years Lived in Other English-Speaking Countries (NA Count: {nan_count})',
            template="simple_white"
        )
        
        # Update axes and layout
        fig.update_xaxes(title_text='Years Lived in Other English-Speaking Countries')
        fig.update_yaxes(title_text='Number of Informants')
        fig.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),  # Minimize padding
            showlegend=False,  # Hide legend if not needed
        )
        fig.update_layout(modebar_remove=True)  # Disable modebar
    except Exception as e:
        #print(f"Error creating histogram: {e}")
        fig = getEmptyPlot()  # Use an empty plot if there's an error
    return fig

def getRatioMainVarietyPlot(informants):
    try:
        # Get data for Ratio_MainVariety
        data = informants.copy(deep=True)
        
        # Count NaN values in 'Ratio_MainVariety'
        nan_count = data['RatioMainVariety'].isna().sum()
        
        # Drop rows with missing values in 'Ratio_MainVariety'
        data = data.dropna(subset=['RatioMainVariety'])
        
        # Create a histogram plot
        fig = px.histogram(
            data,
            x='RatioMainVariety',
            title=f'Ratio of Years Lived in Main Variety to Age (NA Count: {nan_count})',
            template="simple_white"
        )
        
        # Update axes and layout
        fig.update_xaxes(title_text='Ratio (Years Lived in Main Variety / Age)')
        fig.update_yaxes(title_text='Informants')
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),  # Minimize padding
            showlegend=False,  # Hide legend if not needed
        )
        fig.update_layout(modebar_remove=True)  # Disable modebar
    except Exception as e:
        #print(f"Error creating histogram: {e}")
        fig = getEmptyPlot()  # Use an empty plot if there's an error   
    return fig

def getFloatHistogramPlot (informants,ColName="RatioMainVariety"):
    try:
        # Get data for Ratio_MainVariety
        data = informants.copy(deep=True)
        
        # Count NaN values in 'Ratio_MainVariety'
        nan_count = data[ColName].isna().sum()
        
        # Drop rows with missing values in 'Ratio_MainVariety'
        data = data.dropna(subset=[ColName])
        hist_data = [np.array(data[ColName].to_list())]
        fig = ff.create_distplot(hist_data,show_hist=False,group_labels=[ColName])
            
        # Create a histogram plot
        """ fig = px.histogram(
            data,
            x=ColName,
            title=f'{ColName} (NA Count: {nan_count})',
            template="simple_white"
        ) """
        
        # Update axes and layout
        fig.update_xaxes(title_text=ColName)
        #fig.update_yaxes(title_text='Informants')
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),  # Minimize padding
            showlegend=False,
            template="simple_white",
            height=200  # Hide legend if not needed
        )
        fig.update_layout(modebar_remove=True)  # Disable modebar
    except Exception as e:
        #print(f"Error creating histogram: {e}")
        fig = getEmptyPlot()  # Use an empty plot if there's an error

    return fig

def getFrequencyBarPlot(informants, ColName="YearsLivedOutside"):
    """
    Creates a violin plot for numerical data like years lived outside.
    Better visualization for showing distribution shape and density.
    """
    try:
        data = informants.copy(deep=True)
        
        # Count NaN values
        nan_count = data[ColName].isna().sum()
        
        # Drop rows with missing values
        data = data.dropna(subset=[ColName])
        
        if len(data) == 0:
            return getEmptyPlot()
        
        # Create violin plot
        fig = px.violin(
            data, 
            y=ColName,
            title=f'{ColName} Distribution (NA Count: {nan_count})',
            template="simple_white",
            box=True,  # Show box plot inside violin
            points="outliers"  # Show outlier points
        )
        
        # Update layout for better appearance
        fig.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),
            showlegend=False,
            template="simple_white",
            height=200,
            xaxis_title="",
            yaxis_title=ColName.replace("YearsLived", "Years lived ").replace("Ratio", "Ratio ")
        )
        
        # Remove x-axis ticks since we only have one violin
        fig.update_xaxes(showticklabels=False)
        
        # Add some styling to the violin
        fig.update_traces(
            fillcolor="lightblue",
            line_color="darkblue",
            opacity=0.7
        )
        
        fig.update_layout(modebar_remove=True)
        
    except Exception as e:
        print(f"Error creating violin plot: {e}")
        fig = getEmptyPlot()
    
    return fig


def getCategoryHistogramPlot(informants, ColName="PrimarySchool", GroupOther=True, split="", GenderDistribution=True):
    try: # do it right sometime, works for now
        data = informants.copy(deep=True)
        
        # Fill missing values and standardize empty strings
        data[ColName] = data[ColName].fillna('NA')
        data.loc[data[ColName] == "", ColName] = "NA"
        if split != "":
            data = data.assign(**{ColName: data[ColName].str.split(',')}).explode(ColName)
            data[ColName] = data[ColName].str.strip().str.capitalize()

        if GenderDistribution:
            # Fill missing Gender values with 'NA' to show in plots
            data['Gender'] = data['Gender'].fillna('NA')
            
            col_counts = data.groupby([ColName,'Gender'], observed=True).size().reset_index(name='counts')
            col_counts.columns = [ColName, 'Gender', 'counts']
            # group catergories with fewer than 10 occurrences per Gender into "Other
            if GroupOther:
                col_counts[ColName] = col_counts[ColName].apply(
                    lambda x: x if ((col_counts[col_counts[ColName] == x]['counts'].sum() >= 10) | (x == 'NA') | (x == 'ND')) else 'Other'
                )
            col_counts = col_counts.groupby([ColName,'Gender'], as_index=False, observed=True)['counts'].sum()
            # calculate overall frequency of each category for sorting
            overall_counts = col_counts.groupby(ColName, observed=True)['counts'].sum().reset_index()
            overall_counts = overall_counts.sort_values(by='counts', ascending=False)
            col_counts = col_counts.merge(overall_counts, on=ColName, suffixes=('', '_total'))
            col_counts = col_counts.sort_values(by=['counts_total','Gender'], ascending=[False,True])
        else:
            col_counts = data[ColName].value_counts().reset_index()
            col_counts.columns = [ColName, 'counts']
            if GroupOther:
                col_counts[ColName] = col_counts[ColName].apply(
                    lambda x: x if ((col_counts.loc[col_counts[ColName] == x, 'counts'].values[0] >= 10) | (x == 'NA') | (x == 'ND')) else 'Other'
                )
            col_counts = col_counts.groupby(ColName, as_index=False)['counts'].sum()
            col_counts = col_counts.sort_values(by='counts', ascending=False)


        col_Order = list(dict.fromkeys(col_counts[ColName].tolist()))
        col_Order = [category for category in col_Order if category not in ['NA', 'ND', 'Other']] + [category for category in ['NA', 'ND', 'Other'] if category in col_Order]
        height = len(col_Order) * 25
        if height < 200:
            height = 200
    
        # Define consistent gender color mapping harmonizing with variety colors (blue-orange palette)
        gender_color_map = {
            'Female': '#1f77b4',   # Blue (matching England variety color)
            'Male': '#ff7f0e',     # Orange (matching Scotland variety color)
            'Non-binary': '#9467bd',  # Purple (matching Malta variety color)
            'NA': '#7f7f7f'        # Gray (matching Slovenia variety color)
        }
    
        # If GenderDistribution is True, include Gender in the plot
        if GenderDistribution:
            
            # Create a bar plot with Gender as color
            fig = px.bar(
                col_counts,
                y=ColName,
                x='counts',
                color='Gender',
                template="simple_white",
                barmode='stack',
                category_orders={
                    ColName: col_Order,
                    'Gender': ['Female', 'Male', 'Non-binary', 'NA']
                },
                color_discrete_map=gender_color_map,  # Consistent color mapping
                height=height,
                hover_data={'counts': True}
            )
        else:
            # Create a bar plot without Gender
            fig = px.bar(
                col_counts,
                y=ColName,
                x='counts',
                template="simple_white",
                barmode='stack',
                category_orders={ColName: col_Order},
                height=height,
                hover_data={'counts': True}
            )

        # Update axes and layout
        fig.update_xaxes(title_text='Informants')
        fig.update_traces(marker_line_width=0.5, marker_line_color="gray")
        fig.update_yaxes(title_text=ColName, automargin=True)
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=GenderDistribution,  # Show legend only if GenderDistribution is True
        )
        fig.update_layout(modebar_remove=True)

    except Exception as e:
        # Use an empty plot if there's an error
        fig = getEmptyPlot()

    return fig

def get_matching_preset(checked_items, item_presets):
    """
    Check if list of checked items matches any preset and return preset name.
    
    Args:
        checked_items (list): List of selected grammar items
    
    Returns:
        str: Name of matching preset or "Custom" if no match found
    """
    # Sort checked items to ensure order-independent comparison
    checked_items = sorted(checked_items)
    
    # Compare with each preset
    for preset in item_presets:
        if sorted(preset['value']) == checked_items:
            return preset['label']
            
    return "Custom"
    # Sort checked items to ensure order-independent comparison
    checked_items = sorted(checked_items)
    
    # Compare with each preset
    for preset in item_presets:
        if sorted(preset['value']) == checked_items:
            return preset['label']
            
    return "Custom"

def construct_initial_hoverinfo(initialPlot):
    """Construct hoverinfo data from the initial UMAP plot at startup"""
    hoverinfo_data = {}
    
    if initialPlot is not None:
        import plotly.graph_objects as go
        fig = go.Figure(initialPlot)
        # Extract and store hoverinfo from all traces
        for i, trace in enumerate(fig.data):
            if hasattr(trace, 'hovertemplate') and trace.hovertemplate is not None:
                if hasattr(trace, 'ids') and trace.ids is not None:
                    # Store hovertemplate for each point by ID
                    for j, point_id in enumerate(trace.ids):
                        if isinstance(trace.hovertemplate, list):
                            hoverinfo_data[point_id] = trace.hovertemplate[j] if j < len(trace.hovertemplate) else trace.hovertemplate[0]
                        else:
                            hoverinfo_data[point_id] = trace.hovertemplate
                else:
                    # Fallback: store by trace index if no IDs
                    hoverinfo_data[f"trace_{i}"] = trace.hovertemplate
    
    return hoverinfo_data

# Utility function to hash a list of participant IDs
def _participants_hash(participants):
    if participants is None:
        return None
    # Convert to tuple for consistent hashing
    return hashlib.md5(str(tuple(sorted(participants))).encode()).hexdigest()

def create_diverging_stacked_bar_plot(df_orig, items, modes, groupby, variety_color_map, pairs, meta, informants, sortby="mean", use_imputed=True, regional_mapping=False, include_ai=False, use_perceptual_scale=False):
    """Create a diverging stacked bar chart for rating distributions"""
    
    # Get raw data with individual ratings (not aggregated)
    raw_df = retrieve_data.getGrammarData(imputed=use_imputed, items=items, pairs=pairs, participants=informants, regional_mapping=regional_mapping, include_ai=include_ai)

    # Apply perceptual scale if requested (only for raw 0-5 ratings, not item differences)
    if use_perceptual_scale and not pairs:
        raw_df = apply_perceptual_scale(raw_df, items)

    # Apply same grouping logic as main function
    if groupby == "variety":
        raw_df['group'] = raw_df['MainVariety']
    elif groupby == "vtype" or groupby == "vtype_balanced":
        # Use Variety_Type column from database
        raw_df['group'] = raw_df['Variety_Type'].fillna("Other")
        raw_df = raw_df[~raw_df['group'].isin(["Other", "UNCLEAR"])]
    elif groupby == "gender":
        # Use normalized gender column
        raw_df['group'] = raw_df['Gender']
    
    # Melt the data to get individual responses
    info_cols = ['InformantID', 'group']
    if 'section' in raw_df.columns:
        info_cols.append('section')
        
    melted_df = raw_df.melt(id_vars=info_cols, value_vars=items, var_name='item', value_name='rating')
    melted_df['rating'] = pd.to_numeric(melted_df['rating'], errors='coerce')
    melted_df = melted_df.dropna(subset=['rating'])
    
    # Add mode column if section exists
    if 'section' in melted_df.columns:
        melted_df['mode'] = melted_df['section'].str.lower()
    
    # Handle pairs (spoken-written differences) - ratings range from -5 to 5
    if pairs:
        # For pairs, we need to handle negative ratings differently
        rating_range = list(range(-5, 6))  # -5 to 5
        # Define colors for difference scale (-5=red, 0=neutral, 5=green)
        rating_colors = {
            -5: '#b71c1c',  # Dark Red
            -4: '#d32f2f',  # Red
            -3: '#f57c00',  # Orange
            -2: '#ff9800',  # Light Orange
            -1: '#ffc107',  # Yellow
            0: '#9e9e9e',   # Gray (neutral)
            1: '#cddc39',   # Light Green
            2: '#8bc34a',   # Yellowish Green
            3: '#4caf50',   # Green
            4: '#2e7d32',   # Dark Green
            5: '#1b5e20'    # Very Dark Green
        }
    elif use_perceptual_scale:
        # Perceptual scale: 0-5 mapped to 0,11,27,67,81,100
        rating_range = PERCEPTUAL_SCALE_TICKS  # [0, 11, 27, 67, 81, 100]
        rating_colors = {
            0:   '#d32f2f',  # Red
            11:  '#f57c00',  # Orange
            27:  '#fbc02d',  # Yellow
            67:  '#8bc34a',  # Yellowish Green
            81:  '#4caf50',  # Green
            100: '#2e7d32',  # Pure Green
        }
    else:
        # Normal scale 0-5
        rating_range = list(range(0, 6))  # 0 to 5
        # Define colors for rating scale (0=red, 3-5=green hues)
        rating_colors = {
            0: '#d32f2f',   # Red
            1: '#f57c00',   # Orange
            2: '#fbc02d',   # Yellow
            3: '#8bc34a',   # Yellowish Green
            4: '#4caf50',   # Green
            5: '#2e7d32'    # Pure Green
        }
    
    # Create rating distribution for each item-group combination
    if 'mode' in melted_df.columns:
        rating_counts = melted_df.groupby(['item', 'group', 'mode', 'rating']).size().reset_index(name='count')
        rating_totals = melted_df.groupby(['item', 'group', 'mode']).size().reset_index(name='total')
        rating_data = rating_counts.merge(rating_totals, on=['item', 'group', 'mode'])
    else:
        rating_counts = melted_df.groupby(['item', 'group', 'rating']).size().reset_index(name='count')
        rating_totals = melted_df.groupby(['item', 'group']).size().reset_index(name='total')
        rating_data = rating_counts.merge(rating_totals, on=['item', 'group'])
    
    # Calculate percentages and add participant counts
    rating_data['percentage'] = (rating_data['count'] / rating_data['total']) * 100
    
    # Add participant counts by calculating unique participants for each rating/item/group
    participant_counts = melted_df.groupby(['item', 'group', 'rating'])['InformantID'].nunique().reset_index()
    participant_counts.columns = ['item', 'group', 'rating', 'participant_count']
    
    # Also get total participants per item-group for reference
    total_participants = melted_df.groupby(['item', 'group'])['InformantID'].nunique().reset_index()
    total_participants.columns = ['item', 'group', 'total_participants']
    
    # Merge participant information
    if 'mode' in rating_data.columns:
        rating_data = rating_data.merge(participant_counts, on=['item', 'group', 'rating'], how='left')
        rating_data = rating_data.merge(total_participants, on=['item', 'group'], how='left')
    else:
        rating_data = rating_data.merge(participant_counts, on=['item', 'group', 'rating'], how='left')
        rating_data = rating_data.merge(total_participants, on=['item', 'group'], how='left')
    
    # Merge with meta information to get sentences and other details
    try:
        if pairs:
            meta_cols = ['item_pair','item', 'feature', 'variant_detail', 'group_finegrained', 'feature_ewave']
            item_col = 'item_pair'
        else:
            meta_cols = ['question_code','item', 'feature', 'variant_detail', 'group_finegrained', 'feature_ewave']
            item_col = 'question_code'
            if 'sentence' in meta.columns:
                meta_cols.append('sentence')
        
        # Get available columns from meta and check if item_col exists
        available_meta_cols = [col for col in meta_cols if col in meta.columns]
        if available_meta_cols and item_col in meta.columns:
            meta_subset = meta[available_meta_cols + [item_col]].drop_duplicates()
            meta_subset = meta_subset.loc[:, ~meta_subset.columns.duplicated()]
            rating_data = rating_data.merge(
                meta_subset, 
                left_on='item', 
                right_on=item_col, 
                how='left'
            )
            if not pairs:
                # rename item_x and item_y
                rating_data = rating_data.rename(columns={'item_x': 'item', 'item_y': 'sentence'})
            else:
                rating_data = rating_data.rename(columns={'item_x': 'item', 'item_y': 'sentence'})
    except Exception as e:
        print(f"Warning: Could not merge meta information: {e}")
        # Continue without meta information if merge fails
    
    # Sort items by specified criteria
    if sortby == "alpha":
        # Use natural sorting for item labels like A1, A2, ..., A10, A11, etc.
        import re
        def natural_key(s):
            return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]
        item_means_df = pd.DataFrame({'item': melted_df['item'].unique()})
        item_means_df['item_sort'] = item_means_df['item'].apply(natural_key)
        sorted_items = item_means_df.sort_values(by='item_sort', ascending=False)['item'].tolist()
    elif sortby == "sd":
        item_stats = melted_df.groupby('item')['rating'].agg(['mean', 'std']).reset_index()
        sorted_items = item_stats.sort_values(by='std', ascending=False)['item'].tolist()
    else:  # sortby == "mean" or default
        item_means = melted_df.groupby('item')['rating'].mean().sort_values(ascending=True)
        sorted_items = item_means.index.tolist()
    
    # Get unique groups and check if we exceed 150 bars
    groups = list(reversed(sort_groups_for_plot(rating_data['group'].unique(), groupby)))
    total_bars = len(sorted_items) * len(groups)
    
    max_bars = 275
    if total_bars > max_bars:
        # Return warning plot
        fig = go.Figure()
        fig.add_annotation(
            text=f"Too many bars to display ({total_bars} > {max_bars}).<br>"
                 f"Please reduce the number of items or use fewer groups.<br>"
                 f"Items: {len(sorted_items)}, Groups: {len(groups)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="red"),
            align="center"
        )
        fig.update_layout(
            title="Too Many Bars - Please Reduce Selection",
            template='simple_white',
            height=400
        )
        return fig
    
    # Create figure based on number of modes
    if len(modes) <= 1 or 'mode' not in melted_df.columns:
        fig = go.Figure()
        
        # Create separate bars for each group-item combination
        groups = list(reversed(sort_groups_for_plot(rating_data['group'].unique(), groupby)))
        
        # Calculate spacing between items and groups
        item_positions = {}
        current_pos = 0
        
        for item in sorted_items:
            item_positions[item] = {}
            for i, group in enumerate(groups):
                item_positions[item][group] = current_pos + i * 0.8  # Space groups within each item
            current_pos += len(groups) + 1  # Space between items
        
        # Create y-axis labels and tick positions
        y_labels = []
        y_positions = []
        
        for item in sorted_items:
            for group in groups:
                y_labels.append(f"{item} - {group}")
                y_positions.append(item_positions[item][group])
        
        # Create diverging stacked bars
        if pairs:
            # For pairs: negative ratings (left side), neutral split, positive ratings (right side)
            negative_ratings = [r for r in rating_range if r < 0]
            positive_ratings = [r for r in rating_range if r > 0]
            neutral_rating = 0
            
            # Plot neutral rating left half first (closest to center)
            neutral_x_left = []
            neutral_x_right = []
            y_values_neutral = []
            neutral_custom_data = []
            
            for item in sorted_items:
                for group in groups:
                    group_item_data = rating_data[
                        (rating_data['rating'] == neutral_rating) & 
                        (rating_data['group'] == group) & 
                        (rating_data['item'] == item)
                    ]
                    
                    if len(group_item_data) > 0:
                        percentage = group_item_data['percentage'].iloc[0]
                        participant_count = group_item_data['participant_count'].iloc[0] if 'participant_count' in group_item_data.columns else 0
                        sentence = group_item_data['sentence'].iloc[0] if 'sentence' in group_item_data.columns else "N/A"
                        feature = group_item_data['feature'].iloc[0] if 'feature' in group_item_data.columns else "N/A"
                    else:
                        percentage = 0
                        participant_count = 0
                        sentence = "N/A"
                        feature = "N/A"
                        
                    half_percentage = percentage / 2
                    
                    neutral_x_left.append(-half_percentage)
                    neutral_x_right.append(half_percentage)
                    y_values_neutral.append(item_positions[item][group])
                    neutral_custom_data.append([percentage, participant_count, item, group, sentence, feature])
            
            # Add left half of neutral (closest to center on left side)
            fig.add_trace(go.Bar(
                x=neutral_x_left,
                y=y_values_neutral,
                name='Rating 0 (left)',
                marker_color=rating_colors[neutral_rating],
                orientation='h',
                showlegend=False,  # Don't show in legend to avoid confusion
                hovertemplate='<br>'.join([
                    'Rating 0 (Neutral): %{customdata[0]:.1f}% (total)',
                    'Item: %{customdata[2]}',
                    'Group: %{customdata[3]}',
                    'Participants: %{customdata[1]}',
                    'Sentence: %{customdata[4]}',
                    'Feature: %{customdata[5]}'
                ]) + '<extra></extra>',
                customdata=neutral_custom_data
            ))
            
            # Plot negative ratings (left side) - reversed order so -1 is closest to center
            for rating in reversed(negative_ratings):  # This makes -1, -2, -3, -4, -5 order
                x_values = []
                y_values = []
                custom_data = []
                
                for item in sorted_items:
                    for group in groups:
                        group_item_data = rating_data[
                            (rating_data['rating'] == rating) & 
                            (rating_data['group'] == group) & 
                            (rating_data['item'] == item)
                        ]
                        
                        if len(group_item_data) > 0:
                            percentage = group_item_data['percentage'].iloc[0]
                            participant_count = group_item_data['participant_count'].iloc[0] if 'participant_count' in group_item_data.columns else 0
                            sentence = group_item_data['sentence'].iloc[0] if 'sentence' in group_item_data.columns else "N/A"
                            feature = group_item_data['feature'].iloc[0] if 'feature' in group_item_data.columns else "N/A"
                        else:
                            percentage = 0
                            participant_count = 0
                            sentence = "N/A"
                            feature = "N/A"
                        
                        # Make negative ratings appear on the left (negative x)
                        x_values.append(-percentage)
                        y_values.append(item_positions[item][group])
                        custom_data.append([abs(percentage), participant_count, item, group, sentence, feature])
                
                fig.add_trace(go.Bar(
                    x=x_values,
                    y=y_values,
                    name=f'Rating {rating}',
                    marker_color=rating_colors[rating],
                    orientation='h',
                    legendrank=rating + 5,  # This controls legend order (convert -5 to 0, -4 to 1, etc.)
                    hovertemplate='<br>'.join([
                        f'Rating {rating}: %{{customdata[0]:.1f}}%',
                        'Item: %{customdata[2]}',
                        'Group: %{customdata[3]}',
                        'Participants: %{customdata[1]}',
                        'Sentence: %{customdata[4]}',
                        'Feature: %{customdata[5]}'
                    ]) + '<extra></extra>',
                    customdata=custom_data
                ))
            
            # Add right half of neutral
            fig.add_trace(go.Bar(
                x=neutral_x_right,
                y=y_values_neutral,
                name='Rating 0 (Neutral)',
                marker_color=rating_colors[neutral_rating],
                orientation='h',
                legendrank=5,  # This controls legend order (neutral rating = 0, so 0 + 5 = 5)
                hovertemplate='<br>'.join([
                    'Rating 0 (Neutral): %{customdata[0]:.1f}% (total)',
                    'Item: %{customdata[2]}',
                    'Group: %{customdata[3]}',
                    'Participants: %{customdata[1]}',
                    'Sentence: %{customdata[4]}',
                    'Feature: %{customdata[5]}'
                ]) + '<extra></extra>',
                customdata=neutral_custom_data
            ))
            
            # Plot positive ratings (right side)  
            for rating in positive_ratings:
                x_values = []
                y_values = []
                custom_data = []
                
                for item in sorted_items:
                    for group in groups:
                        group_item_data = rating_data[
                            (rating_data['rating'] == rating) & 
                            (rating_data['group'] == group) & 
                            (rating_data['item'] == item)
                        ]
                        
                        if len(group_item_data) > 0:
                            percentage = group_item_data['percentage'].iloc[0]
                            participant_count = group_item_data['participant_count'].iloc[0] if 'participant_count' in group_item_data.columns else 0
                            sentence = group_item_data['sentence'].iloc[0] if 'sentence' in group_item_data.columns else "N/A"
                            feature = group_item_data['feature'].iloc[0] if 'feature' in group_item_data.columns else "N/A"
                        else:
                            percentage = 0
                            participant_count = 0
                            sentence = "N/A"
                            feature = "N/A"
                        
                        x_values.append(percentage)
                        y_values.append(item_positions[item][group])
                        custom_data.append([percentage, participant_count, item, group, sentence, feature])
                
                fig.add_trace(go.Bar(
                    x=x_values,
                    y=y_values,
                    name=f'Rating {rating}',
                    marker_color=rating_colors[rating],
                    orientation='h',
                    legendrank=rating + 5,  # This controls legend order (convert 1 to 6, 2 to 7, etc.)
                    hovertemplate='<br>'.join([
                        f'Rating {rating}: %{{customdata[0]:.1f}}%',
                        'Item: %{customdata[2]}',
                        'Group: %{customdata[3]}',
                        'Participants: %{customdata[1]}',
                        'Sentence: %{customdata[4]}',
                        'Feature: %{customdata[5]}'
                    ]) + '<extra></extra>',
                    customdata=custom_data
                ))
        else:
            # For normal ratings: 0-2 on left, 3-5 on right
            if use_perceptual_scale:
                left_ratings = [0, 11, 27]
                right_ratings = [67, 81, 100]
                rating_names = {
                    0:   'No-one (0%)',
                    11:  'Few (11%)',
                    27:  'Some (27%)',
                    67:  'Many (67%)',
                    81:  'Most (81%)',
                    100: 'Everyone (100%)'
                }
            else:
                left_ratings = [0, 1, 2]
                right_ratings = [3, 4, 5]
                # Define descriptive rating names
                rating_names = {
                    0: 'No-one',
                    1: 'Few', 
                    2: 'Some',
                    3: 'Many',
                    4: 'Most',
                    5: 'Everyone'
                }
            
            # Plot left side ratings (0-2) - reversed order so 2 is closest to center
            for rating in reversed(left_ratings):  # This makes 2, 1, 0 order
                x_values = []
                y_values = []
                custom_data = []
                
                for item in sorted_items:
                    for group in groups:
                        group_item_data = rating_data[
                            (rating_data['rating'] == rating) & 
                            (rating_data['group'] == group) & 
                            (rating_data['item'] == item)
                        ]
                        
                        if len(group_item_data) > 0:
                            percentage = group_item_data['percentage'].iloc[0]
                            participant_count = group_item_data['participant_count'].iloc[0] if 'participant_count' in group_item_data.columns else 0
                            sentence = group_item_data['sentence'].iloc[0] if 'sentence' in group_item_data.columns else "N/A"
                            feature = group_item_data['feature'].iloc[0] if 'feature' in group_item_data.columns else "N/A"
                        else:
                            percentage = 0
                            participant_count = 0
                            sentence = "N/A"
                            feature = "N/A"
                        
                        # Make left ratings appear on the left (negative x)
                        x_values.append(-percentage)
                        y_values.append(item_positions[item][group])
                        custom_data.append([abs(percentage), participant_count, item, group, sentence, feature])
                
                fig.add_trace(go.Bar(
                    x=x_values,
                    y=y_values,
                    name=rating_names[rating],
                    marker_color=rating_colors[rating],
                    orientation='h',
                    legendrank=rating,  # This controls legend order
                    hovertemplate='<br>'.join([
                        f'{rating_names[rating]}: %{{customdata[0]:.1f}}%',
                        'Item: %{customdata[2]}',
                        'Group: %{customdata[3]}',
                        'Participants: %{customdata[1]}',
                        'Sentence: %{customdata[4]}',
                        'Feature: %{customdata[5]}'
                    ]) + '<extra></extra>',
                    customdata=custom_data
                ))
            
            # Plot right side ratings (3-5)
            for rating in right_ratings:
                x_values = []
                y_values = []
                custom_data = []
                
                for item in sorted_items:
                    for group in groups:
                        group_item_data = rating_data[
                            (rating_data['rating'] == rating) & 
                            (rating_data['group'] == group) & 
                            (rating_data['item'] == item)
                        ]
                        
                        if len(group_item_data) > 0:
                            percentage = group_item_data['percentage'].iloc[0]
                            participant_count = group_item_data['participant_count'].iloc[0] if 'participant_count' in group_item_data.columns else 0
                            sentence = group_item_data['sentence'].iloc[0] if 'sentence' in group_item_data.columns else "N/A"
                            feature = group_item_data['feature'].iloc[0] if 'feature' in group_item_data.columns else "N/A"
                        else:
                            percentage = 0
                            participant_count = 0
                            sentence = "N/A"
                            feature = "N/A"
                        
                        x_values.append(percentage)
                        y_values.append(item_positions[item][group])
                        custom_data.append([percentage, participant_count, item, group, sentence, feature])
                
                fig.add_trace(go.Bar(
                    x=x_values,
                    y=y_values,
                    name=rating_names[rating],
                    marker_color=rating_colors[rating],
                    orientation='h',
                    legendrank=rating,  # This controls legend order
                    hovertemplate='<br>'.join([
                        f'{rating_names[rating]}: %{{customdata[0]:.1f}}%',
                        'Item: %{customdata[2]}',
                        'Group: %{customdata[3]}',
                        'Participants: %{customdata[1]}',
                        'Sentence: %{customdata[4]}',
                        'Feature: %{customdata[5]}'
                    ]) + '<extra></extra>',
                    customdata=custom_data
                ))
        
        # Add vertical line at x=0 for orientation
        fig.add_vline(x=0, line_width=2, line_dash="dash", line_color="black", opacity=0.7)
        
        fig.update_layout(
            barmode='relative',  # Changed from 'stack' to 'relative' for diverging bars
            title='Diverging Rating Distribution by Group and Item',
            xaxis_title='← Lower Ratings | Higher Ratings →' if not pairs else '← Written Preference | Spoken Preference →',
            yaxis_title='Items by Group',
            template='simple_white',
            height=max(600, len(sorted_items) * len(groups) * 25),
            showlegend=True,
            legend=dict(
                traceorder='normal'  # This will order legend items by their order of creation
            ),
            yaxis=dict(
                tickmode='array',
                tickvals=y_positions,
                ticktext=y_labels,
                tickfont=dict(size=10)
            ),
            xaxis=dict(
                range=[-100, 100],  # Set symmetrical range
                tickformat='.0f',
                side='bottom'
            ),
            xaxis2=dict(
                range=[-100, 100],  # Set symmetrical range
                tickformat='.0f',
                side='top',
                overlaying='x',
                showgrid=False
            )
        )
        
    else:
        # Create subplots for multiple modes (columns instead of rows for rotation)
        fig = make_subplots(
            rows=1, cols=len(modes),
            subplot_titles=[mode.title() for mode in sorted(modes)],
            shared_yaxes=True
        )
        
        groups = list(reversed(sort_groups_for_plot(rating_data['group'].unique(), groupby)))
        
        # Calculate spacing for each subplot
        item_positions = {}
        current_pos = 0
        
        for item in sorted_items:
            item_positions[item] = {}
            for i, group in enumerate(groups):
                item_positions[item][group] = current_pos + i * 0.8
            current_pos += len(groups) + 1
        
        # Create y-axis labels
        y_labels = []
        y_positions = []
        
        for item in sorted_items:
            for group in groups:
                y_labels.append(f"{item} - {group}")
                y_positions.append(item_positions[item][group])
        
        for col, mode in enumerate(sorted(modes), 1):
            mode_data = rating_data[rating_data['mode'] == mode]
            
            if pairs:
                # For pairs: negative ratings (left side), neutral split, positive ratings (right side)
                negative_ratings = [r for r in rating_range if r < 0]
                positive_ratings = [r for r in rating_range if r > 0]
                neutral_rating = 0
                
                # Plot neutral rating (split in half)
                neutral_x_left = []
                neutral_x_right = []
                y_values_neutral = []
                
                for item in sorted_items:
                    for group in groups:
                        group_item_data = mode_data[
                            (mode_data['rating'] == neutral_rating) & 
                            (mode_data['group'] == group) & 
                            (mode_data['item'] == item)
                        ]
                        
                        percentage = group_item_data['percentage'].iloc[0] if len(group_item_data) > 0 else 0
                        half_percentage = percentage / 2
                        
                        neutral_x_left.append(-half_percentage)
                        neutral_x_right.append(half_percentage)
                        y_values_neutral.append(item_positions[item][group])
                
                # Add left half of neutral
                fig.add_trace(go.Bar(
                    x=neutral_x_left,
                    y=y_values_neutral,
                    name='Rating 0 (left)' if col == 1 else None,
                    marker_color=rating_colors[neutral_rating],
                    orientation='h',
                    showlegend=False,  # Don't show in legend
                    hovertemplate='Rating 0 (Neutral): %{customdata:.1f}% (total)<br>' +
                                 f'{mode.title()}: %{{text}}<extra></extra>',
                    customdata=[abs(x) * 2 for x in neutral_x_left],
                    text=[f"{item} - {group}" for item in sorted_items for group in groups]
                ), row=1, col=col)

                # Stack negative ratings outward from the neutral segment.
                for rating in reversed(negative_ratings):
                    x_values = []
                    y_values = []

                    for item in sorted_items:
                        for group in groups:
                            group_item_data = mode_data[
                                (mode_data['rating'] == rating) &
                                (mode_data['group'] == group) &
                                (mode_data['item'] == item)
                            ]

                            percentage = group_item_data['percentage'].iloc[0] if len(group_item_data) > 0 else 0
                            x_values.append(-percentage)
                            y_values.append(item_positions[item][group])

                    fig.add_trace(go.Bar(
                        x=x_values,
                        y=y_values,
                        name=f'Rating {rating}' if col == 1 else None,
                        marker_color=rating_colors[rating],
                        orientation='h',
                        showlegend=(col == 1),
                        hovertemplate=f'Rating {rating}: %{{customdata:.1f}}%<br>' +
                                     f'{mode.title()}: %{{text}}<extra></extra>',
                        customdata=[abs(x) for x in x_values],
                        text=[f"{item} - {group}" for item in sorted_items for group in groups]
                    ), row=1, col=col)
                
                # Add right half of neutral
                fig.add_trace(go.Bar(
                    x=neutral_x_right,
                    y=y_values_neutral,
                    name='Rating 0 (Neutral)' if col == 1 else None,
                    marker_color=rating_colors[neutral_rating],
                    orientation='h',
                    showlegend=(col == 1),
                    hovertemplate='Rating 0 (Neutral): %{customdata:.1f}% (total)<br>' +
                                 f'{mode.title()}: %{{text}}<extra></extra>',
                    customdata=[x * 2 for x in neutral_x_right],
                    text=[f"{item} - {group}" for item in sorted_items for group in groups]
                ), row=1, col=col)
                
                # Plot positive ratings (right side)
                for rating in positive_ratings:
                    x_values = []
                    y_values = []
                    
                    for item in sorted_items:
                        for group in groups:
                            group_item_data = mode_data[
                                (mode_data['rating'] == rating) & 
                                (mode_data['group'] == group) & 
                                (mode_data['item'] == item)
                            ]
                            
                            percentage = group_item_data['percentage'].iloc[0] if len(group_item_data) > 0 else 0
                            x_values.append(percentage)
                            y_values.append(item_positions[item][group])
                    
                    fig.add_trace(go.Bar(
                        x=x_values,
                        y=y_values,
                        name=f'Rating {rating}' if col == 1 else None,
                        marker_color=rating_colors[rating],
                        orientation='h',
                        showlegend=(col == 1),
                        hovertemplate=f'Rating {rating}: %{{x:.1f}}%<br>' +
                                     f'{mode.title()}: %{{text}}<extra></extra>',
                        text=[f"{item} - {group}" for item in sorted_items for group in groups]
                    ), row=1, col=col)
            else:
                # For normal ratings: 0-2 on left, 3-5 on right
                left_ratings = rating_range[:3]
                right_ratings = rating_range[3:]
                
                # Plot left side ratings (0-2) - reversed order so 2 is closest to center
                for rating in reversed(left_ratings):  # This makes 2, 1, 0 order
                    x_values = []
                    y_values = []
                    
                    for item in sorted_items:
                        for group in groups:
                            group_item_data = mode_data[
                                (mode_data['rating'] == rating) & 
                                (mode_data['group'] == group) & 
                                (mode_data['item'] == item)
                            ]
                            
                            percentage = group_item_data['percentage'].iloc[0] if len(group_item_data) > 0 else 0
                            x_values.append(-percentage)
                            y_values.append(item_positions[item][group])
                    
                    fig.add_trace(go.Bar(
                        x=x_values,
                        y=y_values,
                        name=f'Rating {rating}' if col == 1 else None,
                        marker_color=rating_colors[rating],
                        orientation='h',
                        showlegend=(col == 1),
                        hovertemplate=f'Rating {rating}: %{{customdata:.1f}}%<br>' +
                                     f'{mode.title()}: %{{text}}<extra></extra>',
                        customdata=[abs(x) for x in x_values],
                        text=[f"{item} - {group}" for item in sorted_items for group in groups]
                    ), row=1, col=col)
                
                # Plot right side ratings (3-5)
                for rating in right_ratings:
                    x_values = []
                    y_values = []
                    
                    for item in sorted_items:
                        for group in groups:
                            group_item_data = mode_data[
                                (mode_data['rating'] == rating) & 
                                (mode_data['group'] == group) & 
                                (mode_data['item'] == item)
                            ]
                            
                            percentage = group_item_data['percentage'].iloc[0] if len(group_item_data) > 0 else 0
                            x_values.append(percentage)
                            y_values.append(item_positions[item][group])
                    
                    fig.add_trace(go.Bar(
                        x=x_values,
                        y=y_values,
                        name=f'Rating {rating}' if col == 1 else None,
                        marker_color=rating_colors[rating],
                        orientation='h',
                        showlegend=(col == 1),
                        hovertemplate=f'Rating {rating}: %{{x:.1f}}%<br>' +
                                     f'{mode.title()}: %{{text}}<extra></extra>',
                        text=[f"{item} - {group}" for item in sorted_items for group in groups]
                    ), row=1, col=col)
            
            # Add vertical line at x=0 for each subplot
            fig.add_vline(x=0, line_width=2, line_dash="dash", line_color="black", opacity=0.7, row=1, col=col)
        
        fig.update_layout(
            barmode='relative',
            title='Diverging Rating Distribution by Mode, Group and Item',
            template='simple_white',
            height=max(800, len(sorted_items) * len(groups) * 30)
        )
        
        # Update x-axes for all subplots
        for col in range(1, len(modes) + 1):
            fig.update_xaxes(
                title_text='← Lower Ratings | Higher Ratings →' if not pairs else '← Written | Spoken →', 
                range=[-100, 100],
                tickformat='.0f',
                row=1, col=col
            )
        
        # Update Y-axis for first column only
        fig.update_yaxes(
            title_text='Items by Group',
            tickmode='array',
            tickvals=y_positions,
            ticktext=y_labels,
            tickfont=dict(size=10),
            row=1, col=1
        )
    
    split_modes = len(modes) > 1 and 'mode' in melted_df.columns
    median_label = (
        "Median difference (spoken - written)" if pairs else
        "Median rating (perceptual %)" if use_perceptual_scale else
        "Median rating"
    )
    for col, mode in enumerate(sorted(modes) if split_modes else [None], 1):
        mode_data = melted_df[melted_df['mode'] == mode] if split_modes else melted_df
        for (item, group), responses in mode_data.groupby(['item', 'group'], sort=False):
            ratings = responses['rating']
            if pairs:
                left_count = (ratings < 0).sum() + (ratings == 0).sum() / 2
            else:
                left_count = (ratings < rating_range[3]).sum()
            # The x-axis measures response share, so the 50th percentile is halfway
            # across the bar, offset by the share drawn left of zero.
            x_position = 50 - 100 * left_count / len(ratings)
            mode_text = f"<br>Mode: {mode.title()}" if mode is not None else ""
            trace = go.Scatter(
                x=[x_position],
                y=[item_positions[item][group]],
                mode='markers',
                marker=dict(symbol='circle', size=8, color='white',
                            line=dict(color='black', width=1)),
                customdata=[[item, group, f"{ratings.median():g}", len(ratings)]],
                hovertemplate=(
                    "50th percentile<br>"
                    f"{median_label}: %{{customdata[2]}}<br>"
                    "Item: %{customdata[0]}<br>Group: %{customdata[1]}"
                    f"{mode_text}<br>Responses: %{{customdata[3]}}"
                    "<br>Includes ratings hidden via the legend<extra></extra>"
                ),
                name="Median (50th percentile)",
                showlegend=False,
            )
            if split_modes:
                fig.add_trace(trace, row=1, col=col)
            else:
                fig.add_trace(trace)
    
    return fig

def create_normal_plot_rotated(df, items, modes, groupby, variety_color_map, pairs, meandf, use_perceptual_scale=False):
    """Create normal plot with 90-degree rotation (items on Y-axis)"""
    
    Rating_map={'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}

    if use_perceptual_scale and not pairs:
        x_range = PERCEPTUAL_SCALE_RANGE
        x_tickvals = PERCEPTUAL_SCALE_TICKS
        x_ticktext = PERCEPTUAL_SCALE_LABELS
        x_title = 'Rating % (average + 95% CI)'
    else:
        x_range = [0, 5.1]
        x_tickvals = [0, 1, 2, 3, 4, 5]
        x_ticktext = [Rating_map[str(i)] for i in range(6)]
        x_title = 'Rating (average + 95% CI)'

    if len(modes) == 1 and not pairs:
        # Single mode plot - rotated
        plot_groups = sorted(df['group'].unique())
        fig = go.Figure()
        
        for plot_group in plot_groups:
            tempDF = df[df['group'] == plot_group]
            
            # Get color for this group if we're grouping by variety
            color = None
            if variety_color_map:
                color = variety_color_map.get(plot_group, None)
            
            # Create rotated scatter plot (Y = items, X = mean)
            fig.add_trace(
                go.Scatter(
                    y=tempDF['item'],  # Items on Y-axis
                    x=tempDF['mean'],  # Mean on X-axis
                    name=str(plot_group),
                    mode="markers",
                    marker=dict(color=color) if color else None,
                    error_x=dict(  # Error bars now horizontal
                        type='data',
                        symmetric=False,
                        array=tempDF['upper_ci'],
                        arrayminus=tempDF['lower_ci']
                    ),
                    customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                    hovertemplate='<br>'.join([
                        'Item: %{customdata[0]}',
                        'Group: %{customdata[1]}',
                        'Avg rating: %{customdata[2]:.2f}',
                        'Number of participants: %{customdata[3]}',
                        'Sentence: %{customdata[4]}',
                        'Item name: %{customdata[5]}',
                        'Item group: %{customdata[6]}',
                        'Ewave feature: %{customdata[7]}',
                        'Twin item: %{customdata[8]}'
                    ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']) else None,
                    hoverinfo='text'
                )
            )
        
        # Update layout for rotated plot
        fig.update_layout(
            xaxis_title=x_title,
            yaxis_title='Grammatical item',
            template='simple_white',
            height=max(400, len(meandf) * 15),  # Adjust height based on number of items
            xaxis2=dict(
                fixedrange=True,
                range=x_range,
                tickvals=x_tickvals,
                ticktext=x_ticktext if not pairs else None,
                side='top',
                overlaying='x',
                showgrid=False
            )
        )
        
        # Update axes
        fig.update_xaxes(
            fixedrange=True,
            range=x_range,
            tickvals=x_tickvals,
            ticktext=x_ticktext if not pairs else None,
            mirror='ticks',  # Mirror ticks to top
            ticks='outside'
        )
        
        # Create custom y-axis labels with pair information and mode
        item_order = list(reversed(meandf['item'].tolist()))  # Reverse for top-to-bottom order
        custom_labels = []
        
        for item in item_order:
            # Get item data to check for twin
            item_data = df[df['item'] == item]
            if not item_data.empty:
                twin_item = item_data['also_in_item'].iloc[0] if 'also_in_item' in item_data.columns else None
                mode = item_data['section'].iloc[0] if 'section' in item_data.columns else ""
                
                # Format mode with proper capitalization
                mode_formatted = mode.capitalize() if mode else ""
                
                if pd.notna(twin_item) and twin_item != '':
                    # Item has a twin - check mode to determine order
                    if mode.lower() == 'spoken':
                        # For spoken items: spoken-written format
                        custom_labels.append(f"{item}-{twin_item}: {mode_formatted}")
                    else:
                        # For written items: spoken-written format (twin first)
                        custom_labels.append(f"{twin_item}-{item}: {mode_formatted}")
                else:
                    # No twin - format as "G26: Written" 
                    custom_labels.append(f"{item}: {mode_formatted}")
            else:
                # Fallback if no data found
                custom_labels.append(item)
        
        # Set custom y-axis labels
        fig.update_yaxes(
            tickmode='array',
            tickvals=item_order,
            ticktext=custom_labels
        )
        
    elif len(modes) == 1 and pairs:
        # Single mode pairs plot - rotated
        plot_groups = sorted(df['group'].unique())
        fig = go.Figure()
        
        for plot_group in plot_groups:
            tempDF = df[df['group'] == plot_group]
            
            # Get color for this group if we're grouping by variety
            color = None
            if variety_color_map:
                color = variety_color_map.get(plot_group, None)
            
            # Create rotated scatter plot (Y = items, X = mean)
            fig.add_trace(
                go.Scatter(
                    y=tempDF['item'],  # Items on Y-axis
                    x=tempDF['mean'],  # Mean on X-axis
                    name=str(plot_group),
                    mode="markers",
                    marker=dict(color=color) if color else None,
                    error_x=dict(  # Error bars now horizontal
                        type='data',
                        symmetric=False,
                        array=tempDF['upper_ci'],
                        arrayminus=tempDF['lower_ci']
                    ),
                    customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']] if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                    hovertemplate='<br>'.join([
                        'Item: %{customdata[0]}',
                        'Group: %{customdata[1]}',
                        'Avg difference: %{customdata[2]:.2f}',
                        'Number of participants: %{customdata[3]}',
                        'Sentence: %{customdata[4]}',
                        'Item name: %{customdata[5]}',
                        'Item group: %{customdata[6]}',
                        'Ewave feature: %{customdata[7]}'
                    ]) if all(col in tempDF.columns for col in ['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave']) else None,
                    hoverinfo='text'
                )
            )
        
        # Update layout for rotated pairs plot
        fig.update_layout(
            xaxis_title='Average difference in rating (spoken - written) + 95% CI',
            yaxis_title='Grammatical item',
            template='simple_white',
            height=max(400, len(meandf) * 15),  # Adjust height based on number of items
            xaxis2=dict(
                fixedrange=True,
                range=[-5.5, 5.5],
                tickvals=[-5,-4,-3,-2,-1, 0, 1, 2, 3, 4, 5],
                ticktext=['Written','-4','-3','-2','-1','Neutral','1','2','3','4','Spoken'],
                side='top',
                overlaying='x',
                showgrid=False
            )
        )
        
        # Update axes for pairs data (-5 to 5 range)
        fig.update_xaxes(
            fixedrange=True,
            range=[-5.5, 5.5],
            tickvals=[-5,-4,-3,-2,-1, 0, 1, 2, 3, 4, 5],
            ticktext=['Written','-4','-3','-2','-1','Neutral','1','2','3','4','Spoken'],
            mirror='ticks',  # Mirror ticks to top
            ticks='outside'
        )
        
        # Add vertical line at x=0 for pairs
        fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray", opacity=0.7)
        
        # Set item order on Y-axis
        fig.update_yaxes(
            categoryorder='array',
            categoryarray=list(reversed(meandf['item'].tolist()))  # Reverse for top-to-bottom order
        )
        
    elif len(modes) > 1:
        # Multiple modes - group twin items together
        plot_groups = sorted(df['group'].unique())
        
        # Group items by their twin pairs from also_in_item column
        # Use the meandf order which already accounts for sorting
        item_pairs = {}
        standalone_items = set()
        ordered_items = meandf['item'].tolist()  # Use sorted order from meandf
        
        for item in ordered_items:
            item_data = df[df['item'] == item]
            if not item_data.empty:
                twin_item = item_data['also_in_item'].iloc[0] if 'also_in_item' in item_data.columns else None
                
                if pd.notna(twin_item) and twin_item != '' and twin_item in df['item'].unique():
                    # Create a sorted pair key to avoid duplicates
                    pair_key = tuple(sorted([item, twin_item]))
                    if pair_key not in item_pairs:
                        item_pairs[pair_key] = True
                else:
                    standalone_items.add(item)
        
        # Create y-position mapping for grouped display following sort order
        # Twin items are displayed separately but grouped together
        y_positions = {}
        y_labels = []
        current_pos = 0
        processed_items = set()
        
        # Process items in the order they appear in meandf (which reflects sorting)
        for item in ordered_items:
            if item in processed_items:
                continue
                
            # Check if this item has a twin
            twin_item = None
            item_data = df[df['item'] == item]
            if not item_data.empty:
                potential_twin = item_data['also_in_item'].iloc[0] if 'also_in_item' in item_data.columns else None
                if pd.notna(potential_twin) and potential_twin != '' and potential_twin in ordered_items:
                    twin_item = potential_twin
            
            if twin_item:
                # This is a twin pair - display as separate entries but grouped together
                # Determine which is spoken and which is written by checking modes in df
                item_modes = df[df['item'] == item]['mode'].unique()
                twin_modes = df[df['item'] == twin_item]['mode'].unique()
                
                # Order: spoken first, then written
                if 'spoken' in item_modes:
                    spoken_item, written_item = item, twin_item
                elif 'spoken' in twin_modes:
                    spoken_item, written_item = twin_item, item
                else:
                    # If neither is clearly spoken, use alphabetical order
                    spoken_item, written_item = sorted([item, twin_item])
                
                # Add spoken item first
                y_labels.append(f"{spoken_item} - spoken")
                y_positions[spoken_item] = current_pos
                current_pos += 1
                
                # Add written item second (grouped closely)
                y_labels.append(f"{written_item} - written")
                y_positions[written_item] = current_pos
                current_pos += 1
                
                processed_items.add(item)
                processed_items.add(twin_item)
            else:
                # Standalone item - determine its mode for labeling
                item_modes = df[df['item'] == item]['mode'].unique()
                mode_suffix = f" - {item_modes[0]}" if len(item_modes) == 1 else ""
                y_labels.append(f"{item}{mode_suffix}")
                y_positions[item] = current_pos
                processed_items.add(item)
                current_pos += 1
        
        # Create single plot instead of subplots
        fig = go.Figure()
        
        # Define mode colors
        mode_colors = {'spoken': '#1f77b4', 'written': '#ff7f0e'}
        
        for mode in sorted(modes):
            for plot_group in plot_groups:
                tempDF = df[(df['group'] == plot_group) & (df['mode'] == mode)]
                
                if tempDF.empty:
                    continue
                
                # Get color for this group if we're grouping by variety
                base_color = None
                if variety_color_map:
                    base_color = variety_color_map.get(plot_group, None)
                if base_color is None:
                    base_color = mode_colors.get(mode.lower(), '#1f77b4')
                
                # Map items to their y-positions
                y_vals = [y_positions[item] for item in tempDF['item']]
                
                fig.add_trace(
                    go.Scatter(
                        y=y_vals,  # Use mapped positions
                        x=tempDF['mean'],  # Mean on X-axis
                        name=f"{plot_group} ({mode})",
                        mode="markers",
                        marker=dict(
                            color=base_color,
                            symbol='circle' if mode.lower() == 'spoken' else 'diamond',
                            size=8
                        ),
                        error_x=dict(  # Error bars now horizontal
                            type='data',
                            symmetric=False,
                            array=tempDF['upper_ci'],
                            arrayminus=tempDF['lower_ci']
                        ),
                        customdata=tempDF[['item','group','mean','count','sentence','variant_detail','group_finegrained','feature_ewave','also_in_item']],
                        hovertemplate='<br>'.join([
                            'Item: %{customdata[0]}',
                            'Group: %{customdata[1]}',
                            'Mode: ' + mode,
                            'Avg rating: %{customdata[2]:.2f}',
                            'Number of participants: %{customdata[3]}',
                            'Sentence: %{customdata[4]}',
                            'Item name: %{customdata[5]}',
                            'Item group: %{customdata[6]}',
                            'Ewave feature: %{customdata[7]}',
                            'Twin item: %{customdata[8]}'
                        ]), 
                        hoverinfo='text'
                    )
                )
        
        fig.update_layout(
            xaxis_title=x_title,
            yaxis_title='Grammatical item',
            template='simple_white',
            height=max(600, len(y_labels) * 25)
        )
        
        # Update x-axis
        fig.update_xaxes(
            fixedrange=True,
            range=x_range,
            tickvals=x_tickvals,
            ticktext=x_ticktext if not pairs else None,
            mirror='ticks',  # Add ticks on top
            ticks='outside'
        )
        
        # Set custom y-axis with grouped labels
        fig.update_yaxes(
            tickmode='array',
            tickvals=list(range(len(y_labels))),
            ticktext=y_labels,
            title_text='Grammatical item'
        )
    
    return fig


def create_informant_mean_boxplot(df_orig, items, modes, groupby, variety_color_map, pairs, meandf, sortby="mean", use_imputed=True, informants=None, regional_mapping=False, include_ai=False, use_perceptual_scale=False):
    """Create boxplots showing distribution of individual participant means across all items for each mode"""
    
    # Get raw data with individual ratings (not aggregated)
    raw_df = retrieve_data.getGrammarData(imputed=use_imputed, items=items, pairs=pairs, participants=informants, regional_mapping=regional_mapping, include_ai=include_ai)

    # Apply perceptual scale if requested (only for 0-5 raw ratings)
    if use_perceptual_scale and not pairs:
        raw_df = apply_perceptual_scale(raw_df, items)
    
    # Get metadata and merge it to get section information
    if not pairs:
        meta = retrieve_data.getGrammarMeta()
    else:
        meta = retrieve_data.getGrammarMeta(type='item_pairs')
    
    # Apply same grouping logic as main function
    if groupby == "variety":
        raw_df['group'] = raw_df['MainVariety']
    elif groupby == "vtype" or groupby == "vtype_balanced":
        # Use Variety_Type column from database
        raw_df['group'] = raw_df['Variety_Type'].fillna("Other")
        raw_df = raw_df[~raw_df['group'].isin(["Other", "UNCLEAR"])]
    elif groupby == "gender":
        raw_df['group'] = raw_df['Gender']
    
    # Melt the data to get individual responses
    info_cols = ['InformantID', 'group']
    
    melted_df = raw_df.melt(id_vars=info_cols, value_vars=items, var_name='item', value_name='rating')
    melted_df['rating'] = pd.to_numeric(melted_df['rating'], errors='coerce')
    melted_df = melted_df.dropna(subset=['rating'])
    
    # Merge with metadata to get section information
    if not pairs:
        melted_df = melted_df.merge(meta, left_on='item', right_on='question_code', how='left')
        # After merge, the original 'item' column might be renamed or duplicated
        # Ensure we have a clean 'item' column for counting
        if 'item_x' in melted_df.columns:
            melted_df['item'] = melted_df['item_x']
        elif 'question_code' in melted_df.columns and 'item' not in melted_df.columns:
            melted_df['item'] = melted_df['question_code']
    else:
        melted_df = melted_df.merge(meta, left_on='item', right_on='item_pair', how='left')
        # After merge, the original 'item' column might be renamed or duplicated
        if 'item_x' in melted_df.columns:
            melted_df['item'] = melted_df['item_x']
        elif 'item_pair' in melted_df.columns and 'item' not in melted_df.columns:
            melted_df['item'] = melted_df['item_pair']
    
    # Add mode column from section
    if 'section' in melted_df.columns:
        melted_df['mode'] = melted_df['section'].str.lower()
    else:
        melted_df['mode'] = 'single'
    
    # Get the actual modes from the data
    actual_modes = melted_df['mode'].unique()
    
    # Calculate individual participant means across ALL items for each mode (not per item)
    if len(actual_modes) > 1:
        # For multi-mode: calculate means across all items for each participant-group-mode combination
        participant_means = melted_df.groupby(['InformantID', 'group', 'mode'])['rating'].mean().reset_index()
        participant_means.rename(columns={'rating': 'participant_mean'}, inplace=True)
    else:
        # For single mode: calculate means across all items for each participant-group combination
        participant_means = melted_df.groupby(['InformantID', 'group'])['rating'].mean().reset_index()
        participant_means.rename(columns={'rating': 'participant_mean'}, inplace=True)
        participant_means['mode'] = actual_modes[0] if len(actual_modes) > 0 else 'single'
    
    # Create the plot - always handle both single and multi-mode in a unified way
    fig = go.Figure()
    plot_groups = sorted(participant_means['group'].unique())
    
    # Calculate hover info data - number of items and informants
    # Get unique items per mode for counting - ensure we have the item column
    items_per_mode = melted_df.groupby('mode')['item'].nunique().to_dict()
    informants_per_group_mode = melted_df.groupby(['group', 'mode'])['InformantID'].nunique().reset_index()
    informants_per_group_mode.columns = ['group', 'mode', 'n_informants']
    
    if len(actual_modes) == 1:
        # Single mode - create one boxplot per group (horizontal orientation)
        for i, plot_group in enumerate(plot_groups):
            group_data = participant_means[participant_means['group'] == plot_group]['participant_mean']
            
            # Get hover info for this group
            mode = actual_modes[0]
            n_items = items_per_mode.get(mode, 0)
            n_informants = informants_per_group_mode[
                (informants_per_group_mode['group'] == plot_group) & 
                (informants_per_group_mode['mode'] == mode)
            ]['n_informants'].iloc[0] if len(informants_per_group_mode[
                (informants_per_group_mode['group'] == plot_group) & 
                (informants_per_group_mode['mode'] == mode)
            ]) > 0 else 0
            
            # Get color for this group
            color = None
            if variety_color_map:
                color = variety_color_map.get(plot_group, None)
            
            if not group_data.empty:
                fig.add_trace(
                    go.Box(
                        x=group_data,  # Horizontal orientation: data on x-axis
                        y=[plot_group] * len(group_data),  # Group names on y-axis
                        name=f"{plot_group}",
                        marker_color=color if color else None,
                        boxpoints='outliers',
                        orientation='h',  # Horizontal orientation
                        hovertemplate='<b>%{y}</b><br>' +
                                    'Informants: %{customdata[0]}<br>' +
                                    'Items: %{customdata[1]}<br>' +
                                    'Mean rating: %{x:.2f}<extra></extra>',
                        customdata=[[n_informants, n_items]] * len(group_data)
                    )
                )
        
        fig.update_layout(
            title='Informant means across all selected items',
            xaxis_title='Individual Participant Mean Ratings',
            yaxis_title='Groups',
            template='simple_white',
            height=max(400, len(plot_groups) * 60),
            showlegend=False
        )
        
        # Update x-axis with rating labels
        if pairs:
            # For pairs, use -5 to 5 scale (spoken - written difference)
            fig.update_xaxes(
                tickvals=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
                ticktext=['Written', '-4', '-3', '-2', '-1', 'Neutral', '1', '2', '3', '4', 'Spoken'],
                range=[-5.5, 5.5]
            )
        elif use_perceptual_scale:
            fig.update_xaxes(
                tickvals=PERCEPTUAL_SCALE_TICKS,
                ticktext=PERCEPTUAL_SCALE_LABELS,
                range=PERCEPTUAL_SCALE_RANGE
            )
        else:
            # For regular items, use 0-5 scale
            Rating_map = {'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}
            fig.update_xaxes(
                tickvals=[0, 1, 2, 3, 4, 5],
                ticktext=[Rating_map[str(i)] for i in range(6)],
                range=[0, 5.1]
            )
        
    else:
        # Multi-mode plot - create two boxplots per group (spoken and written)
        mode_colors = {'spoken': '#1f77b4', 'written': '#ff7f0e'}
        
        # Create y-axis positions for grouped boxplots
        y_positions = {}
        y_labels = []
        pos = 0
        
        # Create positions: for each group, place spoken above written
        for group in plot_groups:
            for mode in sorted(actual_modes, reverse=True):  # spoken first, then written
                y_positions[(group, mode)] = pos
                y_labels.append(f"{group} ({mode})")
                pos += 1
        
        for group in plot_groups:
            for mode in sorted(actual_modes, reverse=True):  # spoken first, then written
                mode_data = participant_means[
                    (participant_means['group'] == group) & 
                    (participant_means['mode'] == mode)
                ]['participant_mean']
                
                # Get hover info for this group-mode combination
                n_items = items_per_mode.get(mode, 0)
                n_informants = informants_per_group_mode[
                    (informants_per_group_mode['group'] == group) & 
                    (informants_per_group_mode['mode'] == mode)
                ]['n_informants'].iloc[0] if len(informants_per_group_mode[
                    (informants_per_group_mode['group'] == group) & 
                    (informants_per_group_mode['mode'] == mode)
                ]) > 0 else 0
                
                # Get color - prefer variety color, fallback to mode color
                color = None
                if variety_color_map:
                    color = variety_color_map.get(group, None)
                if color is None:
                    color = mode_colors.get(mode, '#1f77b4')
                
                if not mode_data.empty:
                    fig.add_trace(
                        go.Box(
                            x=mode_data,  # Horizontal orientation: data on x-axis
                            y=[y_positions[(group, mode)]] * len(mode_data),  # Position on y-axis
                            name=f"{group} ({mode})",
                            marker_color=color,
                            boxpoints='outliers',
                            orientation='h',  # Horizontal orientation
                            showlegend=True,
                            hovertemplate='<b>%{fullData.name}</b><br>' +
                                        'Informants: %{customdata[0]}<br>' +
                                        'Items: %{customdata[1]}<br>' +
                                        'Mean rating: %{x:.2f}<extra></extra>',
                            customdata=[[n_informants, n_items]] * len(mode_data)
                        )
                    )
        
        fig.update_layout(
            title='Informant means across all selected items by mode',
            xaxis_title='Individual Participant Mean Ratings',
            yaxis_title='Groups and Modes',
            template='simple_white',
            height=max(600, len(y_labels) * 40),
            yaxis=dict(
                tickmode='array',
                tickvals=list(range(len(y_labels))),
                ticktext=y_labels
            )
        )
        
        # Update x-axis with rating labels
        if pairs:
            # For pairs, use -5 to 5 scale (spoken - written difference)
            fig.update_xaxes(
                tickvals=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
                ticktext=['Written', '-4', '-3', '-2', '-1', 'Neutral', '1', '2', '3', '4', 'Spoken'],
                range=[-5.5, 5.5]
            )
        elif use_perceptual_scale:
            fig.update_xaxes(
                tickvals=PERCEPTUAL_SCALE_TICKS,
                ticktext=PERCEPTUAL_SCALE_LABELS,
                range=PERCEPTUAL_SCALE_RANGE
            )
        else:
            # For regular items, use 0-5 scale
            Rating_map = {'0':'No-one','1':'Few','2':'Some','3':'Many','4':'Most','5':'Everyone'}
            fig.update_xaxes(
                tickvals=[0, 1, 2, 3, 4, 5],
                ticktext=[Rating_map[str(i)] for i in range(6)],
                range=[0, 5.1]
            )
    
    return fig

def create_correlation_matrix_plot(df, items, informants, pairs=False, use_imputed=False, include_ai=False):
    """Create a correlation matrix heatmap for grammar items"""
    import plotly.express as px
    import plotly.graph_objects as go
    import numpy as np
    
    # Get the data in wide format (participants as rows, items as columns)
    df_wide = retrieve_data.getGrammarData(imputed=use_imputed, items=items, participants=informants, pairs=pairs, include_ai=include_ai)
    
    if df_wide.empty:
        return getEmptyPlot("No data available for correlation matrix")
    
    # Select only the grammar item columns for correlation
    item_columns = [col for col in df_wide.columns if col in items]
    
    if len(item_columns) < 2:
        return getEmptyPlot("At least 2 items are required for correlation matrix")
    
    # Get meta data for sorting and hover information
    if not pairs:
        meta = retrieve_data.getGrammarMeta()
    else:
        meta = retrieve_data.getGrammarMeta(type='item_pairs')
    
    # Create a mapping from item to variant_detail and sentence for hover info
    item_info = {}
    for item in item_columns:
        meta_row = meta[meta['question_code'] == item]
        if not meta_row.empty:
            variant_detail = meta_row['variant_detail'].iloc[0] if 'variant_detail' in meta.columns else ""
            sentence = meta_row['item'].iloc[0] if 'item' in meta.columns else ""
            item_info[item] = {
                'variant_detail': variant_detail if pd.notna(variant_detail) else "",
                'sentence': sentence if pd.notna(sentence) else ""
            }
        else:
            item_info[item] = {'variant_detail': "", 'sentence': ""}
    
    # Sort items by variant_detail
    sorted_items = sorted(item_columns, key=lambda x: (item_info[x]['variant_detail'], x))
    
    # Convert item columns to numeric, handling "ND" and missing values
    # This is essential when use_imputed=False, as data may contain "ND" strings
    df_numeric = df_wide[sorted_items].copy()
    for col in sorted_items:
        df_numeric[col] = pd.to_numeric(df_numeric[col], errors='coerce')
    
    # Check if we have enough valid data for correlation
    valid_counts = df_numeric.notna().sum()
    if (valid_counts < 2).any():
        insufficient_items = valid_counts[valid_counts < 2].index.tolist()
        return getEmptyPlot(f"Insufficient valid data for correlation. Items with < 2 valid values: {', '.join(insufficient_items)}")
    
    # Calculate correlation matrix with sorted items (uses pairwise complete observations)
    # Spearman rank correlation is appropriate for ordinal Likert-scale data (0-5)
    correlation_data = df_numeric.corr(method='spearman')
    
    # Create hover text with item information
    hover_text = []
    for i, y_item in enumerate(sorted_items):
        hover_row = []
        for j, x_item in enumerate(sorted_items):
            corr_value = correlation_data.iloc[i, j]
            y_info = item_info[y_item]
            x_info = item_info[x_item]
            
            hover_text_cell = (
                f"<b>X-axis:</b> {x_item}<br>"
                f"<b>X-item:</b> {x_info['variant_detail']}<br>"
                f"<b>X-sentence:</b> {x_info['sentence']}<br>"
                f"<b>Y-axis:</b> {y_item}<br>"
                f"<b>Y-item:</b> {y_info['variant_detail']}<br>"
                f"<b>Y-sentence:</b> {y_info['sentence']}<br>"
                f"<b>Correlation:</b> {corr_value:.3f}"
            )
            hover_row.append(hover_text_cell)
        hover_text.append(hover_row)
    
    # Create the heatmap
    fig = go.Figure(data=go.Heatmap(
        z=correlation_data.values,
        x=sorted_items,
        y=sorted_items,
        colorscale='RdBu',
        zmid=0,
        zmin=-1,
        zmax=1,
        text=np.round(correlation_data.values, 2),
        texttemplate="%{text}",
        textfont={"size": 10},
        hovertemplate="%{customdata}<extra></extra>",
        customdata=hover_text
    ))
    
    fig.update_layout(
        title="Correlation Matrix of Grammar Items (sorted by variant detail)",
        xaxis_title="Grammar Items",
        yaxis_title="Grammar Items",
        height=max(600, len(sorted_items) * 25),
        width=max(600, len(sorted_items) * 25),
        template="simple_white"
    )
    
    # Rotate x-axis labels for better readability
    fig.update_xaxes(tickangle=45)
    
    return fig


def create_twin_correlation_plot(informants, items, groupby="variety", sortby="mean", use_imputed=False, regional_mapping=False, include_ai=False):
    """Create a twin correlation plot showing, for every item pair, the Spearman
    rank correlation between spoken and written ratings (computed across
    participants within each group).  Spearman is used because the items are
    rated on an ordinal Likert scale (0-5).

    The Y-axis lists item pairs, the X-axis shows Spearman ρ, and the grouping
    variable (variety / variety-type / gender) is indicated by colour.  Dots of
    the same group are connected with a thin line.

    Parameters
    ----------
    informants : list
        List of participant IDs.
    items : list
        List of item-pair codes (e.g. ``'A1-G21'``).
    groupby : str
        Grouping variable: ``'variety'``, ``'vtype'``, or ``'gender'``.
    sortby : str
        Sort criterion for the Y-axis: ``'mean'`` (mean *r* across groups),
        ``'sd'`` (SD of *r* across groups), or ``'alpha'`` (alphabetical).
    use_imputed : bool
        Whether to use imputed data.
    regional_mapping : bool
        Whether regional mapping is enabled.

    Returns
    -------
    go.Figure
    """
    import plotly.graph_objects as go
    import numpy as np
    from scipy import stats

    balanced_informants = get_balanced_informants(informants, groupby)

    # Determine raw item columns from the selected item pairs.
    spoken_items = []
    written_items = []
    pair_labels = []
    for pair in items:
        parts = pair.split('-')
        if len(parts) == 2:
            spoken_items.append(parts[0])
            written_items.append(parts[1])
            pair_labels.append(pair)

    all_raw_items = list(set(spoken_items + written_items))

    data = retrieve_data.getGrammarData(
        imputed=use_imputed,
        participants=balanced_informants,
        items=all_raw_items,
        pairs=False,
        regional_mapping=regional_mapping,
        include_ai=include_ai
    )

    if data.empty:
        return getEmptyPlot("No data available for the selected participants and items.")

    # Fetch item-pair metadata for hover info
    meta = retrieve_data.getGrammarMeta(type='item_pairs')

    # Assign grouping column
    if groupby == "variety":
        data['group'] = data['MainVariety']
        variety_color_map = retrieve_data.get_color_for_variety(type="grammar")
    elif groupby in ("vtype", "vtype_balanced"):
        # Use Variety_Type column from database
        data['group'] = data['Variety_Type'].fillna("Other")
        data = data[~data['group'].isin(["Other", "UNCLEAR"])]
        variety_color_map = None
    elif groupby == "gender":
        data['group'] = data['Gender']
        variety_color_map = None
    else:
        data['group'] = data['MainVariety']
        variety_color_map = None

    # For every (item-pair, group) compute Spearman ρ across participants.
    rows = []
    for sp, wr, pair_label in zip(spoken_items, written_items, pair_labels):
        if sp not in data.columns or wr not in data.columns:
            continue

        # Look up metadata for this pair
        meta_row = meta[meta['item_pair'] == pair_label]
        if not meta_row.empty:
            sentence = str(meta_row['item'].iloc[0]) if 'item' in meta_row.columns else 'N/A'
            variant_detail = str(meta_row['variant_detail'].iloc[0]) if 'variant_detail' in meta_row.columns else 'N/A'
            group_finegrained = str(meta_row['group_finegrained'].iloc[0]) if 'group_finegrained' in meta_row.columns else 'N/A'
            feature_ewave = str(meta_row['feature_ewave'].iloc[0]) if 'feature_ewave' in meta_row.columns else 'N/A'
        else:
            sentence = 'N/A'
            variant_detail = 'N/A'
            group_finegrained = 'N/A'
            feature_ewave = 'N/A'

        for group_name, group_df in data.groupby('group'):
            sp_vals = pd.to_numeric(group_df[sp], errors='coerce')
            wr_vals = pd.to_numeric(group_df[wr], errors='coerce')
            valid = sp_vals.notna() & wr_vals.notna()
            n = valid.sum()
            if n >= 3:
                r, p = stats.spearmanr(sp_vals[valid], wr_vals[valid])
            else:
                r, p = np.nan, np.nan
            rows.append({
                'item_pair': pair_label,
                'group': group_name,
                'correlation': r,
                'p_value': p,
                'n_participants': int(n),
                'sentence': sentence,
                'variant_detail': variant_detail,
                'group_finegrained': group_finegrained,
                'feature_ewave': feature_ewave,
            })

    result_df = pd.DataFrame(rows).dropna(subset=['correlation'])

    if result_df.empty:
        return getEmptyPlot("Not enough data to compute twin correlations.")

    # Determine Y-axis order by aggregating across groups per item pair.
    pair_stats = result_df.groupby('item_pair')['correlation'].agg(['mean', 'std']).reset_index()
    if sortby == "alpha":
        import re
        def _natural_key(s):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]
        pair_stats['_sort'] = pair_stats['item_pair'].apply(_natural_key)
        pair_stats = pair_stats.sort_values('_sort', ascending=False).drop(columns='_sort')
    elif sortby == "sd":
        pair_stats = pair_stats.sort_values('std', ascending=False)
    else:  # "mean"
        pair_stats = pair_stats.sort_values('mean', ascending=True)

    ordered_pairs = pair_stats['item_pair'].tolist()

    # Sort result_df rows so that each group's trace follows the ordered_pairs
    result_df['item_pair'] = pd.Categorical(result_df['item_pair'], categories=ordered_pairs, ordered=True)
    result_df = result_df.sort_values('item_pair')

    # Build figure – one trace per group for a shared legend.
    fig = go.Figure()
    legend_groups = sort_groups_for_plot(list(result_df['group'].unique()), groupby)

    for group_name in legend_groups:
        grp_df = result_df[result_df['group'] == group_name]
        if grp_df.empty:
            continue
        color = None
        if variety_color_map:
            color = variety_color_map.get(group_name, None)

        legend_rank = legend_groups.index(group_name) if group_name in legend_groups else 999

        fig.add_trace(go.Scatter(
            x=grp_df['correlation'],
            y=grp_df['item_pair'],
            mode='markers+lines',
            name=str(group_name),
            marker=dict(color=color) if color else None,
            line=dict(width=0.7, color=color) if color else dict(width=0.7),
            legendrank=legend_rank,
            customdata=grp_df[['item_pair', 'group', 'correlation', 'n_participants',
                               'sentence', 'variant_detail', 'group_finegrained',
                               'feature_ewave']].values,
            hovertemplate='<br>'.join([
                'Item pair: %{customdata[0]}',
                'Group: %{customdata[1]}',
                'Spearman ρ: %{customdata[2]:.4f}',
                'Participants: %{customdata[3]}',
                'Sentence: %{customdata[4]}',
                'Item name: %{customdata[5]}',
                'Item group: %{customdata[6]}',
                'Ewave feature: %{customdata[7]}'
            ]),
            hoverinfo='text'
        ))

    fig.update_layout(
        xaxis_title='Spearman ρ (spoken vs. written ratings across participants)',
        yaxis_title='Twin item pair',
        template='simple_white',
        height=max(400, len(ordered_pairs) * 28),
        xaxis=dict(range=[-1.05, 1.05]),
        yaxis=dict(
            categoryorder='array',
            categoryarray=ordered_pairs
        ),
        showlegend=True
    )

    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray", opacity=0.5)

    return fig


def create_twin_correlation_dataframe(informants, items, groupby="variety", sortby="mean", use_imputed=False, regional_mapping=False, include_ai=False):
    """Return the DataFrame used to build the twin correlation plot.

    This mirrors the logic in ``create_twin_correlation_plot`` but returns the
    result table instead of a figure, for use in data downloads.

    Returns
    -------
    pd.DataFrame with columns: item_pair, group, correlation, p_value, n_participants
    """
    import numpy as np
    from scipy import stats

    balanced_informants = get_balanced_informants(informants, groupby)

    spoken_items = []
    written_items = []
    pair_labels = []
    for pair in items:
        parts = pair.split('-')
        if len(parts) == 2:
            spoken_items.append(parts[0])
            written_items.append(parts[1])
            pair_labels.append(pair)

    all_raw_items = list(set(spoken_items + written_items))

    data = retrieve_data.getGrammarData(
        imputed=use_imputed,
        participants=balanced_informants,
        items=all_raw_items,
        pairs=False,
        regional_mapping=regional_mapping,
        include_ai=include_ai
    )

    if data.empty:
        return pd.DataFrame(columns=['item_pair', 'group', 'correlation', 'p_value', 'n_participants'])

    if groupby == "variety":
        data['group'] = data['MainVariety']
    elif groupby in ("vtype", "vtype_balanced"):
        # Use Variety_Type column from database
        data['group'] = data['Variety_Type'].fillna("Other")
        data = data[~data['group'].isin(["Other", "UNCLEAR"])]
    elif groupby == "gender":
        data['group'] = data['Gender']
    else:
        data['group'] = data['MainVariety']

    rows = []
    for sp, wr, pair_label in zip(spoken_items, written_items, pair_labels):
        if sp not in data.columns or wr not in data.columns:
            continue
        for group_name, group_df in data.groupby('group'):
            sp_vals = pd.to_numeric(group_df[sp], errors='coerce')
            wr_vals = pd.to_numeric(group_df[wr], errors='coerce')
            valid = sp_vals.notna() & wr_vals.notna()
            n = valid.sum()
            if n >= 3:
                r, p = stats.spearmanr(sp_vals[valid], wr_vals[valid])
            else:
                r, p = np.nan, np.nan
            rows.append({
                'item_pair': pair_label,
                'group': group_name,
                'correlation': r,
                'p_value': p,
                'n_participants': int(n)
            })

    result_df = pd.DataFrame(rows).dropna(subset=['correlation'])

    # Sort by item pair using the same logic as the plot
    if not result_df.empty:
        pair_stats = result_df.groupby('item_pair')['correlation'].agg(['mean', 'std']).reset_index()
        if sortby == "alpha":
            import re
            def _natural_key(s):
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]
            pair_stats['_sort'] = pair_stats['item_pair'].apply(_natural_key)
            pair_stats = pair_stats.sort_values('_sort').drop(columns='_sort')
        elif sortby == "sd":
            pair_stats = pair_stats.sort_values('std', ascending=False)
        else:
            pair_stats = pair_stats.sort_values('mean', ascending=True)
        ordered_pairs = pair_stats['item_pair'].tolist()
        result_df['item_pair'] = pd.Categorical(result_df['item_pair'], categories=ordered_pairs, ordered=True)
        result_df = result_df.sort_values(['item_pair', 'group'])

    return result_df.reset_index(drop=True)


def create_missing_values_heatmap(items, informants, pairs=False, sortby="mean", use_imputed=False, regional_mapping=False, include_ai=False):
    """Create a heatmap showing percentage of missing values per variety and item
    
    Args:
        items: List of grammar items to analyze
        informants: List of participant IDs
        pairs: Whether to use item pairs
        sortby: Sorting method ('mean', 'sd', 'alpha')
        use_imputed: Whether to use imputed data (typically False to show actual missing values)
        regional_mapping: Whether to apply regional mapping to England participants
    """
    import plotly.graph_objects as go
    import numpy as np
    
    # Get data based on use_imputed parameter
    df_wide = retrieve_data.getGrammarData(imputed=use_imputed, items=items, participants=informants, pairs=pairs, regional_mapping=regional_mapping, include_ai=include_ai)
    
    if df_wide.empty:
        return getEmptyPlot("No data available for missing values heatmap")
    
    # Get meta data for item information
    if not pairs:
        meta = retrieve_data.getGrammarMeta()
        item_col = 'question_code'
    else:
        meta = retrieve_data.getGrammarMeta(type='item_pairs')
        item_col = 'item_pair'
    
    # Select only the grammar item columns
    item_columns = [col for col in df_wide.columns if col in items]
    
    if len(item_columns) == 0:
        return getEmptyPlot("No items found in data")
    
    # Get varieties
    varieties = sorted(df_wide['MainVariety'].unique())
    
    if len(varieties) == 0:
        return getEmptyPlot("No varieties found in data")
    
    # Calculate missing percentage for each variety-item combination
    missing_data = []
    for variety in varieties:
        variety_df = df_wide[df_wide['MainVariety'] == variety]
        missing_row = []
        for item in item_columns:
            if item in variety_df.columns:
                total_count = len(variety_df)
                missing_count = variety_df[item].isna().sum() + (variety_df[item] == "ND").sum()
                missing_percentage = (missing_count / total_count * 100) if total_count > 0 else 0
            else:
                missing_percentage = 100  # If item not in data, treat as 100% missing
            missing_row.append(missing_percentage)
        missing_data.append(missing_row)
    
    # Convert to numpy array for heatmap
    missing_array = np.array(missing_data).T  # Transpose so items are on y-axis
    
    # Sort items based on sortby parameter
    if sortby == "alpha":
        # Natural sorting for item labels like A1, A2, ..., A10, A11, etc.
        import re
        def natural_key(s):
            return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]
        sorted_indices = sorted(range(len(item_columns)), key=lambda i: natural_key(item_columns[i]))
    elif sortby == "sd":
        # Sort by standard deviation of missing percentages across varieties
        std_values = np.std(missing_array, axis=1)
        sorted_indices = np.argsort(std_values)[::-1]  # Descending order
    else:  # sortby == "mean" or default
        # Sort by mean missing percentage across varieties
        mean_values = np.mean(missing_array, axis=1)
        sorted_indices = np.argsort(mean_values)  # Ascending order
    
    # Apply sorting
    sorted_items = [item_columns[i] for i in sorted_indices]
    sorted_missing_array = missing_array[sorted_indices, :]
    
    # Create hover text with item information
    hover_text = []
    for i, item in enumerate(sorted_items):
        hover_row = []
        meta_row = meta[meta[item_col] == item]
        if not meta_row.empty:
            variant_detail = meta_row['variant_detail'].iloc[0] if 'variant_detail' in meta.columns else ""
            sentence = meta_row['item'].iloc[0] if 'item' in meta.columns else ""
            feature = meta_row['feature'].iloc[0] if 'feature' in meta.columns else ""
        else:
            variant_detail = ""
            sentence = ""
            feature = ""
        
        for j, variety in enumerate(varieties):
            missing_pct = sorted_missing_array[i, j]
            variety_df = df_wide[df_wide['MainVariety'] == variety]
            total_participants = len(variety_df)
            missing_participants = int(variety_df[item].isna().sum() + (variety_df[item] == "ND").sum()) if item in variety_df.columns else total_participants
            
            hover_text_cell = (
                f"<b>Item:</b> {item}<br>"
                f"<b>Feature:</b> {feature}<br>"
                f"<b>Sentence:</b> {sentence}<br>"
                f"<b>Variety:</b> {variety}<br>"
                f"<b>Missing:</b> {missing_pct:.1f}%<br>"
                f"<b>Participants:</b> {missing_participants}/{total_participants}"
            )
            hover_row.append(hover_text_cell)
        hover_text.append(hover_row)
    
    # Create the heatmap
    fig = go.Figure(data=go.Heatmap(
        z=sorted_missing_array,
        x=varieties,
        y=sorted_items,
        colorscale='Reds',
        zmin=0,
        zmax=100,
        text=np.round(sorted_missing_array, 1),
        texttemplate="%{text}%",
        textfont={"size": 9},
        hovertemplate="%{customdata}<extra></extra>",
        customdata=hover_text,
        colorbar=dict(title="Missing %")
    ))
    
    # Update title to reflect whether imputed data is used
    data_type = "Imputed Data" if use_imputed else "Raw Data"
    fig.update_layout(
        title=f"Missing Values Heatmap - {data_type} (% of participants with missing data)",
        xaxis_title="Variety",
        yaxis_title="Grammar Items",
        height=max(600, len(sorted_items) * 20),
        width=max(800, len(varieties) * 60),
        template="simple_white"
    )
    
    # Rotate x-axis labels for better readability
    fig.update_xaxes(tickangle=45)
    
    return fig



def create_export_log_grammar(participants, items, result, use_imputed, pairs, 
                               regional_mapping, include_sociodem, include_item_meta, export_format):
    """
    Generate a log file for grammar data exports.
    
    Parameters:
    -----------
    participants : list
        List of participant IDs
    items : list
        List of item codes
    result : pd.DataFrame
        The exported data frame
    use_imputed : bool
        Whether imputed data was used
    pairs : bool
        Whether item pairs mode is enabled
    regional_mapping : bool
        Whether regional mapping is enabled
    include_sociodem : bool
        Whether sociodemographic data is included
    include_item_meta : bool
        Whether item metadata is included (transposed format)
    export_format : str
        Description of the export format
    
    Returns:
    --------
    str : The log file content
    """
    from datetime import datetime
    from version import __version__
    
    log_content = f"""BSLVC Grammar Data Export Log
==================================

Export Information:
-------------------
Export Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Application Version: {__version__}
Database Version: {retrieve_data.get_database_version()}

Export Settings:
----------------
Data Format: {export_format}
Include Sociodemographic Data: {"Yes" if include_sociodem else "No"}
Include Item Metadata: {"Yes" if include_item_meta else "No"}
Imputed Data: {"Yes" if use_imputed else "No"}
Item Pairs Mode: {"Yes (spoken-written difference)" if pairs else "No (raw ratings)"}
Regional Mapping: {"Enabled (England split into North/South)" if regional_mapping else "Disabled"}

Data Selection:
---------------
Number of Participants: {len(participants)}
Number of Items: {len(items)}

Participant IDs ({len(participants)} total):
{", ".join(sorted(participants))}

Item Codes ({len(items)} total):
{", ".join(sorted(items))}

Data Dimensions:
----------------
Rows: {result.shape[0]}
Columns: {result.shape[1]}
"""
    return log_content


def create_export_log_distance_matrix(participants, items, distance_df, distance_metric, 
                                       standardize, pairs, regional_mapping):
    """
    Generate a log file for distance matrix exports.
    
    Parameters:
    -----------
    participants : list
        List of participant IDs
    items : list
        List of item codes
    distance_df : pd.DataFrame
        The distance matrix
    distance_metric : str
        Distance metric used
    standardize : bool
        Whether standardization was applied
    pairs : bool
        Whether item pairs mode is enabled
    regional_mapping : bool
        Whether regional mapping is enabled
    
    Returns:
    --------
    str : The log file content
    """
    from datetime import datetime
    from version import __version__
    
    log_content = f"""BSLVC Distance Matrix Export Log
=====================================

Export Information:
-------------------
Export Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Application Version: {__version__}
Database Version: {retrieve_data.get_database_version()}

Analysis Settings:
------------------
Distance Metric: {distance_metric}
Normalization: {standardize if standardize not in (False, None, True) else ('Z-Score row-wise' if standardize else 'None')}
Item Pairs Mode: {"Enabled (spoken-written difference)" if pairs else "Disabled (raw ratings)"}
Imputed Data: Always True (required for distance matrix)
Regional Mapping: {"Enabled (England split into North/South)" if regional_mapping else "Disabled"}

Data Selection:
---------------
Number of Participants: {len(participants)}
Number of Items: {len(items)}

Participant IDs ({len(participants)} total):
{", ".join(sorted(participants))}

Item Codes ({len(items)} total):
{", ".join(sorted(items))}

"""
    return log_content


def create_zip_download(base_filename, csv_content, log_content):
    """
    Create a ZIP file containing CSV data and log file for download.
    
    Parameters:
    -----------
    base_filename : str
        Base filename (without extension) for the files
    csv_content : str
        CSV file content as string
    log_content : str
        Log file content as string
    
    Returns:
    --------
    dict : Download dictionary with base64-encoded ZIP content
    """
    import zipfile
    import io
    import base64
    
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add data CSV
        zip_file.writestr(f"{base_filename}.csv", csv_content)
        # Add log file
        zip_file.writestr(f"{base_filename}_log.txt", log_content)
    
    zip_buffer.seek(0)
    zip_content = base64.b64encode(zip_buffer.getvalue()).decode('utf-8')
    
    return dict(
        content=zip_content,
        filename=f"{base_filename}.zip",
        base64=True
    )


# ============================================================================
# DATA TRANSFORMATION UTILITIES (Phase 2)
# ============================================================================

def remove_sensitive_columns(data):
    """
    Remove sensitive columns from data for privacy protection.
    
    Parameters:
    -----------
    data : pd.DataFrame
        The data frame to clean
    
    Returns:
    --------
    pd.DataFrame : Data with sensitive columns removed
    """
    sensitive_cols = ['NameSchool', 'signature', 'CommentsTimeline']
    return data.drop(columns=[col for col in sensitive_cols if col in data.columns])


def transpose_grammar_data_with_metadata(data, item_cols, item_meta, item_meta_cols, 
                                          participant_cols, include_sociodem):
    """
    Transpose grammar data with items as rows and participants as columns.
    Optionally includes sociodemographic metadata as header rows.
    
    Parameters:
    -----------
    data : pd.DataFrame
        The grammar data with participants as rows
    item_cols : list
        List of item columns to transpose
    item_meta : pd.DataFrame
        Item metadata dataframe
    item_meta_cols : list
        Columns to include from item metadata
    participant_cols : list
        List of participant metadata columns
    include_sociodem : bool
        Whether to include sociodemographic data as header rows
    
    Returns:
    --------
    pd.DataFrame : Transposed data with optional metadata rows
    """
    # Create item metadata subset
    item_meta_subset = item_meta[[col for col in item_meta_cols if col in item_meta.columns]]
    
    # Transpose the ratings data (items become rows, participants become columns)
    ratings_only = data[item_cols].copy()
    ratings_only.index = data['InformantID']
    ratings_transposed = ratings_only.T
    ratings_transposed['item_code'] = ratings_transposed.index
    ratings_transposed = ratings_transposed.reset_index(drop=True)
    
    # Merge item metadata with transposed ratings
    result = item_meta_subset.merge(ratings_transposed, on='item_code', how='right')
    
    if include_sociodem:
        # Add participant metadata as header rows
        sociodem_to_include = [col for col in participant_cols if col != 'InformantID']
        
        # Create participant info dictionary
        participant_info = data[['InformantID'] + sociodem_to_include].set_index('InformantID').to_dict('index')
        
        # Build header rows
        header_rows = []
        for var in sociodem_to_include:
            row_dict = {col: '' for col in result.columns}
            row_dict['item_code'] = f'[{var}]'
            for participant_id in ratings_transposed.columns:
                if participant_id != 'item_code' and participant_id in participant_info:
                    row_dict[participant_id] = participant_info[participant_id].get(var, '')
            header_rows.append(row_dict)
        
        # Combine header rows with data
        header_df = pd.DataFrame(header_rows)
        result = pd.concat([header_df, result], ignore_index=True)
    
    return result

def generate_dynamic_presets(meta_df):
    """
    Generate item presets dynamically from meta data columns.
    Creates grouped presets based on section, group_finegrained, and feature_ewave.
    
    Parameters:
    -----------
    meta_df : pd.DataFrame
        Grammar items metadata with question_code and grouping columns
    
    Returns:
    --------
    list : List of preset dictionaries with 'label' and 'value' keys
    """
    presets = []
    
    # Base presets
    presets.extend([
        {'label':'Top 15 spoken','value':['A8','B14','B22','C12','D1','D4','D22','E11','E12','E18','E19','F22','F2','F12','F20']},
    ])
    
    # Dynamic presets from section column (Mode: prefix)
    if 'section' in meta_df.columns:
        section_groups = meta_df.groupby('section', observed=True)['question_code'].apply(list).to_dict()
        for section, codes in sorted(section_groups.items()):
            if section and pd.notna(section):
                presets.append({
                    'label': f'Mode: {section}',
                    'value': codes
                })
    
    # Dynamic presets from group_finegrained column (Group: prefix)
    if 'group_finegrained' in meta_df.columns:
        group_groups = meta_df.groupby('group_finegrained', observed=True)['question_code'].apply(list).to_dict()
        for group, codes in sorted(group_groups.items()):
            if group and pd.notna(group) and group.strip():
                presets.append({
                    'label': f'Group: {group}',
                    'value': codes
                })
    
    # Dynamic presets from feature_ewave column (eWAVE: prefix)
    if 'feature_ewave' in meta_df.columns:
        ewave_groups = meta_df.groupby('feature_ewave', observed=True)['question_code'].apply(list).to_dict()
        for feature, codes in sorted(ewave_groups.items()):
            if feature and pd.notna(feature) and feature.strip():
                presets.append({
                    'label': f'eWAVE: {feature}',
                    'value': codes
                })
    
    return presets


def build_preset_multiselect_data(presets):
    """
    Build MultiSelect data with proper grouping structure for dmc.MultiSelect.
    Organizes presets into categories: Manual, Mode, Group, eWAVE.
    
    Parameters:
    -----------
    presets : list
        List of preset dictionaries with 'label' and 'value' keys
    
    Returns:
    --------
    list : Grouped data structure for dmc.MultiSelect
    """
    # Organize presets into groups
    groups = {
        'Manual presets': [],
        'Mode presets': [],
        'Group presets': [],
        'eWAVE feature groups': [],
        'Other': []
    }
    
    for p in presets:
        label = p.get('label')
        value = p.get('label')
        item = {'label': label, 'value': value}
        
        # Categorize into appropriate group
        if label.startswith('Mode:'):
            groups['Mode presets'].append(item)
        elif label.startswith('Group:'):
            groups['Group presets'].append(item)
        elif label.startswith('eWAVE:'):
            groups['eWAVE feature groups'].append(item)
        else:
            # Everything else goes to Manual presets (e.g., "Top 15 spoken")
            groups['Manual presets'].append(item)
    
    # Build the grouped data structure for dmc.MultiSelect
    data = []
    for group_name in ['Manual presets', 'Mode presets', 'Group presets', 'eWAVE feature groups', 'Other']:
        if groups[group_name]:  # Only add non-empty groups
            data.append({
                'group': group_name,
                'items': groups[group_name]
            })
    
    return data


def expand_presets_to_items(selected_preset_labels, presets_list):
    """
    Expand a list of selected preset labels into a unioned list of item codes.
    
    Parameters:
    -----------
    selected_preset_labels : list
        List of selected preset labels
    presets_list : list
        List of all available preset dictionaries
    
    Returns:
    --------
    list : Sorted unique list of item codes from all selected presets
    """
    if not selected_preset_labels:
        return []
    
    selected_items = []
    for lbl in selected_preset_labels:
        match = next((p for p in presets_list if p['label'] == lbl), None)
        if match:
            selected_items.extend(match.get('value', []))
    # Return unique sorted list
    return sorted(list(set(selected_items)))


def create_participant_group_mapping(data):
    """
    Create a CSV mapping of participants to their MainVariety groups.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data containing InformantID and MainVariety columns
    
    Returns:
    --------
    str : CSV content with InformantID, MainVariety, and MainVariety_Original
    """
    columns = ['InformantID', 'MainVariety']
    if 'MainVariety_Original' in data.columns:
        columns.append('MainVariety_Original')
    mapping_df = data[columns].drop_duplicates().sort_values('MainVariety')
    return mapping_df.to_csv(index=False)


def create_sociodemographic_summary(data):
    """
    Create a long-format sociodemographic summary per MainVariety group.
    
    Format:
    MainVariety,Variable,Value,Frequency
    Germany,Gender,Male,25
    Germany,Gender,Female,20
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data containing sociodemographic columns
    
    Returns:
    --------
    str : CSV content in long format
    """
    # Define sociodemographic variables to summarize
    sociodem_vars = [
        'Age', 'Gender', 'MainVariety_Original',
        'AdditionalVarieties', 'YearsLivedInMainVariety', 'RatioMainVariety', 'CountryCollection',
        'Nationality', 'EthnicSelfID', 'CountryID',
        'LanguageHome', 'LanguageFather', 'LanguageMothe',
        'Qualifications', 'QualiMother', 'QualiFather', 'QualiPartner',
        'PrimarySchool', 'SecondarySchool'
    ]
    
    # Filter to available columns
    available_vars = [var for var in sociodem_vars if var in data.columns]
    
    # Define which variables should be treated as numeric (summary statistics instead of frequencies)
    numeric_vars = ['Age', 'YearsLivedInMainVariety', 'RatioMainVariety']
    
    summary_rows = []
    
    for variety in sorted(data['MainVariety'].unique()):
        variety_data = data[data['MainVariety'] == variety]
        
        for var in available_vars:
            if var in numeric_vars:
                # For numeric variables, provide summary statistics instead of frequencies
                numeric_data = pd.to_numeric(variety_data[var], errors='coerce').dropna()
                if len(numeric_data) > 0:
                    summary_rows.append({
                        'MainVariety': variety,
                        'Variable': f'{var}_Mean',
                        'Value': f"{numeric_data.mean():.2f}",
                        'Frequency': len(numeric_data)
                    })
                    summary_rows.append({
                        'MainVariety': variety,
                        'Variable': f'{var}_Median',
                        'Value': f"{numeric_data.median():.2f}",
                        'Frequency': len(numeric_data)
                    })
                    summary_rows.append({
                        'MainVariety': variety,
                        'Variable': f'{var}_StdDev',
                        'Value': f"{numeric_data.std():.2f}",
                        'Frequency': len(numeric_data)
                    })
            else:
                # For categorical variables, provide frequency counts
                value_counts = variety_data[var].value_counts()
                for value, freq in value_counts.items():
                    if pd.notna(value) and value != '':
                        summary_rows.append({
                            'MainVariety': variety,
                            'Variable': var,
                            'Value': str(value),
                            'Frequency': int(freq)
                        })
    
    summary_df = pd.DataFrame(summary_rows)
    return summary_df.to_csv(index=False)


def create_export_log_aggregated_item_data(participants, items, aggregated_df, 
                                           groupby, pairs, 
                                           use_imputed, regional_mapping,
                                           include_sociodem, include_item_meta,
                                           participant_count, variety_counts, ci_method="normal"):
    """
    Generate a log file for aggregated item data exports.
    
    Parameters:
    -----------
    participants : list
        List of participant IDs
    items : list
        List of item codes
    aggregated_df : pd.DataFrame
        The aggregated data frame
    groupby : str
        Grouping method (variety, vtype, gender)
    pairs : bool
        Whether item pairs mode is enabled
    use_imputed : bool
        Whether imputed data was used
    regional_mapping : bool
        Whether regional mapping is enabled
    include_sociodem : bool
        Whether sociodemographic summary is included
    include_item_meta : bool
        Whether item metadata is included
    participant_count : int
        Total number of participants
    variety_counts : dict
        Counts per variety
    
    Returns:
    --------
    str : The log file content
    """
    from datetime import datetime
    from pages.data.confidence_intervals import CI_METHODS
    from version import __version__
    
    log_content = f"""BSLVC Aggregated Item Data Export Log
========================================

Export Information:
-------------------
Export Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Application Version: {__version__}

Data Selection:
---------------
Number of Participants: {participant_count}
Number of Items: {len(items)}
Data Type: {'Imputed' if use_imputed else 'Raw (with missing values)'}
Item Pairs Mode: {'Yes' if pairs else 'No'}
Regional Mapping: {'Yes' if regional_mapping else 'No'}

Analysis Settings:
------------------
Grouping: {groupby}
Confidence Interval Method: {CI_METHODS[ci_method]}

Participant Distribution by Group:
----------------------------------
{chr(10).join(f'{variety}: {count}' for variety, count in sorted(variety_counts.items()))}

Items Included:
---------------
{', '.join(sorted(items))}

Export Contents:
----------------
1. aggregated_data.csv - Mean ratings, median, std, CI, counts, and missing values per item and group
   Columns: item, group, count, mean, median, std, missing_count, lower_ci, upper_ci"""
    
    if include_item_meta:
        log_content += """
   Plus item metadata: sentence, variant_detail, group_finegrained, feature_ewave, etc."""
    
    log_content += """

2. participant_group_mapping.csv - Mapping of participants to their groups
   Columns: InformantID, MainVariety"""
    
    if include_sociodem:
        log_content += """

3. sociodemographic_summary.csv - Summary statistics per group in long format
   Columns: MainVariety, Variable, Value, Frequency
   Includes: Gender, Age, Nationality, Languages, Education, Occupation, etc."""
    
    log_content += f"""

Data Summary:
-------------
Total Rows in Aggregated Data: {len(aggregated_df)}
Groups: {', '.join(sorted(aggregated_df['group'].unique()))}

"""
    
    return log_content


def create_zip_download_multi(base_filename, files_dict, log_content):
    """
    Create a ZIP file containing multiple CSV files and a log file for download.
    
    Parameters:
    -----------
    base_filename : str
        Base filename (without extension) for the ZIP
    files_dict : dict
        Dictionary mapping filenames to their CSV content strings
        Example: {'aggregated_data.csv': csv_content1, 'mapping.csv': csv_content2}
    log_content : str
        Log file content as string
    
    Returns:
    --------
    dict : Download dictionary with base64-encoded ZIP content
    """
    import zipfile
    import io
    import base64
    
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add all CSV files
        for filename, content in files_dict.items():
            zip_file.writestr(filename, content)
        # Add log file
        zip_file.writestr(f"{base_filename}_log.txt", log_content)
    
    zip_buffer.seek(0)
    zip_content = base64.b64encode(zip_buffer.getvalue()).decode('utf-8')
    
    return dict(
        content=zip_content,
        filename=f"{base_filename}.zip",
        base64=True
    )