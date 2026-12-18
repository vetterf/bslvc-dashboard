# Documentation

This document provides technical details about the BSLVC Dashboard and all available functions.

Jump to: [Database version](#database-version) · [Data Overview](#data-overview) · [Grammar](#grammar-analysis-module) · [Lexical](#lexical-analysis-module) · [Data and imputation](#imputed-vs-raw-data-usage) · [Caching](#caching-system).

## User Interface

The user interface of the BSLVC Dashboard is structure into two or three parts, depending on the page:
- The navigation bar at the left side.
- The main window in the middle.
- The options panel in the data analysis modules.

![Overview of the interface](img/UI_overview.png)

The heart of the dashboard are the analysis modules for the grammar and the lexical data. These can be found in the section "Data & Analysis" in the navigation bar. In what follows, you will find a description of all available options in the Dashboard.

![Data and Analysis Navigation](img/UI_data_and_analysis.png)

### Database version

Use **Database version** at the top of the left navigation bar to choose an installed BSLVC release. A new tab defaults to the latest snapshot, currently **BSLVC v.1.4 (20261208)**. The date comes from `DatabaseMetadata.Version` in each SQLite file.

![Database version selector with installed releases](img/UI_database_version.png)

Switching reloads the current page and clears its participant and item selections, plots, and temporary analysis state. The choice is remembered while that tab is open; it does not change the database in other tabs or for other users. Data Overview, Grammar Sets, Lexical Sets, and exports all use the chosen snapshot. Manually saved settings and group color preferences are not deleted.

Docker images and desktop builds include v.1.0, v.1.2, and v.1.3 alongside the latest database. For a local installation, see the [installation instructions](https://github.com/vetterf/bslvc-dashboard#installation).

### Data Overview

The Data Overview page provides statistical summaries and visualizations of the BSLVC dataset, including participant demographics, geographical distribution, the grammatical items, and data completeness metrics.

![Data Overview](img/UI_data_overview.png)

### Grammar Analysis Module

The Grammar Analysis Module allows users to explore grammatical variation across different varieties of English through interactive visualizations and statistical analyses. You can access it by clicking "Grammar Sets" in the navigation.

![Grammar Analysis Module](img/UI_grammar_analysis_module.png)

#### Available Functions

Below is a description of all major buttons and UI elements in the Grammar Analysis module:

#### Main Tabs

The main content in the middle of the dashboard contains multiple tabs.

- **Plot View**: Shows the selected grammar visualization. In Participant Similarity mode, switch between the participant similarity plot, group comparison, and neighbourhood purity views. Group Comparison uses the same settings as the UMAP rendering.
- **Sociodemographic Details**: Displays participant information and summary plots. These plots update automatically upon changing settings in the UI.
- **Grammar Items**: Shows a table of all grammar items and metadata. This table supports dynamic filtering, and can also be used for modifying the selected items in the grammar items tree.

![Tabs in main content](img/UI_tabs_main_view.png)

#### Interactive Plot Controls

All plots in the dashboard are created using Plotly, which provides interactive controls for exploring and manipulating visualizations. These controls appear in a toolbar when you hover over any plot.

![Plotly mode bar](img/UI_plotly_modebar.png)

**Available Controls:**

- **Download plot as SVG**: Save the current view of the plot as a vector image
- **Zoom**: Click and drag to zoom into a specific region of the plot
- **Pan**: Move the plot around after zooming (shift + click and drag, or use the pan tool)
- **Box Select**: Click and drag to select multiple data points in a rectangular region
- **Lasso Select**: Draw a freeform selection around data points (used for custom group comparison)
- **Zoom In/Out**: Incremental zoom controls
- **Autoscale**: Reset the plot to its original view and scale
- **Reset axes**: Return to the default axis ranges
- **Show/Hide Legend Items**: Click on legend entries to hide/show specific varieties or groups

**Hover Information:**

Hovering over data points in plots displays an overlay with additional information such as the participant ID, variety, gender, age, etc.

![Hover Info](img/UI_plotly_hoverinfo.png)

**Tips:**

- Double-click on the plot to reset zoom and pan
- Click legend items once to hide/show them; double-click to isolate a single item
- Use the box or lasso select tools in combination with the UMAP group buttons for custom analyses
- The download function captures the current state of the plot, including any zoom or pan adjustments

![Plotly legend clicked](img/UI_plotly_legend_clicked.png)

#### Analysis Type Selector
This switch controls the analysis mode. Users can choose between "Participant Similarity" and "Item Ratings" plots. 

In **Participant Similarity** mode, the dashboard uses [UMAP](https://umap-learn.readthedocs.io/en/latest/) to show similarities across many items at once. The available views include the participant similarity plot, **Group Comparison**, which ranks items by Kruskal-Wallis ε², and **Neighbourhood Purity**, which summarizes label patterns among participants' nearest neighbours. Users can compare groups by selectively hiding varieties or by using the lasso tool to create custom groups. For detailed instructions, see [custom group comparison](#custom-group-comparison).

Hovering over a participant also shows their languages used at home and their mother's and father's native languages. Missing language information is shown as "Not available". These fields are included in UMAP coordinate exports.

In the mode **"Item Ratings"**, users can compare the ratings of specific features individually. This mode is recommended when working with a smaller number of features, as it offers more dedicated tools for exploring individual variables. Some plot modes have limits on how many items and varieties can be displayed; the dashboard issues a warning notification when such a limit is reached.

![Analysis type selector](img/UI_analysis_type_selector.png)

#### Render Plot
This button generates the plot based on the user input.

![Plot buttons](img/UI_plot_buttons.png)

#### UMAP Group Buttons (visible in "Participant Similarity" mode)
These buttons facilitate custom group comparisons or excluding outliers from the selection. They all require a lasso selection of data points via the lasso tool in the mode bar at the top of the participant similarity plot as input. 

The "Add Group" and "Clear Group" buttons override the default variety-based grouping of the "Compare Selected Groups" function. More detailed instructions can ben found in the section [custom group comparison](#custom-group-comparison).

The "Deselect Lasso Selection" and "Select Only Lasso Selection" buttons modify the selection in the participants tree. These functions are helpful for deselecting outliers visible in the dimensionality reduction.

- **Add Group**: Add a group of participants for comparison.
- **Clear Groups**: Remove all defined groups.
- **Select Only Lasso Selection**: Select only participants currently selected via lasso tool.
- **Deselect Lasso Selection**: Deselect participants selected via lasso tool.
- **Compare Selected Groups**: Rank items by **Kruskal-Wallis ε²** for an exploratory comparison. **Plot** shows per-group mean ratings with confidence intervals and an effect-size trace. **Table** lists all ranked items with metadata, effect sizes, per-group means and response counts. It also identifies the data source and supports CSV download.

#### Participant Selection
Participants can be selected via the participant tree, either by clicking the checkboxes in the tree, by using presets or by using the buttons. Additionally, users can use the "Advanced Filters" section to select participants based on their sociodemographic details. 

Tree group labels show the selected and total counts (for example, `20/30`). Counts update in the browser as the selection changes.

![Participant tree](img/UI_participant_selection.png)

- **Select All**: Select all participants in the tree.
- **Deselect All**: Deselect all participants.
- **Quick Selection**: Batch select by variety, age, gender, completeness, or balanced groups. Available presets for common selections:

    - **ENL**: Select all L1 varieties (England, Scotland, US, Ireland)
    - **ESL**: Select all L2 varieties (Gibraltar, India, Malta, Puerto Rico)
    - **EFL**: Select all EFL varieties (Austria, Germany, Slovenia, Sweden)
    - **Balanced**: Select a balanced sample across all varieties
    - **Age Groups**: Select participants from specific age groups
    - **Gender**:
        - Female: Select all female participants
        - Male: Select all male participants
        - Balanced: Select a gender-balanced sample across all varieties
        - Balanced per Variety: Select a gender-balanced sample within each variety
    - **Missing values**: Select participants with 0%, <5% or <10% of missing values
    - **Modify current selection — Balance by variety**: Keep the same number of currently selected participants in each represented variety, matching the smallest selected variety. Larger varieties are sampled reproducibly; no previously unselected participants are added. The current regional mapping and AI settings apply.

![Participant quick selection](img/UI_participant_quick.png)

- **Advanced Filters**: Filter participants by gender, age, variety ratio, and main variety.
- **Apply Filters**: Apply selected participant filters. This overrides the current selection in the participant tree.

![Participant advanced selection](img/UI_participant_advanced.png)

##### Advanced Regional Mapping

The switch "Advanced regional mapping" applies a custom variety mapping to participants based on the `advanced_regional_mapping.csv` file. For each participant listed in that file, their `MainVariety` is replaced with the value specified in the CSV. Participants not listed in the file keep their original `MainVariety` unchanged. This allows fine-grained regional splits beyond the standard variety categories (e.g. splitting England into sub-regional varieties).

![Regional mapping activated](img/UI_regional_mapping.png)

##### AI-Generated Participants

The switch "Include AI-generated participants" adds LLM-generated participants to the dataset. These participants were created by Deckert, Katharina and Fabian Vetter (in preparation), who prompted large language models to act as speakers of different varieties of English and fill in the BSLVC questionnaire. The goal of this extension is to investigate how varieties of English are encoded in modern LLMs. AI-generated participants are displayed using toned-down pastel colors and are prefixed with "AI-GPT-" in the legend and hover information.

#### Grammar Item Selection
All grammar items can be selected in the grammar items tree. They are first grouped by mode, then by feature group. Items can be either selected by clicking the checkboxes, by using presets or the buttons above the tree, or via the grammar items table in the main view. The getting started section in the app describes how the grammar items table can be used for custom item selections.

![Grammar items tree](img/UI_grammar_selection.png)

![Grammar items table](img/UI_grammar_items_table.png)

- **Select All**: Select all grammar items.
- **Deselect All**: Deselect all grammar items.
- **Flagged**: Deselect flagged items. See [flagged items](#flagged-items) for more information. Currently the following items are flagged: 'M19', 'J23', 'C21', 'C14' and 'A4' for use of currency; 'E22', 'D12' and 'E6' for different renderings of the item in some varieties.  
- **Select a Preset**: Multi-select dropdown for item presets (mode, feature groups, eWAVE feature groups).
- **Advanced Options**:

    - **Use item difference (spoken-written)**: Toggle to use difference between item pairs. Most items feature in the spoken and the written section of the BSLVC. These features are referred to as *twin items*. If this switch is set to true, the interface calculates the difference of the ratings for twin items (spoken - written) for each participant and uses this value for all subsequent plots. Naturally, items that feature only in the written section are excluded.
    - **Use perceptual scale**: The data are transformed from their ordinal values (0-5) to a perceptual scale: 0 (no-one) => 0%, 1 (few) => 11%, 2 (some) => 27%, 3 (many) => 67%, 4 (most) => 81%, 5 (everyone) => 100%. For a discussion and more information, see Sönning, Lukas. 2024. Ordinal response scales: Psychometric grounding for design and analysis. Research Methods in Applied Linguistics 3(3). 100156. https://doi.org/10.1016/j.rmal.2024.100156.
    - **Use imputed data**: Toggle between imputed and raw data. UMAP always uses imputed data. Group comparison follows the switch and drops missing responses item-wise. See [Data Imputation](#data-imputation) for details.
    - **Toggle Written-Only**: Toggle items which feature only in the written section.
    - **Currency/Unit**: Toggle currency/unit items.

![Grammar items advanced](img/UI_grammar_tree_advanced.png)


#### UMAP Settings

The UMAP Settings allow the user to tweak the UMAP hyperparameters, as well as the distance metric used, whether to standardize the participant ratings and the coloring.

![UMAP settings](img/UI_umap_settings.png)

- **Color**: Select coloring variable (Variety, Variety type, Gender). This setting does not trigger a re-render of the plot and can be changed after rendering the plot. The colors shown in the UMAP (including custom ones) are reused in the Comparison plot when no custom groups are selected; if Gender or Variety type is selected here when clicking Compare, these are used as the comparison groups instead of varieties.
- **Distance metric**: Choose metric (Cosine, Euclidean, Manhattan).
- **Normalize participant ratings**: Dropdown to apply normalization to each participant's rating vector before computing UMAP or the distance matrix. Each option removes a different source of variance, so UMAP distances end up reflecting different aspects of the data. Options:
    - **No normalization** (default): Ratings are used as-is. Retains all information — item main effects, subject main effects, and their interaction — so distances can be dominated by overall response tendency (e.g. one group uses the scale less) or by items with systematically different means.
    - **Mean center (subject-wise)**: Subtracts each participant's mean rating. *Removes* subject main effect (overall leniency / severity). UMAP distances reflect the *within-subject profile shape* — which items a participant rates relatively higher or lower. Loses absolute intensity; may increase the influence of idiosyncratic noise.
    - **Mean center (item-wise)**: Subtracts each item's mean rating. *Removes* item main effect (item baseline). UMAP distances reflect deviations from item baselines; subject overall tendency is still present, so group separation can reflect response-range differences.
    - **Residuals / Double mean center (item-wise + subject-wise)**: Subtracts both item and subject means and adds back the grand mean. *Removes* both item and subject main effects; retains only the subject–item interaction component. UMAP distances reflect how each subject's item-specific deviations differ from what subject + item marginals would predict.
    - **Z-score (subject-wise)**: Standardizes each participant's ratings to mean 0 and standard deviation 1. *Removes* subject mean and subject variance scale. UMAP distances reflect within-subject standardized contrasts, making participants comparable in relative terms. Low-variance subjects can produce disproportionately large standardized deviations.
    - **Z-score (item-wise)**: Standardizes each item's ratings across participants to mean 0 and standard deviation 1. *Removes* item mean and item variance scale. Prevents high-variance items from dominating; differences are expressed in SD units per item. Noisier items may still drive structure after scaling.
    - **L2-normalization (subject-wise)**: Scales each participant's vector to unit Euclidean norm. *Removes* magnitude; keeps direction. UMAP distances reflect the composition of responses across items (spherical / cosine geometry). Compatible with cosine distance. If the magnitude of extreme responses matters substantively, it is removed by construction.
    - **Mean center rows + L2-normalization (subject-wise)**: Subtracts subject mean, then L2-normalizes. *Removes* subject mean and all magnitude; keeps centered direction. Targets deviation-from-mean pattern while ignoring overall level and scale. Sensitive to missingness and centering choices.
- **Use density-preserving embedding (DensMAP)**: Checkbox for DensMAP (https://umap-learn.readthedocs.io/en/latest/densmap_demo.html). By default, UMAP does not preserve densities of clusters well. DensMAP tries to preserve the density of clusters when reducing dimensionality. Compatible with both 2D and 3D modes. Helpful for identifying outliers.
- **DensMAP lambda (dens_lambda)**: Slider visible only when DensMAP is enabled. Controls the relative weight of the density-preserving loss term versus the standard UMAP embedding loss. Higher values enforce stronger density preservation at the potential cost of global structure quality. Range: 0.1–10.0, default: 2.0.
- **3D UMAP (experimental)**: Renders the embedding in three dimensions. Lasso selection is not available in 3D mode.
- **4D UMAP — two linked scatter plots**: Computes four UMAP dimensions and displays them as two side-by-side scatter plots: dimensions 1 & 2 on the left and dimensions 3 & 4 on the right. The two plots are linked — legend clicks show/hide the corresponding traces in both plots simultaneously, and lasso/box selections in one plot are mirrored to the other so that group additions and "Select Only Lasso" always capture the full four-dimensional neighbourhood. Mutually exclusive with 3D mode.
- **Show binned density contours**: Checkbox to overlay 2D density contours on the UMAP plot. The contours are generated with Plotly `Histogram2dContour` (bin-based density contours, not KDE). When enabled, filled contour regions are drawn behind the scatter points for each variety, visualizing where participant points are concentrated in the embedding space. Since standard UMAP does not explicitly preserve high-dimensional density, contour levels should be interpreted cautiously unless DensMAP is enabled. Contour visibility is linked to the legend: hiding a variety via the legend also hides its contours. This option can be toggled at any time without re-rendering the plot. In 4D mode, contours are shown in both subplots. Not available in 3D mode.
- **Number of neighbours**: Slider for UMAP hyperparameter. Check the UMAP docs for more info.
- **Minimal distance**: Slider for UMAP hyperparameter. Check the UMAP docs for more info.

#### Group Colors

Open **Group Colors** in the right-hand options bar after rendering a plot to change the colors of the varieties or genders present in it. The controls apply to UMAP points, grammar mean and participant-mean box plots, and lexical dot, faceted and average plots when grouped by variety or gender. Variety type (ENL/ESL/EFL) colors can be edited for the UMAP and for grammar item plots grouped by variety type, which now use the same ENL/ESL/EFL default colors. Other color encodings, including rating distributions and heatmaps, are not changed. For item and lexical plots, the controls reflect the settings used for the last rendered plot.

Changes are applied in the browser without recomputing the data. Custom colors are shared between the Grammar and Lexical pages and remembered in the browser across visits. **Reset all group colors** removes all saved variety and gender overrides and restores each plot's original defaults. UMAP density contours always represent varieties; when points are colored by gender or variety type, their contour colors remain variety-based.

#### UMAP Quality Metrics

After each UMAP render, two embedding quality metrics are displayed with the plot. Both values are between 0 and 1; higher is better. They are computed using k = *n_neighbours* (the same value used for the UMAP embedding).

- **Trustworthiness**: Measures how many of each point's k nearest neighbours in the low-dimensional plot were also close in the original high-dimensional space. A low value indicates that the plot introduces false closeness — points that appear nearby were not actually similar.
- **Continuity**: The complement of trustworthiness: measures how many true high-dimensional neighbours remain close in the plot. A low value indicates that genuinely similar participants have been pulled apart in the embedding.

#### Neighbourhood Purity

The **Neighbourhood Purity** view asks: when participants give similar usage estimates, do they also belong to the same group? For each participant, the dashboard finds their *k* most similar **other** participants (their neighbours) and counts how many share their group label. For example, if 6 of 10 neighbours belong to the same variety, that participant's purity is 60%.

To try it, select **Participant Similarity**, choose a few varieties, select the **Spoken section** under Grammar Items, and click **Flagged** to remove flagged items. Click **Render Plot**, then select **Neighbourhood Purity**. The example below uses England, Germany and India with the remaining spoken items.

![Spoken grammar items selected after removing flagged items](img/UI_purity_spoken_items.png)

![Neighbourhood purity results for England, Germany and India](img/UI_neighbourhood_purity_example.png)

**Reading the summary:**

- **Mean purity** at the top is the average participant score, giving each labelled participant equal weight. The **Mean purity** in each table row is the average for that group.
- **Chance** is the same-group percentage expected if group labels were randomly shuffled while group sizes stayed the same. A larger group has a higher chance level because more neighbours could belong to it.
- **Difference (pp)** is mean purity minus chance, in percentage points. In the example, Germany's 60.8% purity and 27.7% chance give a difference of +33.1 percentage points. A value near zero means little more same-group mixing than expected by chance; a positive value indicates more, and a negative value indicates less.
- An asterisk marks a group with fewer than *k + 1* participants: it is too small for every one of its *k* neighbours to belong to the same group.

**Reading neighbour composition:** Each row represents participants in that group; the columns show which groups their neighbours belong to. In the example, 8.1% of England participants' neighbours are from Germany. The same-group cells on the diagonal repeat the group mean purities. Each row adds up to 100% before rounding.

The group label is normally the participant's main variety, even when points are coloured by gender. If points are coloured by **Variety type**, the labels are the recorded ENL/ESL/EFL types, including corresponding AI types. Participants without an eligible label are excluded as both participants and neighbours, even if an unclear variety is displayed as “Other”.

Neighbours are found from the selected, imputed ratings using the same normalization and distance metric as the UMAP fit, **not** from distances in the plotted UMAP. Changing the embedding or hiding points does not change the neighbourhoods for the same input. The number of neighbours *k* follows the UMAP neighbour setting, limited to one less than the number of labelled participants; at least two labelled participants are needed. Ties at the cutoff can make the choice of neighbours non-unique. The optional **Size points by neighbourhood purity** setting makes higher-purity points larger without changing their positions or colours.

Purity describes a pattern; it does not explain its cause or prove that varieties form distinct classes. Also, [imputation](#data-imputation) uses main variety as a predictor, so imputed ratings can contribute to same-variety similarity.

#### Item Plot Settings

![Item plot settings, including the confidence interval method](img/UI_confidence_interval_method.png)

- **Plot mode**: Select plot type for visualizing grammar items:

    - **Mean (95% CI)**: Show group means and confidence intervals offset vertically around each item label to reduce overplotting.
    - **Mean (95% CI - split varieties)**: Show means and confidence intervals on separate item-group rows. This limits how many items and groups can be displayed.
    - **Mean (written-spoken comparison)**: Show written (`w`) and spoken (`s`) means on the same row for each selected twin pair. A dashed line connects them when the spoken mean is lower than the written mean; a solid line indicates a higher spoken mean. Equal means share a position, with the letters separated vertically. A selected item without a selected twin or a group without both ratings appears alone. No confidence intervals are shown. Disable item differences to use this view.
    - **Diverging stacked bars**: Show the distribution of ratings for each feature in a diverging stacked barchart. The white circle marks the 50th percentile of each bar's responses; hover over it to see the numerical median and response count. The horizontal axis represents response percentages, not rating values, so the circle's position is not the numerical median. With an even number of responses, the median is the average of the two middle ratings and can fall between categories. When the perceptual scale is enabled, the median is calculated after converting the individual ratings to percentages. Hiding ratings via the legend does not change the median or marker position, which always represent all responses.
    - **Informant mean of selected features (boxplot)**: Calculates a mean rating across all selected features for each participant and displays the distribution of these means in a boxplot.
    - **Correlation matrix**: Displays a correlation matrix showing the pairwise correlations between the selected features.
    - **Missing values heatmap**: Displays a heatmap indicating the presence of missing values across the selected features.
    - **Twin correlation**: Displays the spearman rank correlation for twin items per group. Only available if "Use item difference (spoken-written)" is enabled.

- **Group by**: Select grouping variable (Variety, Variety type, Gender).
- **Sort by**: Sort items by mean, standard deviation, IQR, Kruskal-Wallis group effect, or alphabetically. In **Mean (written-spoken comparison)**, the spoken-minus-written difference is also available. It uses each selected item's twin even when that twin is not selected, and averages the group differences with equal weight. Only groups with ratings for both items contribute; items without a calculable difference appear at the bottom. Differences increase from bottom to top and use the selected rating scale.
- **Confidence interval method**: Choose the method for mean-plot intervals and CI-bearing exports; render the plot again to apply changes. See [Confidence interval methods](#confidence-interval-methods).

#### Group Comparison Settings
Group comparison is available in **Participant Similarity** mode. Items are ranked by the Kruskal-Wallis effect size ε² = H / (n − 1), where H is the rank-based test statistic and n is the number of observations used for the item. Higher values indicate greater differences in ranks between groups.

- **Filter by Average Rating**: Show only items for which all group means fall within the selected range.
- **Confidence interval method**: Choose how group comparison plot intervals are calculated; compare the groups again to apply changes.

#### Confidence interval methods

The Grammar and Lexical controls offer the following 95% intervals:

- **Normal approximation** (default): mean ± 1.96 × sample standard deviation / √n. This preserves the previous dashboard calculation.
- **Student's t**: mean ± t(0.975, n − 1) × sample standard deviation / √n.
- **Participant bootstrap**: percentile interval from 2,000 resamples of participants with replacement, using a fixed random seed for reproducibility. For item differences, the already calculated participant-level difference is resampled.

For individual items, n is the number of valid numeric participant ratings in the displayed group. Intervals are not available with fewer than two observations. The Grammar item plots and their exports clip bounds to the rating scale; the group comparison does not. Lexical intervals are not clipped.

For the Lexical **Averaged across items** plot, normal and t intervals use variation **across item means**, with equal weight per item. The participant bootstrap instead resamples participants with at least one numeric selected-item rating and recomputes the equally weighted item means, preserving each participant's ratings together. It therefore measures participant-sampling uncertainty rather than item-to-item variation; these intervals answer different questions. Individual items absent from a resample are omitted from that resample's average.

Ratings are ordinal and participants need not be a random sample. These intervals are descriptive and do not by themselves establish population-level inference. In particular, groups with few participants may have unstable bootstrap intervals; 2,000 resamples reduce simulation noise but cannot compensate for a small sample. Existing missing-data exclusions and imputation choices continue to apply.

#### Advanced Actions

![Advanced actions](img/UI_advanced_actions.png)

##### Data Export

The data export section provides multiple options for exporting your selection:

- **Export Data**: Download current data selection with flexible format options:
  - **Include sociodemographic data** (checked by default): When enabled, includes participant metadata columns (Age, Gender, MainVariety, etc.) in the export. When disabled, exports only InformantID and rating data.
  - **Include item metadata** (unchecked by default): When enabled, transposes the data so items become rows and participants become columns, with item metadata columns (section, feature, group, sentence, etc.) added at the beginning.
  - **Combined options**:
    - Neither checked: Minimal export (InformantID + ratings only)
    - Only sociodemographic: Standard wide format (participants as rows, items as columns, with participant metadata)
    - Only item metadata: Transposed format (items as rows, participants as columns, with item metadata)
    - Both checked: Transposed format with participant metadata as header rows
- **Export Distance Matrix** (visible only in Participant Similarity mode): Downloads a pairwise distance matrix using the same settings as the UMAP plot (distance metric, standardization, selected participants and items). Participant IDs are used as both row and column labels.
- **Export UMAP Coordinates** (visible only in Participant Similarity mode): Downloads the exact coordinates currently passed to the Plotly UMAP figure as a ZIP archive containing:
    - `umap_coordinates_<timestamp>.csv`: Point-level coordinates and metadata, including hidden points. Coordinate columns are named `umap_dim1` and `umap_dim2` (standard 2D), `umap_dim1`–`umap_dim3` (3D mode), or `umap_dim1`–`umap_dim4` (4D mode). In 4D mode, dimensions 3 and 4 are retrieved from the paired subplot.
    - `neighbourhood_purity` gives each participant's score (blank if undefined); `purity_group`, `purity_group_label` and `purity_k` give their group, the label field used and the effective number of labelled neighbours.
    - `umap_coordinates_<timestamp>_log.txt`: Export metadata including timestamp, selections, UMAP settings, normalization mode, and the purity label field and effective *k*.
    - The CSV includes visibility flags so hidden traces and zero-opacity points can be identified (`hidden_by_legend`, `hidden_by_opacity`)
- **Download Aggregated Item Data** (visible only in Item Ratings mode): Downloads aggregated statistics for the currently displayed item plot as a ZIP archive containing:
  - `aggregated_data.csv`: Mean ratings, confidence intervals, standard deviations, medians, missing value counts, and participant counts for each item-group combination
  - `participant_group_mapping.csv`: Mapping of participant IDs to their assigned groups
  - `sociodemographic_summary.csv`: Sociodemographic summary statistics (mean age, gender distribution, etc.) for each group
  - `log.txt`: Export metadata including timestamp, selections, and settings used


##### Settings

- **Copy Settings**: Copy the participant and item selections, item and UMAP options (including Group Comparison settings), participant-source switches, and custom group colors to the clipboard as a base64-encoded JSON code. This code can be shared or saved in a text file for later use.
- **Paste Settings**: Paste a code created with "Copy Settings" to restore its supported settings, including participant selections in a new browser session. Unknown settings are discarded and values no longer supported by the current interface fall back to safe defaults.
- **Save Settings**: Save current settings locally. Helpful for temporarily saving the settings.
- **Restore Settings**: Restore previously saved settings with the "Save Settings" function.

#### Custom Group Comparison

Custom group comparison allows you to compare groups of participants beyond the default variety-based grouping. This is particularly useful for analyzing subgroups or excluding outliers. You should select at least two groups. Newly added groups will be indicated with symbols. Data points that are hidden by clicking on the variety names in the plot legend will not be taken into account when groups are compared.

**How to create custom groups:**

1. Render a UMAP plot with your desired participants and settings
2. Use the lasso tool in the plot's mode bar to select a group of participants
![Lasso tool in Plotly](img/UI_custom_groups_lasso.png)
![Lasso selection](img/UI_custom_groups_lasso_selection.png)
3. Click "Add Group" to save the selected participants as a group
![Adding a group](img/UI_custom_groups_lasso_button.png)
4. Repeat steps 2-3 to add additional groups (if desired)
5. Click "Compare Selected Groups" to rank items by Kruskal-Wallis ε².

**Important notes:**

- Custom groups override the default variety-based grouping
- The comparison uses the same participants and selected items as the UMAP plot.
- Group comparison uses raw or imputed ratings according to the **Use imputed data** setting.
- Use "Clear Groups" to reset and return to variety-based grouping
- The "Deselect Lasso Selection" and "Select Only Lasso Selection" buttons can be used to refine your participant selection by excluding outliers visible in the UMAP plot


#### Flagged Items

Some grammar items have been flagged due to various issues that may affect analysis results:

**Currency/Unit Items:**
- 'M19', 'J23', 'C21', 'C14', 'A4': These items involve currency or unit measurements that may vary by region. An overview which item was used in which version of the questionnaire can be found in the BSLVC resources repo (https://github.com/vetterf/bslvc-resources; coming soon).

**Rendering Issues:**
- 'E22', 'D12', 'E6', 'M23': These items have different renderings in some varieties:

E22: *This is exactly that I wanted*. Our Swedish speaker autocorrected this item to *This is exactly what I wanted*, effectively turning this into a control item. All other varieties are unaffected.

D12: *I'll tell Jane when I meets her*. Our Scottish and Swedish speaker aspirates the *ts* in *meets* heavily, thus somewhat blurring the line between the standard use *when I meet her* and the non-standard *when I meets her*.

E6: *I'm learning French, because is a beautiful language*. Again the rendering by our Scottish speaker blurs the line between non-standard *is* and *it's*.

M23: *They are desperately looking for people able to translate the Maltese text in English*. In some questionnaires the end of the sentence was cut off or a superfluous *their* was introduced before _English_.

L16: *The country must better integrate into the EU*. In most older questionnaires (pre 2019), this item reads *That country [...]*. It appears that the newer *the*-rendering results in slightly higher ratings. All newer (post 2019) questionnaires use *The [...]*.

The "Flagged" button in the Grammar Item Selection section automatically deselects these items. Users should be aware of these issues when interpreting results that include these items.

### Lexical Analysis Module

The Lexical Analysis Module allows users to explore lexical variation (British vs. American vocabulary preferences) across different varieties of English, age groups, and birth cohorts. You can access it by clicking "Lexical Sets" in the navigation.

![Lexical Analysis Module](img/UI_lexical_overview.png)

#### Data Background

Each lexical item asks participants to choose between an American and a British variant (e.g. *pacifier* vs. *dummy*). Ratings are recorded on a 5-point Likert scale from **-2 (American)** to **+2 (British)**. Two additional response codes exist:

- **NX / NXC** ("uses neither expression"): A valid response indicating the participant does not use either variant. NX/NXC responses are excluded from the mean rating but are counted separately (see [Facet Plot](#facet-plot) below).
- **ND** ("no data"): Indicates that the participant never had the opportunity to answer this item (e.g. because of questionnaire version differences), as opposed to a genuine missing response. **Participants with an ND response on any of the currently selected lexical items are dropped entirely** from the analysis, so that every facet in the plot is based on the same set of participants. Participants who left an item unanswered (a genuine missing/`NULL` value, as opposed to ND) are still included in the analysis; the missing value is simply excluded from the mean and counted as "NA" in the hover information.

#### Available Functions

Below is a description of all major buttons and UI elements in the Lexical Analysis module.

#### Main Tabs

- **Plot View**: Shows the faceted lexical item plot together with its download and export controls.
- **Sociodemographic Details**: Displays participant information and summary plots for the currently selected participants, mirroring the equivalent tab in the Grammar Analysis module.

![Tabs in main content](img/UI_lexical_tabs.png)

The [Interactive Plot Controls](#interactive-plot-controls) described for the Grammar Analysis module (zoom, pan, lasso/box select, legend clicks, hover information, SVG export via the Plotly mode bar) apply identically to the lexical facet plot.

#### Sidebar Collapse

The sidebar (options panel) can be collapsed via the arrow icon in the top-right corner of the main content area, giving the plot more horizontal space. Clicking the icon again restores the sidebar. This mirrors the equivalent control in the Grammar Analysis module.

#### Selection Overview

A collapsible panel at the top of the sidebar summarizes the current selection: number of participants and items selected, a breakdown of participants by main variety, and a breakdown by gender and age range. This mirrors the "Selection Overview" panel in the Grammar Analysis module.

![Selection overview](img/UI_lexical_selection_overview.png)

#### Render Plot

Generates the facet plot based on the current participant selection, item selection, and plot settings described below. While the plot is being computed, the button shows a loading spinner and is disabled to prevent duplicate submissions.

#### Participant Selection

Unlike the Grammar Analysis module, the participant tree for the Lexical module only goes down to **Main Variety → Gender → Year of data collection** — individual participants are not listed, since there are too many (>6000) for a fully nested tree to remain usable in the browser.
The selected/total labels count participants within each selected year group, rather than counting year groups.

![Participant tree](img/UI_lexical_participant_selection.png)

- **Select All**: Select all participants.
- **Deselect All**: Deselect all participants.

#### Lexical Item Selection

Lexical items are listed in a flat, alphabetically sorted tree (by the British/American label shown).
The tree's group label shows the selected and total number of items.

![Lexical items tree](img/UI_lexical_item_selection.png)

- **Select All**: Select all lexical items.
- **Deselect All**: Deselect all lexical items.

#### Plot Settings

![Plot settings](img/UI_lexical_plot_settings.png)

- **Plot type**: Dropdown selector for choosing the visualization type:
    - **Dot plot** (default): One dot per lexical item and group (Variety or Gender) showing the mean rating with a 95% confidence interval, pooled across all ages. Items are on the Y-axis (American label on the left, British label on the right), the X-axis is the rating from -2 (American) to +2 (British), and a muted line marks 0. "No grouping", the "Globalization Trend" sort and the time axis setting are not available for this plot.
    - **Faceted by age group**: Faceted plot with one subplot per lexical item, showing ratings across age groups or birth cohorts. Use this to examine variation within each item and to compare trends across multiple items simultaneously.
    - **Averaged across items**: Single time-series line plot showing the overall mean rating **averaged equally across all selected lexical items** (item-level weighted average: each item contributes equally regardless of missing data).
    - **Heatmap**: Items (Y-axis) × Varieties (X-axis) two-mode heatmap.
      - **Mean value mode** (default): Pools all age groups together; cells are colored by absolute mean rating. Items sorted by average across varieties (ascending). Varieties sorted by average across items (ascending).
      - **Trend mode** (enabled by "Color cells by trend"): For each item×variety pair, computes linear regression slope across age groups/cohorts; cells are colored by trend direction (red=downward trend, blue=upward trend). 
- **Time axis mode**: Segmented control choosing what the x-axis represents (applies to Faceted and Average plots, and to the Heatmap trend computation):
    - **Apparent time (age)**: Groups participants into fixed age bins (`<20`, `20-29`, `30-39`, `40-49`, `50-59`, `60-69`, `>69`), displayed **oldest (left) to youngest (right)**.
    - **Birth year cohorts**: Computes each participant's approximate birth year as `Year of data collection − Age`, then groups participants into 10-year cohorts (e.g. `1980-1989`). Cohorts are derived dynamically from the data actually present in the current selection and are displayed in chronological order (earliest cohort left).
- **Exclude birth-year cohorts with fewer than 5 datapoints**: Only enabled when "Birth year cohorts" is selected. When checked, any birth-year cohort with fewer than 5 participants (in the current selection) is dropped from the x-axis entirely, for every item and every group, to avoid displaying unreliable single-participant cohorts.
- **Sort items by** (Dot and Faceted plots; the Dot plot has no trend sort and defaults to Average): Controls the order of the items (top-to-bottom in the dot plot; left-to-right, top-to-bottom in facets):
    - **Globalization Trend**: Fits a locally-weighted regression (LOESS) smoother of the mean rating against age/cohort (combining all genders and varieties, weighted by N), and sorts facets so the item with the steepest "oldest lowest, youngest highest" trend appears top-left.
    - **Average rating (weighted across groups)**: Sorts facets by each item's overall mean rating, pooling every selected participant's numeric rating regardless of age group, gender, or variety (larger subgroups naturally count proportionally more, since every participant contributes one value).
    - **Alphabetically**: Sorts facets alphabetically by the item's British/American label.
- **Group data by** (Dot, Faceted and Average plots; "No grouping" is unavailable for the Dot plot): Controls whether/how each facet/line is split into multiple series:
    - **No grouping**: A single line per facet, combining all selected participants.
    - **Gender**: Two lines per facet (Female / Male). The category "Non-Binary" is dropped as there's too little data.
    - **Main Variety**: One line per main variety. Default colors reuse the app-wide variety color map where available; other varieties are assigned colors from a larger palette. Use [Group Colors](#group-colors) to customize them.
- **Confidence interval method**: Choose the calculation described under [Confidence interval methods](#confidence-interval-methods). Render the plot again after changing it. The aggregated-data export records and uses the selected method for its per-item, age/cohort-group intervals.
- **Show 95% confidence bands** (Faceted and Average plots only; off by default, applied instantly in the browser without re-rendering): Adds a semi-transparent shaded band around each line showing the selected 95% confidence interval (only the band is shown — no markers are drawn at its edges). The dot plot's confidence intervals are always shown.
- **Fade markers by share of 'neither' (NX) responses** (Dot, Faceted and Average plots; off by default, applied instantly in the browser without re-rendering): When enabled, marker opacity is scaled down as the share of NX/NXC ("uses neither") responses at that data point increases, following `opacity = max(20%, 100% − 2 × NX share)`. This visually de-emphasizes points where a large proportion of participants answered that they prefer neither variant.
- **Facet columns** (Faceted plot only; hidden otherwise): Number of facet columns per row (1–8). Each facet has a fixed maximum width of 350px, so the resulting plot may need to be scrolled horizontally if many columns are selected.
- **Color cells by trend** (Heatmap only): Toggle between mean-value mode (off) and trend-mode (on). When on, enables the "Sort items by Slope" option and activates the time axis selector.
- **Sort items by** (Heatmap only): Controls the row order of lexical items in the heatmap:
    - **Alphabetically**: Sorts items alphabetically by their British/American label.
    - **Average** (default): Sorts by average rating across varieties (ascending order — lowest average first).
    - **Slope** (only in trend mode): Sorts by signed trend (descending — upward trends first, followed by downward trends).

#### Facet Plot

Each facet represents one lexical item. The y-axis is fixed to the -2 (American) to +2 (British) rating scale. The x-axis represents either age groups or birth-year cohorts, depending on the selected time axis mode (see [Plot Settings](#plot-settings)). Marker size at each point reflects the number of participants the mean rating is based on (log scale, relative to the largest count in the current selection).

**Hover information** for each point includes:

- The item's American and British variant labels
- The x-axis group (age group or birth cohort)
- The mean rating
- N (number of numeric ratings the mean is based on)
- Number and percentage of "uses neither" (NX/NXC) responses
- Number of missing ("NA") responses

![Facet plot example](img/UI_lexical_sample_facet_plot.png)

#### Averaged Plot

The averaged plot shows a single time-series line representing the **item-weighted average** rating across all selected lexical items. Each item contributes equally to the average regardless of missing data or sample-size differences. This provides a high-level view of overall directional change in lexical preferences without per-item detail.

- **X-axis**: Age groups or birth-year cohorts (controlled by "Time axis mode")
- **Y-axis**: Item-weighted mean rating on the -2 (American) to +2 (British) scale
- **Series**: Can be split by Gender or Main Variety (controlled by "Group data by")
- **Visual options**: Supports 95% confidence bands and NX opacity encoding (same as faceted plots)

**Hover information** for each point includes:

- The x-axis group (age group or birth cohort)
- The item-weighted mean rating
- N (number of ratings the mean is based on, counting across all items and participants)
- Number and percentage of "uses neither" (NX/NXC) responses
- Number of missing ("NA") responses

This plot type is useful for identifying overall lexical trends across the entire domain without needing to examine each item separately.

#### Heatmap Plot

The heatmap visualizes lexical items (Y-axis) and varieties (X-axis) in a color-coded matrix, with two distinct modes:

![Mean-value heatmap for selected lexical items and varieties](img/UI_lexical_heatmap_example.png)

**Mean Value Mode (default):**
- Pools all age groups together
- Each cell is colored by the absolute mean rating across all participants (yellow→green→blue scale)
- Items are sorted by average rating across varieties (ascending — lowest average first, indicating more American preference)
- Varieties are sorted by average rating across items (ascending, like the data overview page)
- **Time axis selector is disabled** (not applicable when pooling all ages)

**Trend Mode (enabled by "Color cells by trend"):**
- For each item×variety pair, computes a linear regression slope of ratings across age groups/cohorts
- Each cell is colored by the trend direction (red=downward trend over time, blue=upward trend over time)
- Items can be sorted alphabetically, by average rating, or by **signed slope** (only available in trend mode; positive slopes appear before negative slopes)
- Varieties are sorted by average trend across items (ascending by absolute magnitude)
- **Time axis selector is enabled** (required to specify whether to use age groups or birth-year cohorts for the slope calculation)

**Hover information** for each cell includes:

- Item British/American labels
- Variety name
- **Mean value mode**: Mean rating, N (participant count), distribution of -2/−1/0/+1/+2 responses, NX/NXC count, and missing ("NA") count
- **Trend mode**: Linear regression slope value (rate of change per year or cohort)

The heatmap helps identify which items have higher or lower ratings across varieties and whether trends differ by variety.

#### Advanced Actions

- **Download plot data**: Downloads the underlying long-format (one row per participant × item) data used to generate the current facet plot, as a ZIP archive containing the CSV and a log file with export metadata.
- **Include sociodemographic data**: When checked, exports below include the full set of sociodemographic columns (Age, Gender, MainVariety, Nationality, languages, education, etc.), mirroring the equivalent option in the Grammar Analysis module. When unchecked, only the lexical item ratings (and InformantID) are exported.
- **Export Raw Data**: Downloads the raw, unaggregated lexical item values exactly as stored in the database (e.g. `2`, `ND`, `NX`) for the selected participants and items, as a ZIP archive with a log file.
- **Download aggregated data**: Downloads the aggregated statistics (mean, 95% CI, N, NX count/share, missing count) per item × x-axis group × series, as a ZIP archive with a log file.

#### Sociodemographic Details

Displays participant information for the currently selected participants, in a **Table** and **Plot** view, analogous to the Grammar Analysis module's Sociodemographic Details tab (Age/Gender distribution, main varieties, languages, education profile, etc.).

![Sociodemographic details](img/UI_lexical_sociodemographic_details.png)

## Imputed vs. Raw Data Usage

The dashboard provides both imputed and raw (unimputed) data. The "Use imputed data" switch in the Grammar Item Selection controls which version is used. The switch defaults to **off** (raw data). Below is a summary of how each component handles missing data:

| Component | Data used | Reason |
|---|---|---|
| **UMAP (Participant Similarity)** | Always **imputed** | UMAP cannot handle missing values. The switch is automatically forced on and disabled when in this mode. |
| **Group Comparison (Kruskal-Wallis ε²)** | Respects user switch | Uses whichever state the switch is currently in (raw or imputed). Missing responses are dropped item-wise before each test. |
| **Group Comparison (table means)** | Respects user switch | The per-group mean ratings and counts shown in the top features table use whichever data source the switch is set to. |
| **Item Ratings plots** | Respects user switch | Works with both raw and imputed data. Raw data is the default. |
| **Data Export** | Respects user switch | Exports whichever version the switch is set to. |
| **Distance Matrix Export** | Always **imputed** | Uses the same data as the UMAP plot. |
| **UMAP Coordinates Export** | Always **imputed** | Exports the exact coordinate payload from the currently rendered UMAP figure. |


## Data Imputation

The BSLVC data contain missing values. The data pipeline uses **missForest**, an iterative random forest-based method that estimates missing ratings from observed data. Predictors include other grammar items and the participant's primary variety (`MainVariety`). The SQLite database stores raw and imputed ratings, and supported analyses use the **Use imputed data** setting (see [Imputed vs. Raw Data Usage](#imputed-vs-raw-data-usage)).

Before imputation, participants with more than **50 missing grammar items** or **25 missing lexical items** are dropped.

## Caching System

The BSLVC Dashboard implements a multi-layered caching strategy to optimize performance and reduce computation time for expensive operations. The caching system consists of two levels: server-side disk cache and browser-side storage.

### Server-Side Disk Cache

The dashboard uses **DiskCache** (via the `diskcache` library) for persistent storage of computationally expensive plot objects.

#### UMAP Plot Caching

UMAP (Uniform Manifold Approximation and Projection) computations are expensive and are cached based on input parameters:

**Cache Key Components:**
- Database snapshot fingerprint
- Participant list (sorted)
- Item list (sorted)
- UMAP hyperparameters (n_neighbours, min_dist, distance_metric)
- Normalization mode (none / mean_center / mean_center_col / residuals / zscore / zscore_col / l2 / mean_l2)
- DensMAP flag
- Pairs mode flag
- Regional mapping flag

Cache keys are hashed using MD5 to create unique identifiers.

#### Group Comparison Plot Caching

Group comparison plots are also cached separately for each database snapshot.

### Browser-Side Storage (Dash dcc.Store)

The dashboard leverages Dash's `dcc.Store` component for client-side data persistence with three storage types:

#### Memory Storage

Temporary storage cleared when page is refreshed:

```python
dcc.Store(id="UMAPgroup", storage_type="memory", data=0)
dcc.Store(id="UMAPparticipants", storage_type="memory", data=[])
dcc.Store(id="UMAPitems", storage_type="memory", data=[])
dcc.Store(id="UMAPGroupsForRF", storage_type="memory", data={"dataframe": ...})
dcc.Store(id="grammar_plots_UMAP", storage_type="memory", data=None)
dcc.Store(id="grammar_plots_item", storage_type="memory", data=...)
dcc.Store(id="leiden-cluster-data", storage_type="memory")
dcc.Store(id="umap-hoverinfo-store", storage_type="memory")
dcc.Store(id="umap-render-trigger", storage_type="memory")
dcc.Store(id="umap-render-settings", storage_type="memory")
dcc.Store(id="clipboard-settings-store", storage_type="memory")
```

**Use Cases:**
- Current UMAP group selections
- Active participant/item selections
- Plot data for current session
- Clustering results
- Temporary UI state

#### Session Storage

Persists across page refreshes within the same browser tab/window:

```python
dcc.Store(id="last-rendered-item-plot", storage_type="session")
dcc.Store(id="last-rendered-umap-plot", storage_type="session")
dcc.Store(id="last-sociodemographic-settings", storage_type="session")
```

**Use Cases:**
- Last rendered plots (survive refreshes of the same snapshot)
- Sociodemographic plot settings
- Active database version (one per tab)

#### Local Storage

Persists across browser sessions (stored in browser's localStorage):

```python
dcc.Store(id="saved-item-settings", storage_type="local")
dcc.Store(id="saved-umap-settings", storage_type="local")
dcc.Store(id="group-color-palette", storage_type="local")
```

**Use Cases:**
- User-saved settings and custom group colors
- Persistent user preferences
- Long-term storage across sessions
